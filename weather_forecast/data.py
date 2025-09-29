"""Data loading and preprocessing helpers for the dashboard."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd


DATA_CANDIDATES: Tuple[Path, ...] = (
    Path("data/dfw_weather_cache.csv"),
    Path.cwd() / "data" / "dfw_weather_cache.csv",
    Path.cwd().parent / "data" / "dfw_weather_cache.csv",
)


@dataclass(frozen=True)
class LocationSpec:
    """Structured representation of a point-based location."""

    name: str
    latitude: float
    longitude: float


@dataclass
class RawWeather:
    """Container for the cleaned historical weather observations."""

    frame: pd.DataFrame
    source: str

    @property
    def source_path(self) -> Path:
        """Compatibility shim for previous attribute name usage."""

        return Path(self.source)


def _first_existing(paths: Iterable[Path]) -> Path:
    for candidate in paths:
        if candidate.exists():
            return candidate
    # Fall back to the first path so downstream code has a deterministic location.
    return next(iter(paths))


def _clean_history(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.rename(
        columns={
            "date": "Date",
            "time": "Date",
            "tmax": "temp_max_c",
            "tmin": "temp_min_c",
            "tavg": "temp_mean_c",
            "prcp": "precip_mm",
            "snow": "snow_cm",
            "wspd": "wind_km_h",
            "wdir": "wind_dir_deg",
            "pres": "pressure_hpa",
        }
    )

    # Drop unused Meteostat columns to align with the features produced in the notebook.
    frame = frame.drop(columns=[col for col in ("wpgt", "tsun") if col in frame.columns])

    frame["Date"] = pd.to_datetime(frame["Date"]).dt.tz_localize(None)
    frame = frame.sort_values("Date").set_index("Date")

    # Fill gaps using the same strategies as the experimentation notebook.
    frame["temp_mean_c"] = frame["temp_mean_c"].fillna(
        (frame["temp_max_c"] + frame["temp_min_c"]) / 2
    )
    frame["precip_mm"] = frame["precip_mm"].fillna(0)
    if "snow_cm" not in frame.columns:
        frame["snow_cm"] = 0
    frame["snow_cm"] = frame["snow_cm"].fillna(0)

    if "wind_km_h" in frame.columns:
        frame["wind_km_h"] = frame["wind_km_h"].interpolate(limit_direction="both")
        frame["wind_m_s"] = frame["wind_km_h"] / 3.6
    else:
        frame["wind_m_s"] = 0.0

    if "wind_dir_deg" in frame.columns:
        frame["wind_dir_deg"] = frame["wind_dir_deg"].interpolate(limit_direction="both")
    else:
        frame["wind_dir_deg"] = 0.0

    if "pressure_hpa" in frame.columns:
        frame["pressure_hpa"] = frame["pressure_hpa"].interpolate(limit_direction="both")
    else:
        frame["pressure_hpa"] = 0.0

    frame["temp_range_c"] = frame["temp_max_c"] - frame["temp_min_c"]
    frame["is_rain"] = (frame["precip_mm"] > 0).astype(int)
    frame["is_freezing"] = (frame["temp_min_c"] <= 0).astype(int)

    # Ensure the model always receives finite values.
    frame = frame.replace({np.nan: 0.0, np.inf: 0.0, -np.inf: 0.0})

    return frame


def _fetch_meteostat_history(
    location: LocationSpec,
    start: datetime,
    end: datetime,
) -> pd.DataFrame:
    try:
        from meteostat import Daily, Point
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise RuntimeError(
            "The 'meteostat' package is required to download weather history dynamically."
        ) from exc

    point = Point(location.latitude, location.longitude)
    dataset = Daily(point, start, end)
    frame = dataset.fetch()
    if frame.empty:
        raise ValueError(
            f"No Meteostat data available for {location.name} between {start.date()} and {end.date()}."
        )
    frame = frame.reset_index()
    return frame


def load_history(
    location: LocationSpec,
    start: Optional[datetime] = None,
    end: Optional[datetime] = None,
) -> RawWeather:
    """Download and preprocess the historical weather data for a location.

    When Meteostat data cannot be downloaded (for example in an offline environment),
    the function falls back to the cached Dallas/Fort Worth dataset so that the app
    continues to operate.
    """

    # start_dt = start or datetime(2010, 1, 1, tzinfo=timezone.utc)
    # end_dt = end or datetime.now(tz=timezone.utc)
    # end_dt = end_dt.replace(hour=0, minute=0, second=0, microsecond=0)

    end_dt = datetime.utcnow()
    start_dt = end_dt - timedelta(days=365 * 10)

    try:
        raw_frame = _fetch_meteostat_history(location, start_dt, end_dt)
        # print("Fetched Meteostat data for location:", location)
        # print(raw_frame.tail())
        source = f"Meteostat Daily ({location.name})"
    except Exception as exc:  # pragma: no cover - network dependent
        csv_path = _first_existing(DATA_CANDIDATES)
        raw_frame = pd.read_csv(csv_path, parse_dates=["date"])
        source = f"Fallback cache ({csv_path})"
        if isinstance(exc, RuntimeError):
            # Propagate missing dependency errors so the caller can notify the user.
            raise

    frame = _clean_history(raw_frame)
    print(frame.tail())
    return RawWeather(frame=frame, source=source)
