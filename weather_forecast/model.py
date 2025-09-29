"""Model utilities for interacting with the trained scikit-learn pipeline."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone


@dataclass
class FeatureConfig:
    target: str = "temp_mean_c"
    horizon: int = 7
    lag_days: int = 28
    lag_precip: int = 14
    rolling_windows: Tuple[int, ...] = (7, 14, 30)


class ArtifactUnpickler(pickle.Unpickler):
    """Custom unpickler that maps notebook-defined classes to local equivalents."""

    def find_class(self, module: str, name: str):  # type: ignore[override]
        if module == "__main__" and name == "FeatureConfig":
            return FeatureConfig
        return super().find_class(module, name)


def load_artifacts(path: Path) -> Dict[str, object]:
    """Load the serialized model artifacts produced by the notebook."""

    with path.open("rb") as fh:
        return ArtifactUnpickler(fh).load()


def add_time_signals(frame: pd.DataFrame) -> pd.DataFrame:
    df_feat = frame.copy()
    df_feat["day_of_year"] = df_feat.index.dayofyear
    df_feat["sin_day"] = np.sin(2 * np.pi * df_feat["day_of_year"] / 365.25)
    df_feat["cos_day"] = np.cos(2 * np.pi * df_feat["day_of_year"] / 365.25)
    df_feat["month"] = df_feat.index.month
    df_feat["is_weekend"] = (df_feat.index.weekday >= 5).astype(int)
    return df_feat


def make_supervised(frame: pd.DataFrame, cfg: FeatureConfig) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df_feat = add_time_signals(frame)

    for lag in range(1, cfg.lag_days + 1):
        df_feat[f"{cfg.target}_lag_{lag}"] = df_feat[cfg.target].shift(lag)

    for lag in range(1, cfg.lag_precip + 1):
        df_feat[f"precip_mm_lag_{lag}"] = df_feat["precip_mm"].shift(lag)

    for window in cfg.rolling_windows:
        df_feat[f"{cfg.target}_roll_mean_{window}"] = df_feat[cfg.target].rolling(window=window).mean()
        df_feat[f"{cfg.target}_roll_std_{window}"] = df_feat[cfg.target].rolling(window=window).std()
        df_feat[f"precip_mm_roll_sum_{window}"] = df_feat["precip_mm"].rolling(window=window).sum()

    target_cols = [f"{cfg.target}_plus_{step}" for step in range(1, cfg.horizon + 1)]
    for step in range(1, cfg.horizon + 1):
        df_feat[target_cols[step - 1]] = df_feat[cfg.target].shift(-step)

    df_feat = df_feat.dropna()
    features = [col for col in df_feat.columns if col not in target_cols]
    X = df_feat[features]
    y = df_feat[target_cols]
    return df_feat, X, y


def forecast_next_horizon(
    history: pd.DataFrame,
    artifacts: Dict[str, object],
    *,
    model: Optional[object] = None,
    feature_columns: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Generate a multi-day temperature forecast from the latest observations."""

    active_model = model or artifacts["model"]
    cfg: FeatureConfig = artifacts["config"]  # type: ignore[assignment]

    _, feature_frame, _ = make_supervised(history, cfg)
    if feature_frame.empty:
        raise ValueError("Not enough history to build the supervised features for the forecast.")

    active_columns: Optional[Sequence[str]] = feature_columns or artifacts.get("feature_columns")  # type: ignore[arg-type]
    if active_columns:
        missing = [col for col in active_columns if col not in feature_frame.columns]
        if missing:
            raise ValueError(
                "The trained model expects unavailable features: " + ", ".join(sorted(missing))
            )
        feature_frame = feature_frame.loc[:, list(active_columns)]

    last_features = feature_frame.iloc[[-1]]
    preds = active_model.predict(last_features).ravel()

    last_date = history.index.max()
    forecast_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=cfg.horizon, freq="D")

    forecast = pd.DataFrame(
        {
            "forecast_date": forecast_dates,
            "pred_temp_mean_c": preds,
        }
    )
    forecast["pred_temp_mean_f"] = forecast["pred_temp_mean_c"] * 9 / 5 + 32
    return forecast


def retrain_model(history: pd.DataFrame, artifacts: Dict[str, object]) -> object:
    """Retrain the forecasting pipeline using the provided historical observations."""

    cfg: FeatureConfig = artifacts["config"]  # type: ignore[assignment]
    _, feature_frame, target_frame = make_supervised(history, cfg)

    if feature_frame.empty or target_frame.empty:
        raise ValueError("Not enough history is available to retrain the model for this location.")

    feature_columns: Optional[Sequence[str]] = artifacts.get("feature_columns")  # type: ignore[arg-type]
    if feature_columns:
        missing = [col for col in feature_columns if col not in feature_frame.columns]
        if missing:
            raise ValueError(
                "The training data for this location is missing required features: "
                + ", ".join(sorted(missing))
            )
        feature_frame = feature_frame.loc[:, list(feature_columns)]

    pipeline = clone(artifacts["model"])
    pipeline.fit(feature_frame, target_frame)
    return pipeline
