"""Streamlit dashboard for the Weather Forecast project."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional, Tuple

import pandas as pd
import requests
import streamlit as st

from weather_forecast.data import LocationSpec, RawWeather, load_history
from weather_forecast.model import forecast_next_horizon, load_artifacts, retrain_model

st.set_page_config(
    page_title="Weather Forecast Dashboard",
    page_icon="☀️",
    layout="wide",
)

ARTIFACT_CANDIDATES: Tuple[Path, ...] = (
    Path("notebooks/artifacts/weather_forecaster.pkl"),
    Path.cwd() / "notebooks" / "artifacts" / "weather_forecaster.pkl",
    Path.cwd().parent / "notebooks" / "artifacts" / "weather_forecaster.pkl",
)


POPULAR_LOCATIONS: Tuple[LocationSpec, ...] = (
    LocationSpec("Dallas / Fort Worth, USA", 32.8998, -97.0403),
    LocationSpec("Austin, USA", 30.2672, -97.7431),
    LocationSpec("Boston, USA", 42.3601, -71.0589),
    LocationSpec("Chicago, USA", 41.8781, -87.6298),
    LocationSpec("Denver, USA", 39.7392, -104.9903),
    LocationSpec("Los Angeles, USA", 34.0522, -118.2437),
    LocationSpec("Miami, USA", 25.7617, -80.1918),
    LocationSpec("New York City, USA", 40.7128, -74.0060),
    LocationSpec("San Francisco, USA", 37.7749, -122.4194),
    LocationSpec("Seattle, USA", 47.6062, -122.3321),
    LocationSpec("Toronto, Canada", 43.6532, -79.3832),
    LocationSpec("Vancouver, Canada", 49.2827, -123.1207),
    LocationSpec("Mexico City, Mexico", 19.4326, -99.1332),
    LocationSpec("Bogotá, Colombia", 4.711, -74.0721),
    LocationSpec("São Paulo, Brazil", -23.5505, -46.6333),
    LocationSpec("Buenos Aires, Argentina", -34.6037, -58.3816),
    LocationSpec("London, United Kingdom", 51.5074, -0.1278),
    LocationSpec("Paris, France", 48.8566, 2.3522),
    LocationSpec("Berlin, Germany", 52.52, 13.405),
    LocationSpec("Rome, Italy", 41.9028, 12.4964),
    LocationSpec("Madrid, Spain", 40.4168, -3.7038),
    LocationSpec("Cape Town, South Africa", -33.9249, 18.4241),
    LocationSpec("Lagos, Nigeria", 6.5244, 3.3792),
    LocationSpec("Cairo, Egypt", 30.0444, 31.2357),
    LocationSpec("Dubai, United Arab Emirates", 25.2048, 55.2708),
    LocationSpec("Mumbai, India", 19.076, 72.8777),
    LocationSpec("Singapore, Singapore", 1.3521, 103.8198),
    LocationSpec("Seoul, South Korea", 37.5665, 126.978),
    LocationSpec("Tokyo, Japan", 35.6762, 139.6503),
    LocationSpec("Sydney, Australia", -33.8688, 151.2093),
    LocationSpec("Melbourne, Australia", -37.8136, 144.9631),
    LocationSpec("Auckland, New Zealand", -36.8485, 174.7633),
)


@st.cache_data(show_spinner=False)
def get_history(location: LocationSpec) -> RawWeather:
    return load_history(location)


@st.cache_resource(show_spinner=False)
def get_artifacts() -> dict:
    artifact_path = next((p for p in ARTIFACT_CANDIDATES if p.exists()), ARTIFACT_CANDIDATES[0])
    return load_artifacts(artifact_path)


def c_to_f(series: pd.Series) -> pd.Series:
    return series * 9 / 5 + 32


def format_temperature(value: float, unit: str) -> str:
    suffix = "°C" if unit == "c" else "°F"
    return f"{value:.1f} {suffix}"


def _get_location_options(locations: Iterable[LocationSpec]) -> Tuple[str, ...]:
    return tuple(location.name for location in locations)


def _detect_current_location(timeout: float = 5.0) -> Optional[LocationSpec]:
    try:
        response = requests.get("https://ipapi.co/json/", timeout=timeout)
        response.raise_for_status()
    except requests.RequestException:
        return None
    # print(response.text)
    payload = response.json()
    latitude = payload.get("latitude")
    longitude = payload.get("longitude")
    if latitude is None or longitude is None:
        return None

    location_parts = [payload.get("city"), payload.get("region"), payload.get("country_name")]
    name = ", ".join(part for part in location_parts if part)
    return LocationSpec(name=name or "Detected Location", latitude=float(latitude), longitude=float(longitude))


def main() -> None:
    st.title("Weather Outlook")
    st.caption(
        "This dashboard uses the trained machine learning model from the project notebook "
        "to generate a short-term temperature forecast."
    )

    st.sidebar.header("Location")
    location_options = _get_location_options(POPULAR_LOCATIONS)
    default_index = location_options.index("Dallas / Fort Worth, USA")
    location_name = st.sidebar.selectbox("Popular regions", location_options, index=default_index)
    selected_location = next(loc for loc in POPULAR_LOCATIONS if loc.name == location_name)

    detected_location: Optional[LocationSpec] = st.session_state.get("detected_location")
    if st.sidebar.button("Use my current location"):
        with st.spinner("Detecting location…"):
            detected_location = _detect_current_location()
            if detected_location is None:
                st.sidebar.error(
                    "Unable to determine your location automatically. Please select a region instead."
                )
            else:
                st.session_state["detected_location"] = detected_location

    if detected_location is not None:
        selected_location = detected_location
        st.sidebar.success(f"Using detected location: {selected_location.name}")
        if st.sidebar.button("Clear detected location"):
            detected_location = None
            st.session_state.pop("detected_location", None)

    try:
        history = get_history(selected_location)
    except RuntimeError as exc:
        st.error(str(exc))
        st.stop()

    st.header(selected_location.name)

    artifacts = get_artifacts()

    st.sidebar.header("Configuration")
    history_window = st.sidebar.slider("History window (days)", min_value=30, max_value=365, value=120, step=10)
    unit_choice = st.sidebar.radio("Temperature unit", options=("Celsius", "Fahrenheit"), index=0)

    unit_key = "c" if unit_choice == "Celsius" else "f"

    trained_models = st.session_state.setdefault("trained_models", {})
    location_key = selected_location.name
    trained_entry = trained_models.get(location_key)

    st.sidebar.header("Model")
    if trained_entry:
        trained_at: datetime = trained_entry["trained_at"]
        st.sidebar.success(
            f"Using a model retrained for {location_key} at {trained_at.strftime('%Y-%m-%d %H:%M UTC')}"
        )

    if st.sidebar.button("Retrain model for this location"):
        with st.spinner(f"Training a custom model for {location_key}…"):
            try:
                custom_model = retrain_model(history.frame, artifacts)
            except ValueError as exc:
                st.sidebar.error(str(exc))
            else:
                trained_entry = {
                    "model": custom_model,
                    "feature_columns": artifacts.get("feature_columns"),
                    "trained_at": datetime.utcnow(),
                }
                trained_models[location_key] = trained_entry
                st.session_state["trained_models"] = trained_models
                st.sidebar.success("Successfully retrained the model for this location.")

    recent_history = history.frame.tail(history_window)
    active_model = trained_entry["model"] if trained_entry else None
    active_features = trained_entry.get("feature_columns") if trained_entry else None
    forecast = forecast_next_horizon(
        history.frame,
        artifacts,
        model=active_model,
        feature_columns=active_features,
    )

    if unit_key == "f":
        history_series = c_to_f(recent_history["temp_mean_c"])
        forecast_series = forecast.set_index("forecast_date")["pred_temp_mean_f"]
    else:
        history_series = recent_history["temp_mean_c"]
        forecast_series = forecast.set_index("forecast_date")["pred_temp_mean_c"]

    last_observation = recent_history.index.max()
    st.markdown(
        f"**Latest observation:** {last_observation.date()} — "
        f"{format_temperature(history_series.iloc[-1], unit_key)}"
    )

    chart_df = (
        pd.concat(
            [
                history_series.to_frame(name="temperature").assign(series="Actual"),
                forecast_series.to_frame(name="temperature").assign(series="Forecast"),
            ]
        )
        .reset_index()
        .rename(columns={"index": "date"})
    )

    st.subheader("Observed vs Forecasted Average Temperature")
    st.vega_lite_chart(
        chart_df,
        {
            "mark": {"type": "line", "point": True},
            "encoding": {
                "x": {"field": "date", "type": "temporal", "title": "Date"},
                "y": {
                    "field": "temperature",
                    "type": "quantitative",
                    "title": f"Average temperature (°{'C' if unit_key == 'c' else 'F'})",
                },
                "color": {"field": "series", "type": "nominal"},
            },
        },
        width="stretch",
    )

    st.subheader("7-Day Forecast Details")
    display_forecast = forecast.copy()
    preferred_unit_col = "pred_temp_mean_f" if unit_key == "f" else "pred_temp_mean_c"
    display_forecast["Predicted Avg Temp (Preferred Unit)"] = display_forecast[preferred_unit_col]
    display_forecast = display_forecast.rename(
        columns={
            "forecast_date": "Date",
            "pred_temp_mean_c": "Predicted Avg Temp (°C)",
            "pred_temp_mean_f": "Predicted Avg Temp (°F)",
        }
    )
    display_forecast = display_forecast[
        [
            "Date",
            "Predicted Avg Temp (Preferred Unit)",
            "Predicted Avg Temp (°C)",
            "Predicted Avg Temp (°F)",
        ]
    ]
    st.dataframe(display_forecast, hide_index=True, use_container_width=True)

    preferred_forecast_col = "pred_temp_mean_f" if unit_key == "f" else "pred_temp_mean_c"
    forecast_chart = forecast.rename(columns={
        "forecast_date": "Date",
        preferred_forecast_col: "Predicted temperature",
    })
    forecast_chart = forecast_chart[["Date", "Predicted temperature"]]

    st.subheader("Forecast Trend")
    st.vega_lite_chart(
        forecast_chart,
        {
            "mark": {"type": "line", "point": True},
            "encoding": {
                "x": {"field": "Date", "type": "temporal", "title": "Date"},
                "y": {
                    "field": "Predicted temperature",
                    "type": "quantitative",
                    "title": f"Predicted average temperature (°{'C' if unit_key == 'c' else 'F'})",
                },
            },
        },
        use_container_width=True,
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Forecast horizon", f"{len(forecast)} days")
    preferred_col = "Predicted Avg Temp (Preferred Unit)"
    col2.metric(
        "Expected minimum",
        format_temperature(display_forecast[preferred_col].min(), unit_key),
    )
    col3.metric(
        "Expected maximum",
        format_temperature(display_forecast[preferred_col].max(), unit_key),
    )

    st.markdown("---")
    st.caption(
        f"Historical observations loaded from ``{history.source}``. "
        "The model artifact is reused as-is; no additional binaries are committed."
    )


if __name__ == "__main__":
    main()
