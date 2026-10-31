"""
Delhi Meteorological, Temperature, and Rainfall Dataset Loader.
Loads hourly weather observations (temperature, precipitation, rain, humidity, wind, pressure),
computes seasonal indicators, cyclical temporal encodings, and domain-specific anomaly labels:
1. Temperature Anomaly Detection (Heatwaves and Coldwaves according to IMD standards)
2. Rainfall Anomaly Detection (Intense cloudbursts and unseasonal precipitation)
"""

import os
import pandas as pd
import numpy as np
from typing import Tuple


def load_delhi_weather_raw(filepath: str = "Datasets/delhi_weather_rainfall_hourly.csv") -> pd.DataFrame:
    """Loads raw hourly weather observations and derives base temporal and wind features."""
    if not os.path.exists(filepath):
        alt = os.path.join(os.path.dirname(__file__), "..", "..", filepath)
        if os.path.exists(alt):
            filepath = alt
        else:
            raise FileNotFoundError(f"Weather dataset not found at {filepath}")

    df = pd.read_csv(filepath)
    df['time'] = pd.to_datetime(df['time'])

    # Assign season:
    # 0: Winter (Dec 1 - Feb 15)
    # 1: Summer (Feb 16 - Jun 15)
    # 2: Monsoon (Jun 16 - Sep 30)
    # 3: Post-Monsoon (Oct 1 - Nov 30)
    month = df['time'].dt.month
    day = df['time'].dt.day

    def get_season(m, d):
        if (m == 12) or (m == 1) or (m == 2 and d <= 15):
            return 0  # Winter
        elif (m == 2 and d > 15) or (3 <= m <= 5) or (m == 6 and d <= 15):
            return 1  # Summer
        elif (m == 6 and d > 15) or (7 <= m <= 9):
            return 2  # Monsoon
        else:
            return 3  # Post-monsoon

    df['season'] = [get_season(m, d) for m, d in zip(month, day)]

    # Cyclical hour and day of year encodings
    df['hour_sin'] = np.sin(2 * np.pi * df['time'].dt.hour / 24.0)
    df['hour_cos'] = np.cos(2 * np.pi * df['time'].dt.hour / 24.0)
    df['day_sin'] = np.sin(2 * np.pi * df['time'].dt.dayofyear / 365.25)
    df['day_cos'] = np.cos(2 * np.pi * df['time'].dt.dayofyear / 365.25)

    # Wind components
    ws = df['wind_speed_10m']
    wd = np.radians(df['wind_direction_10m'])
    df['u_wind'] = -ws * np.sin(wd)
    df['v_wind'] = -ws * np.cos(wd)

    return df


def load_delhi_temperature_dataset(
    filepath: str = "Datasets/delhi_weather_rainfall_hourly.csv",
    heatwave_thresh: float = 40.0,
    coldwave_thresh: float = 7.0
) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Loads Delhi meteorological dataset configured for Temperature Anomaly Detection.
    Ground truth anomalies define extreme thermal hazards in Delhi (IMD standards):
    1. Heatwaves: Hourly temperature >= 40.0 °C (severe summer heat)
    2. Coldwaves: Hourly temperature <= 7.0 °C (severe winter cold)
    
    Returns:
        X (pd.DataFrame): Multivariate features including thermal lags, heat index, and diurnal stats
        y (pd.Series): Binary temperature anomaly ground truth
        timestamps (pd.Series): Hourly timestamps
    """
    df = load_delhi_weather_raw(filepath)
    timestamps = df['time']

    t = df['temperature_2m']
    rh = df['relative_humidity_2m']

    # Heat index / apparent thermal stress
    df['heat_index'] = t + 0.5555 * (6.11 * np.exp(5417.7530 * (1.0 / 273.16 - 1.0 / (273.15 + t))) * (rh / 100.0) - 10.0)

    # Autoregressive thermal persistence and rolling baseline
    df['temp_lag1'] = t.shift(1).bfill()
    df['temp_lag2'] = t.shift(2).bfill()
    df['temp_roll6_mean'] = t.rolling(6, min_periods=1).mean()
    df['temp_roll24_mean'] = t.rolling(24, min_periods=1).mean()
    df['temp_roll24_max'] = t.rolling(24, min_periods=1).max()
    df['temp_roll24_min'] = t.rolling(24, min_periods=1).min()
    df['temp_diurnal_range'] = df['temp_roll24_max'] - df['temp_roll24_min']
    df['temp_diurnal_dev'] = t - df['temp_roll24_mean']

    # Binary anomaly label: severe heatwave (>=40°C) or severe coldwave (<=7°C)
    heatwave = t >= heatwave_thresh
    coldwave = t <= coldwave_thresh
    y = (heatwave | coldwave).astype(int)

    feature_cols = [
        'temperature_2m', 'relative_humidity_2m', 'heat_index', 'surface_pressure',
        'wind_speed_10m', 'u_wind', 'v_wind', 'season', 'hour_sin', 'hour_cos',
        'day_sin', 'day_cos', 'temp_lag1', 'temp_lag2', 'temp_roll6_mean',
        'temp_roll24_mean', 'temp_diurnal_range', 'temp_diurnal_dev'
    ]
    X = df[feature_cols].copy()
    return X, y, timestamps


def load_delhi_rainfall_dataset(
    filepath: str = "Datasets/delhi_weather_rainfall_hourly.csv",
    rain_threshold_mm: float = 2.5
) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Loads Delhi meteorological dataset configured for Rainfall Anomaly Detection.
    Ground truth anomalies define extreme precipitation hazards:
    1. Intense rainfall: rain >= 2.5 mm/hr (IMD moderate/heavy rain threshold)
    2. Unseasonal rain: rain >= 1.0 mm/hr outside monsoon (season != 2)
    
    Returns:
        X (pd.DataFrame): Multivariate features including precipitation lags and rolling stats
        y (pd.Series): Binary rainfall anomaly ground truth
        timestamps (pd.Series): Hourly timestamps
    """
    df = load_delhi_weather_raw(filepath)
    timestamps = df['time']

    # Rainfall lags and rolling stats
    df['rain_lag1'] = df['rain'].shift(1).fillna(0.0)
    df['rain_lag2'] = df['rain'].shift(2).fillna(0.0)
    df['rain_roll3_mean'] = df['rain'].rolling(3, min_periods=1).mean()
    df['rain_roll6_max'] = df['rain'].rolling(6, min_periods=1).max()

    # Ground truth rainfall anomaly
    intense_rain = df['rain'] >= rain_threshold_mm
    unseasonal_rain = (df['rain'] >= 1.0) & (df['season'] != 2)
    y = (intense_rain | unseasonal_rain).astype(int)

    feature_cols = [
        'rain', 'precipitation', 'temperature_2m', 'relative_humidity_2m',
        'wind_speed_10m', 'surface_pressure', 'u_wind', 'v_wind',
        'season', 'hour_sin', 'hour_cos', 'day_sin', 'day_cos',
        'rain_lag1', 'rain_lag2', 'rain_roll3_mean', 'rain_roll6_max'
    ]
    X = df[feature_cols].copy()
    return X, y, timestamps
