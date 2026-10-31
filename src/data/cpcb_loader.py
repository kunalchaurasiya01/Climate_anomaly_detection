"""
CPCB 20-Station Real-Time Air Pollution Dataset Loader.
Extracts 160 multivariate gaseous emissions features across 20 Delhi base stations,
aligned timestamps, Average AQI, and ground-truth anomaly annotations.
Reference: Ray & Susan (2025).
"""

import os
import pandas as pd
from typing import Tuple, Optional

POLLUTANT_COLS = ['PM2.5', 'PM10', 'NO', 'NO2', 'NH3', 'SO2', 'CO', 'Ozone']

STATION_SHEETS = [
    '1. Anand Vihar', '2. Ashok Vihar', '3.Bawana', '4.Dilshad Garden',
    '5.Dwarka Sector-8', '6.ITO', '7. Mandir Marg', '8.Najafgarh',
    '9.Narela', '10.Okhala Phase-2', '11.Punjabo bagh', '12.RK Puram',
    '13.Rohini', '14.Shadipur', '15.Sirifort', '16.Jawaharlal Nehru Stadium',
    '17.Major Dyanchand Stadium', '18.Wazirpur', '19.Jahagirpuri', '20.Patparganj'
]


def load_cpcb_dataset(
    excel_path: str = "Datasets/Pollution_data_20BaseStations_CPCB.xlsx",
    cache_csv: Optional[str] = "Datasets/delhi_cpcb_160features.csv"
) -> Tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """
    Loads and parses the 20-station CPCB Excel workbook.
    
    Returns:
        X (pd.DataFrame): 8760 x 160 features (20 stations * 8 pollutants)
        y (pd.Series): Binary anomaly labels (1: AQI > 100, 0: Normal)
        timestamps (pd.Series): Datetime index/timestamps
        avg_aqi (pd.Series): Mean AQI across all 20 stations
    """
    # Check cache first
    if cache_csv and os.path.exists(cache_csv):
        cached_df = pd.read_csv(cache_csv)
        timestamps = pd.to_datetime(cached_df['Timestamp'])
        y = cached_df['live'].astype(int)
        avg_aqi = cached_df['Average AQI']
        feature_cols = [c for c in cached_df.columns if c not in ['Timestamp', 'live', 'Average AQI']]
        X = cached_df[feature_cols]
        return X, y, timestamps, avg_aqi

    if not os.path.exists(excel_path):
        # Fallback check
        alt_path = os.path.join(os.path.dirname(__file__), "..", "..", excel_path)
        if os.path.exists(alt_path):
            excel_path = alt_path
        else:
            raise FileNotFoundError(f"CPCB Excel dataset not found at {excel_path}")

    xl = pd.ExcelFile(excel_path)
    summary_df = xl.parse('Summary')
    timestamps = pd.to_datetime(summary_df['Timestamp'])
    avg_aqi = summary_df['Average AQI']
    y = summary_df['live'].astype(int)

    station_dfs = []
    for sheet in STATION_SHEETS:
        df_stn = xl.parse(sheet)
        # Handle pollutant columns, fill missing/NaNs
        sub = df_stn[POLLUTANT_COLS].copy()
        sub = sub.ffill().bfill().fillna(0.0)
        # Clean prefix
        clean_name = sheet.split('. ')[-1].strip().replace(' ', '_')
        sub.columns = [f"{clean_name}_{col}" for col in POLLUTANT_COLS]
        station_dfs.append(sub)

    X = pd.concat(station_dfs, axis=1)

    # Cache for fast future loading
    if cache_csv:
        full_df = pd.concat([pd.Series(timestamps, name='Timestamp'), X, avg_aqi, y], axis=1)
        full_df.to_csv(cache_csv, index=False)

    return X, y, timestamps, avg_aqi

