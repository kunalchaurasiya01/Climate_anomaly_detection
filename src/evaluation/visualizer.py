"""
Visualization Suite for Publication-Grade Figures.
Generates:
1. Timestamps vs Anomaly Scores with episodic annotations (Air Quality)
2. Actual vs Predicted time-series forecasts (CO2, Temperature, Delhi AQI)
3. Rainfall Extreme Episodes with detected anomalies
4. Performance Metrics Comparison Bar Charts
"""

import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from typing import Dict, List


def plot_air_quality_anomaly_scores(
    timestamps: pd.Series,
    scores_dict: Dict[str, List[float]],
    output_path: str = "outputs/figures/air_quality_anomaly_scores.png"
):
    """
    Plots timestamps vs anomaly scores across models with event overlays (Diwali, Stubble Burning).
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    ts = pd.to_datetime(timestamps)
    fig, axes = plt.subplots(len(scores_dict), 1, figsize=(14, 2.8 * len(scores_dict)), sharex=True)
    if len(scores_dict) == 1:
        axes = [axes]

    start_stubble = pd.to_datetime('2022-10-01')
    end_stubble = pd.to_datetime('2023-02-28')
    diwali_date = pd.to_datetime('2022-10-24')

    for ax, (model_name, scores) in zip(axes, scores_dict.items()):
        s = np.array(scores)
        if len(s) > len(ts):
            s = s[:len(ts)]
        elif len(s) < len(ts):
            ts_sub = ts[:len(s)]
        else:
            ts_sub = ts

        ax.plot(ts_sub, s, label=model_name, linewidth=0.8, color='#1f77b4' if 'Proposed' not in model_name else '#d62728')
        # Annotate stubble burning period
        ax.axvspan(start_stubble, end_stubble, color='palegreen', alpha=0.35, label='Stubble Season (Oct-Feb)')
        # Annotate Diwali
        ax.axvline(diwali_date, color='hotpink', linestyle='--', linewidth=1.5, label='Diwali (Oct 24)')

        ax.set_title(f"Model: {model_name}", fontsize=11, fontweight='bold')
        ax.set_ylabel("Score", fontsize=9)
        ax.grid(True, linestyle=':', alpha=0.6)
        if ax == axes[0]:
            ax.legend(loc='upper right', fontsize=8)

    plt.xlabel("Timeline", fontsize=11)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_temporal_forecast(
    dates: pd.Series,
    y_true: np.ndarray,
    predictions_dict: Dict[str, np.ndarray],
    title: str = "Temporal Forecast Comparison",
    output_path: str = "outputs/figures/temporal_forecast.png"
):
    """
    Plots true values vs model forecasts.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.figure(figsize=(14, 6))
    plt.plot(dates, y_true, label="Ground Truth", color='black', linewidth=2, linestyle='-')

    colors = ['#2ca02c', '#1f77b4', '#ff7f0e', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#d62728']
    for idx, (m_name, y_pred) in enumerate(predictions_dict.items()):
        c = '#d62728' if 'Proposed' in m_name else colors[idx % len(colors)]
        lw = 2.2 if 'Proposed' in m_name else 1.2
        ls = '-' if 'Proposed' in m_name else '--'
        plt.plot(dates, y_pred, label=m_name, color=c, linewidth=lw, linestyle=ls)

    plt.title(title, fontsize=13, fontweight='bold')
    plt.xlabel("Date", fontsize=11)
    plt.ylabel("Value", fontsize=11)
    plt.legend(loc='best', fontsize=9)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_temperature_anomalies(
    timestamps: pd.Series,
    temperature: pd.Series,
    anomaly_flags: np.ndarray,
    model_name: str = "Proposed Model",
    output_path: str = "outputs/figures/temperature_anomalies.png"
):
    """
    Plots Delhi temperature time series with flagged thermal anomaly episodes (Heatwaves & Coldwaves).
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.figure(figsize=(14, 5))
    ts = pd.to_datetime(timestamps)
    temp = np.array(temperature)
    plt.plot(ts, temp, label="Observed Temperature (°C)", color='#ff7f0e', linewidth=0.9, alpha=0.85)

    anom_mask = (anomaly_flags == 1)
    if anom_mask.sum() > 0:
        # Split heatwave (>=40) and coldwave (<=7) for distinct coloring
        heat_mask = anom_mask & (temp >= 40.0)
        cold_mask = anom_mask & (temp <= 7.0)
        other_mask = anom_mask & (~heat_mask) & (~cold_mask)

        if heat_mask.sum() > 0:
            plt.scatter(
                ts[heat_mask], temp[heat_mask],
                color='red', s=22, label=f"Severe Heatwaves ≥40°C ({model_name})", zorder=5
            )
        if cold_mask.sum() > 0:
            plt.scatter(
                ts[cold_mask], temp[cold_mask],
                color='deepskyblue', s=22, label=f"Severe Coldwaves ≤7°C ({model_name})", zorder=5
            )
        if other_mask.sum() > 0:
            plt.scatter(
                ts[other_mask], temp[other_mask],
                color='purple', s=20, label=f"Thermal Anomalies ({model_name})", zorder=5
            )

    plt.axhline(40.0, color='crimson', linestyle='--', linewidth=1.0, alpha=0.7, label='IMD Heatwave Threshold (40°C)')
    plt.axhline(7.0, color='dodgerblue', linestyle='--', linewidth=1.0, alpha=0.7, label='IMD Coldwave Threshold (7°C)')

    plt.title(f"Delhi Temperature Anomaly Detection (Heatwaves & Coldwaves) - {model_name}", fontsize=13, fontweight='bold')
    plt.xlabel("Timeline", fontsize=11)
    plt.ylabel("Temperature (°C)", fontsize=11)
    plt.legend(loc='lower left', fontsize=8.5, ncol=2)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_rainfall_anomalies(
    timestamps: pd.Series,
    rain: pd.Series,
    y_pred: np.ndarray,
    model_name: str = "GRU-AE + LightGBM (season-aware)",
    output_path: str = "outputs/figures/rainfall_anomalies.png",
    y_true: np.ndarray = None
):
    """
    Plots rainfall time series with TP (green), Missed/FN (orange ×), and False alarm/FP (red).
    When y_true is provided, correctly labels TP/FN/FP.
    When y_true is not provided, all predictions shown as detected anomalies.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    ts = pd.to_datetime(pd.Series(timestamps)).reset_index(drop=True)
    rain_arr = np.asarray(rain, dtype=float)
    yp = np.asarray(y_pred, dtype=int)

    plt.figure(figsize=(14, 5))
    plt.plot(ts, rain_arr, color="#1f77b4", linewidth=0.7, label="Rain (mm/hr)")

    if y_true is not None:
        yt = np.asarray(y_true, dtype=int)
        tp_mask = (yt == 1) & (yp == 1)
        fn_mask = (yt == 1) & (yp == 0)
        fp_mask = (yt == 0) & (yp == 1)

        plt.scatter(ts[tp_mask], rain_arr[tp_mask],
                    color="green", s=22, zorder=5,
                    label=f"True positive ({int(tp_mask.sum())})")
        plt.scatter(ts[fn_mask], rain_arr[fn_mask],
                    color="orange", marker="x", s=40, linewidths=1.2, zorder=5,
                    label=f"Missed ({int(fn_mask.sum())})")
        plt.scatter(ts[fp_mask], rain_arr[fp_mask],
                    color="red", s=22, zorder=5,
                    label=f"False alarm ({int(fp_mask.sum())})")
    else:
        anom_mask = (yp == 1)
        plt.scatter(ts[anom_mask], rain_arr[anom_mask],
                    color="green", s=22, zorder=5,
                    label=f"Detected anomalies ({int(anom_mask.sum())})")

    plt.title(f"Delhi rainfall anomaly detection (held-out blocks) - {model_name}",
              fontsize=12, fontweight="bold")
    plt.xlabel("Date", fontsize=11)
    plt.ylabel("Rainfall (mm/hr)", fontsize=11)
    plt.legend(loc="upper right", fontsize=9)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
