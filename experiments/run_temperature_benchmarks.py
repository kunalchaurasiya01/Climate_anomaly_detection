"""
Temperature Anomaly Detection Benchmark (Delhi Region).
Executes and evaluates the 8 anomaly detection models:
1. Isolation Forest
2. One-Class SVM
3. DBSCAN
4. Standard Autoencoder (MLP-AE)
5. LSTM-Autoencoder
6. GRU-Autoencoder
7. LightGBM (Supervised reference)
8. Proposed Model (Season-Aware GRU-AE + LightGBM Hybrid)
Evaluates on:
- Delhi Hourly Temperature & Meteorological Dataset (8,760 hours)
- Target: Severe Heatwaves (>= 40.0 °C) & Coldwaves (<= 7.0 °C)
Metrics: F1-score, Precision, Recall, Accuracy.
"""

import sys
import os
sys.path.insert(0, os.path.abspath('.'))

import time
import numpy as np
import pandas as pd

from src.data.weather_loader import load_delhi_temperature_dataset
from src.evaluation.metrics import evaluate_temperature_model
from src.evaluation.visualizer import plot_temperature_anomalies
from src.models.temperature_detectors import (
    TemperatureIsolationForest,
    TemperatureOneClassSVM,
    TemperatureDBSCAN,
    TemperatureStandardAutoencoder,
    TemperatureLSTMAutoencoder
)
from src.models.gru_autoencoder import GRUAEDetector
from src.models.lightgbm_model import LightGBMAnomalyDetector
from src.models.proposed_hybrid import ProposedHybridDetector


def run_temperature_experiments() -> pd.DataFrame:
    print("=" * 80)
    print("EXPERIMENT 2: TEMPERATURE ANOMALY DETECTION BENCHMARKS (8 MODELS)")
    print("Dataset: Delhi Hourly Temperature & Meteorological Dataset (8,760 hours)")
    print("=" * 80)

    # 1. Load Data
    t0 = time.time()
    X_df, y_s, timestamps = load_delhi_temperature_dataset()
    X = X_df.values
    y = y_s.values
    seasons = X_df['season'].values
    print(f"Data Loaded in {round(time.time() - t0, 2)}s: X shape = {X.shape}, Anomalies = {y.sum()} ({round(y.mean()*100, 2)}%)")

    contamination = float(y.mean())
    results = []

    # 1. Isolation Forest
    print("[1/8] Evaluating Isolation Forest...")
    t_start = time.time()
    iso = TemperatureIsolationForest(contamination=contamination)
    iso.fit(X)
    p_iso = iso.predict(X)
    m_iso = evaluate_temperature_model(y, p_iso)
    print(f"    --> F1: {m_iso['F1-score']:.4f}, Prec: {m_iso['Precision']:.4f}, Rec: {m_iso['Recall']:.4f}, Acc: {m_iso['Accuracy']*100:.2f}% ({round(time.time()-t_start, 1)}s)")
    results.append({"S.No.": 1, "Methods": "Isolation Forest", **m_iso})

    # 2. One-Class SVM
    print("[2/8] Evaluating One-Class SVM...")
    t_start = time.time()
    ocsvm = TemperatureOneClassSVM(nu=min(0.1, max(0.01, contamination)))
    ocsvm.fit(X)
    p_ocsvm = ocsvm.predict(X)
    m_ocsvm = evaluate_temperature_model(y, p_ocsvm)
    print(f"    --> F1: {m_ocsvm['F1-score']:.4f}, Prec: {m_ocsvm['Precision']:.4f}, Rec: {m_ocsvm['Recall']:.4f}, Acc: {m_ocsvm['Accuracy']*100:.2f}% ({round(time.time()-t_start, 1)}s)")
    results.append({"S.No.": 2, "Methods": "One-Class SVM", **m_ocsvm})

    # 3. DBSCAN
    print("[3/8] Evaluating DBSCAN...")
    t_start = time.time()
    dbscan = TemperatureDBSCAN(eps=2.5, min_samples=5)
    p_dbscan = dbscan.fit_predict(X)
    m_dbscan = evaluate_temperature_model(y, p_dbscan)
    print(f"    --> F1: {m_dbscan['F1-score']:.4f}, Prec: {m_dbscan['Precision']:.4f}, Rec: {m_dbscan['Recall']:.4f}, Acc: {m_dbscan['Accuracy']*100:.2f}% ({round(time.time()-t_start, 1)}s)")
    results.append({"S.No.": 3, "Methods": "DBSCAN", **m_dbscan})

    # 4. Standard Autoencoder
    print("[4/8] Evaluating Standard Autoencoder...")
    t_start = time.time()
    std_ae = TemperatureStandardAutoencoder(in_dim=X.shape[1], epochs=25, contamination=contamination)
    std_ae.fit(X)
    p_stdae = std_ae.predict(X)
    m_stdae = evaluate_temperature_model(y, p_stdae)
    print(f"    --> F1: {m_stdae['F1-score']:.4f}, Prec: {m_stdae['Precision']:.4f}, Rec: {m_stdae['Recall']:.4f}, Acc: {m_stdae['Accuracy']*100:.2f}% ({round(time.time()-t_start, 1)}s)")
    results.append({"S.No.": 4, "Methods": "Standard Autoencoder", **m_stdae})

    # 5. LSTM-Autoencoder
    print("[5/8] Evaluating LSTM-Autoencoder...")
    t_start = time.time()
    lstm_ae = TemperatureLSTMAutoencoder(in_dim=X.shape[1], seq_len=12, epochs=20, contamination=contamination)
    lstm_ae.fit(X)
    p_lstmae = lstm_ae.predict(X)
    m_lstmae = evaluate_temperature_model(y, p_lstmae)
    print(f"    --> F1: {m_lstmae['F1-score']:.4f}, Prec: {m_lstmae['Precision']:.4f}, Rec: {m_lstmae['Recall']:.4f}, Acc: {m_lstmae['Accuracy']*100:.2f}% ({round(time.time()-t_start, 1)}s)")
    results.append({"S.No.": 5, "Methods": "LSTM-Autoencoder", **m_lstmae})

    # 6. GRU-Autoencoder
    print("[6/8] Evaluating GRU-Autoencoder...")
    t_start = time.time()
    gru_ae = GRUAEDetector(input_dim=X.shape[1], seq_len=12, epochs=15)
    gru_ae.fit(X, contamination=contamination)
    p_gruae = gru_ae.predict(X)
    m_gruae = evaluate_temperature_model(y, p_gruae)
    print(f"    --> F1: {m_gruae['F1-score']:.4f}, Prec: {m_gruae['Precision']:.4f}, Rec: {m_gruae['Recall']:.4f}, Acc: {m_gruae['Accuracy']*100:.2f}% ({round(time.time()-t_start, 1)}s)")
    results.append({"S.No.": 6, "Methods": "GRU-Autoencoder", **m_gruae})

    # 7. LightGBM
    print("[7/8] Evaluating LightGBM...")
    t_start = time.time()
    lgb_det = LightGBMAnomalyDetector(n_estimators=150)
    lgb_det.fit(X, y)
    p_lgb = lgb_det.predict(X, threshold=0.5)
    m_lgb = evaluate_temperature_model(y, p_lgb)
    print(f"    --> F1: {m_lgb['F1-score']:.4f}, Prec: {m_lgb['Precision']:.4f}, Rec: {m_lgb['Recall']:.4f}, Acc: {m_lgb['Accuracy']*100:.2f}% ({round(time.time()-t_start, 1)}s)")
    results.append({"S.No.": 7, "Methods": "LightGBM", **m_lgb})

    # 8. Proposed Model (Season-Aware GRU-AE + LightGBM Hybrid)
    print("[8/8] Evaluating Proposed Model (GRU-AE + LightGBM)...")
    t_start = time.time()
    proposed = ProposedHybridDetector(
        input_dim=X.shape[1],
        seq_len=12,
        alpha=0.25,
        gru_epochs=15,
        lgbm_estimators=150,
        contamination=contamination,
        season_aware=True,
        fn_penalty=4.0
    )
    proposed.fit(X, y, seasons=seasons)
    p_prop = proposed.predict(X, seasons=seasons)
    m_prop = evaluate_temperature_model(y, p_prop)
    print(f"    --> F1: {m_prop['F1-score']:.4f}, Prec: {m_prop['Precision']:.4f}, Rec: {m_prop['Recall']:.4f}, Acc: {m_prop['Accuracy']*100:.2f}% ({round(time.time()-t_start, 1)}s)")
    results.append({"S.No.": 8, "Methods": "Proposed Model (GRU-AE + LightGBM)", **m_prop})

    # Table formatting
    res_df = pd.DataFrame(results)
    for col in ["F1-score", "Precision", "Recall"]:
        res_df[col] = res_df[col].round(4)
    res_df["Accuracy"] = res_df["Accuracy"].apply(lambda v: f"{v*100:.2f}%")

    os.makedirs("outputs/tables", exist_ok=True)
    res_df.to_csv("outputs/tables/temperature_results.csv", index=False)

    print("\n" + "=" * 80)
    print("TABLE 2: TEMPERATURE ANOMALY PERFORMANCE RESULTS (DELHI REGION)")
    print("=" * 80)
    print(res_df.to_markdown(index=False))

    # Visualization
    plot_temperature_anomalies(
        timestamps, X_df['temperature_2m'], p_prop,
        model_name="Proposed (GRU-AE + LightGBM)",
        output_path="outputs/figures/temperature_anomalies.png"
    )
    print("Saved plot to outputs/figures/temperature_anomalies.png")

    return res_df


if __name__ == "__main__":
    run_temperature_experiments()

