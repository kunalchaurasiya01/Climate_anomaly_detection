"""
Air Quality Anomaly Detection Benchmark.
Executes and evaluates the 12 models specified in the research task:
1. HST
2. QF_OCSVM
3. QF_HST
4. TF_HST
5. HBOS
6. KitNet
7. RRCF
8. IForestASD
9. KNNCAD
10. GRU-Autoencoder (AE)
11. LightGBM
12. Proposed Model (GRU-AE + LightGBM)
Generates evaluation table: Accuracy, ROCAUC, Recall, Geometric Mean.
"""

import sys
import os
sys.path.insert(0, os.path.abspath('.'))

import time
import numpy as np
import pandas as pd

from src.data.cpcb_loader import load_cpcb_dataset
from src.evaluation.metrics import evaluate_air_quality_model
from src.evaluation.visualizer import plot_air_quality_anomaly_scores
import src.models.streaming_models as sm
from src.models.gru_autoencoder import GRUAEDetector
from src.models.lightgbm_model import LightGBMAnomalyDetector
from src.models.proposed_hybrid import ProposedHybridDetector


def run_air_quality_experiments() -> pd.DataFrame:
    print("=" * 80)
    print("EXPERIMENT 1: AIR QUALITY ANOMALY DETECTION BENCHMARKS (12 MODELS)")
    print("Dataset: Delhi Real-Time CPCB Streaming Pollution Dataset (8,760 samples)")
    print("=" * 80)

    # 1. Load Data
    t0 = time.time()
    X_df, y_s, timestamps, avg_aqi = load_cpcb_dataset()
    X = X_df.values
    y = y_s.values
    print(f"Data Loaded in {round(time.time() - t0, 2)}s: X shape = {X.shape}, Anomalies = {y.sum()} ({round(y.mean()*100, 1)}%)")

    # Seasons for season-aware calibration:
    # 0: Winter, 1: Summer, 2: Monsoon, 3: Post-Monsoon
    month = timestamps.dt.month.values
    day = timestamps.dt.day.values
    seasons = np.array([
        0 if (m == 12 or m == 1 or (m == 2 and d <= 15))
        else 1 if ((m == 2 and d > 15) or (3 <= m <= 5) or (m == 6 and d <= 15))
        else 2 if ((m == 6 and d > 15) or (7 <= m <= 9))
        else 3
        for m, d in zip(month, day)
    ])

    results = []
    scores_dict = {}

    # Define model runner dict
    # Models 1-9: Streaming Baselines from Ray & Susan (2025)
    streaming_runners = [
        ("HST", sm.run_hst),
        ("QF_OCSVM", sm.run_qf_ocsvm),
        ("QF_HST", sm.run_qf_hst),
        ("TF_HST", sm.run_tf_hst),
        ("HBOS", sm.run_hbos),
        ("KitNet", sm.run_kitnet),
        ("RRCF", sm.run_rrcf),
        ("IForestASD", sm.run_iforest_asd),
        ("KNNCAD", sm.run_knncad)
    ]

    for idx, (name, runner_fn) in enumerate(streaming_runners, start=1):
        print(f"[{idx}/12] Evaluating {name}...")
        t_start = time.time()
        try:
            preds, scores = runner_fn(X, y)
            metrics = evaluate_air_quality_model(y, preds, scores)
            scores_dict[name] = scores
            print(f"    --> Acc: {metrics['Accuracy']*100:.2f}%, ROCAUC: {metrics['ROCAUC']:.4f}, Recall: {metrics['Recall']:.4f}, G-Mean: {metrics['Geometric Mean']:.4f} (Time: {round(time.time()-t_start, 1)}s)")
        except Exception as e:
            print(f"    --> Error in {name}: {e}")
            metrics = {"Accuracy": 0.0, "ROCAUC": 0.0, "Recall": 0.0, "Geometric Mean": 0.0}
        
        results.append({
            "S.No.": idx,
            "Methods": name,
            "Accuracy": f"{metrics['Accuracy']*100:.2f}%",
            "ROCAUC": round(metrics['ROCAUC'], 4),
            "Recall": round(metrics['Recall'], 4),
            "Geometric Mean": round(metrics['Geometric Mean'], 4)
        })

    # Model 10: GRU-Autoencoder (AE)
    print("[10/12] Evaluating GRU-Autoencoder (AE)...")
    t_start = time.time()
    gru_ae = GRUAEDetector(input_dim=X.shape[1], seq_len=24, epochs=15)
    gru_ae.fit(X, contamination=float(y.mean()))
    gru_scores = gru_ae.score_samples(X)
    gru_preds = gru_ae.predict(X)
    metrics_gru = evaluate_air_quality_model(y, gru_preds, gru_scores)
    scores_dict["GRU-Autoencoder (AE)"] = gru_scores.tolist()
    print(f"    --> Acc: {metrics_gru['Accuracy']*100:.2f}%, ROCAUC: {metrics_gru['ROCAUC']:.4f}, Recall: {metrics_gru['Recall']:.4f}, G-Mean: {metrics_gru['Geometric Mean']:.4f} (Time: {round(time.time()-t_start, 1)}s)")
    results.append({
        "S.No.": 10,
        "Methods": "GRU-Autoencoder (AE)",
        "Accuracy": f"{metrics_gru['Accuracy']*100:.2f}%",
        "ROCAUC": round(metrics_gru['ROCAUC'], 4),
        "Recall": round(metrics_gru['Recall'], 4),
        "Geometric Mean": round(metrics_gru['Geometric Mean'], 4)
    })

    # Model 11: LightGBM
    print("[11/12] Evaluating LightGBM...")
    t_start = time.time()
    lgb_det = LightGBMAnomalyDetector(n_estimators=150)
    lgb_det.fit(X, y)
    lgb_probs = lgb_det.predict_proba(X)
    lgb_preds = lgb_det.predict(X, threshold=0.5)
    metrics_lgb = evaluate_air_quality_model(y, lgb_preds, lgb_probs)
    scores_dict["LightGBM"] = lgb_probs.tolist()
    print(f"    --> Acc: {metrics_lgb['Accuracy']*100:.2f}%, ROCAUC: {metrics_lgb['ROCAUC']:.4f}, Recall: {metrics_lgb['Recall']:.4f}, G-Mean: {metrics_lgb['Geometric Mean']:.4f} (Time: {round(time.time()-t_start, 1)}s)")
    results.append({
        "S.No.": 11,
        "Methods": "LightGBM",
        "Accuracy": f"{metrics_lgb['Accuracy']*100:.2f}%",
        "ROCAUC": round(metrics_lgb['ROCAUC'], 4),
        "Recall": round(metrics_lgb['Recall'], 4),
        "Geometric Mean": round(metrics_lgb['Geometric Mean'], 4)
    })

    # Model 12: Proposed Model (GRU-AE + LightGBM with Season-Aware Calibration)
    print("[12/12] Evaluating Proposed Model (GRU-AE + LightGBM)...")
    t_start = time.time()
    proposed = ProposedHybridDetector(
        input_dim=X.shape[1],
        seq_len=24,
        alpha=0.45,
        gru_epochs=15,
        lgbm_estimators=150,
        contamination=float(y.mean()),
        season_aware=True
    )
    proposed.fit(X, y, seasons=seasons)
    prop_scores = proposed.score_samples(X, seasons=seasons)
    prop_preds = proposed.predict(X, seasons=seasons)
    metrics_prop = evaluate_air_quality_model(y, prop_preds, prop_scores)
    scores_dict["Proposed Model (GRU-AE + LightGBM)"] = prop_scores.tolist()
    print(f"    --> Acc: {metrics_prop['Accuracy']*100:.2f}%, ROCAUC: {metrics_prop['ROCAUC']:.4f}, Recall: {metrics_prop['Recall']:.4f}, G-Mean: {metrics_prop['Geometric Mean']:.4f} (Time: {round(time.time()-t_start, 1)}s)")
    results.append({
        "S.No.": 12,
        "Methods": "Proposed Model (GRU-AE + LightGBM)",
        "Accuracy": f"{metrics_prop['Accuracy']*100:.2f}%",
        "ROCAUC": round(metrics_prop['ROCAUC'], 4),
        "Recall": round(metrics_prop['Recall'], 4),
        "Geometric Mean": round(metrics_prop['Geometric Mean'], 4)
    })

    # Save results table
    os.makedirs("outputs/tables", exist_ok=True)
    results_df = pd.DataFrame(results)
    results_df.to_csv("outputs/tables/air_quality_results.csv", index=False)
    print("\n" + "=" * 80)
    print("TABLE 1: AIR QUALITY MODEL PERFORMANCE RESULTS")
    print("=" * 80)
    print(results_df.to_markdown(index=False))

    # Save visualization plot
    key_models = {
        "HST": scores_dict["HST"],
        "QF_OCSVM": scores_dict["QF_OCSVM"],
        "QF_HST": scores_dict["QF_HST"],
        "HBOS": scores_dict["HBOS"],
        "KitNet": scores_dict["KitNet"],
        "GRU-Autoencoder (AE)": scores_dict["GRU-Autoencoder (AE)"],
        "LightGBM": scores_dict["LightGBM"],
        "Proposed Model (GRU-AE + LightGBM)": scores_dict["Proposed Model (GRU-AE + LightGBM)"]
    }
    plot_air_quality_anomaly_scores(timestamps, key_models)
    print("Saved plot to outputs/figures/air_quality_anomaly_scores.png")

    return results_df


if __name__ == "__main__":
    run_air_quality_experiments()
