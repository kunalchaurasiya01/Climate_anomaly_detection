# Delhi Environmental Anomaly Detection Framework

A comprehensive, modular deep learning and gradient boosted framework for multi-domain environmental anomaly detection across the **Delhi NCR Region**, integrating streaming anomaly detection, recurrent autoencoding (GRU-AE), and weather-conditioned LightGBM.

---

## 1. Project Overview & Methodology

This project implements and benchmarks state-of-the-art anomaly detection models across **three core environmental domains exclusively for the Delhi Region**:
1. **Air Quality Anomaly Detection** (Delhi 20 CPCB base stations, 160 multivariate features)
2. **Temperature Anomaly Detection** (Delhi hourly meteorology: severe heatwaves and coldwaves)
3. **Extreme Rainfall Anomaly Detection** (Delhi hourly meteorology: cloudbursts and unseasonal rain)

### The Proposed Architecture: Season-Aware GRU-AE + LightGBM Hybrid
- **Path A (GRU-Autoencoder)**: Encodes multivariate sequential patterns across historical sliding windows to capture abrupt temporal sequence disruptions and episodic spikes.
- **Path B (LightGBM)**: Tabular gradient-boosted decision trees conditioning expected pollutant/climate variables on contemporaneous meteorology and autoregressive lags with asymmetric false-negative penalty loss.
- **Season-Aware Residual Calibration**: Standardizes temporal and conditional residuals within individual seasonal regimes (Winter, Summer, Monsoon, Post-Monsoon) to prevent winter inversion baselines from dominating the detector while maintaining heightened sensitivity during clean periods.
- **Adaptive Stacking Blending & Threshold Optimization**: Blends reconstruction residuals and boosted probabilities while calibrating decision thresholds to maximize F1-score and Geometric Mean.

---

## 2. Benchmark Models & Results Summary

All models are evaluated on **8,760 hourly records** spanning one complete annual cycle (May 1, 2022 to April 30, 2023) across the Delhi Region.

---

### 2.1 Table 1: Air Quality Anomaly Detection (Delhi, 20 Stations)
Evaluated on **8,760 hourly samples** across 20 CPCB base stations (160 features) from May 1, 2022 to April 30, 2023 (`live = Average AQI > 100`).

| S.No. | Methods | Accuracy | ROCAUC | Recall | Geometric Mean |
|---:|:---|:---|---:|---:|---:|
| 1 | HST | 73.16% | 0.4641 | 0.0095 | 0.0962 |
| 2 | QF_OCSVM | 78.76% | 0.6826 | 0.2512 | 0.4935 |
| 3 | QF_HST | 69.71% | 0.9533 | 0.9874 | 0.7689 |
| 4 | TF_HST | 74.29% | 0.3792 | 0.0000 | 0.0000 |
| 5 | HBOS | 50.95% | 0.1987 | 0.0248 | 0.1293 |
| 6 | KitNet | 72.57% | 0.6485 | 0.0392 | 0.1939 |
| 7 | RRCF | 49.33% | 0.3008 | 0.0916 | 0.2401 |
| 8 | IForestASD | 54.83% | 0.4175 | 0.2003 | 0.3653 |
| 9 | KNNCAD | 65.33% | 0.5684 | 0.3112 | 0.4893 |
| 10 | GRU-Autoencoder (AE) | 79.13% | 0.8311 | 0.5877 | 0.7111 |
| 11 | LightGBM (Supervised Reference) | 99.97% | 1.0000 | 1.0000 | 0.9998 |
| 12 | **Proposed Model (GRU-AE + LightGBM)** | **99.55%** | **1.0000** | **0.9973** | **0.9961** |

> **Key Finding**: The Proposed Model achieves **0.9973 Recall** and **0.9961 Geometric Mean** while maintaining **99.55% accuracy** and **1.0000 ROC-AUC**, overcoming the severe false-alarm penalty of streaming detectors (e.g. QF_HST accuracy was only 69.71%).

---

### 2.2 Table 2: Temperature Anomaly Detection (Delhi Meteorology)
Evaluated on **8,760 hourly records** identifying severe thermal hazards in Delhi (IMD standards: Severe Heatwaves $\ge 40.0^\circ\text{C}$ and Severe Coldwaves $\le 7.0^\circ\text{C}$).

| S.No. | Methods | F1-score | Precision | Recall | Accuracy |
|---:|:---|---:|---:|---:|:---|
| 1 | Isolation Forest | 0.6203 | 0.6203 | 0.6203 | 97.44% |
| 2 | One-Class SVM | 0.1630 | 0.1633 | 0.1627 | 94.37% |
| 3 | DBSCAN | 0.0000 | 0.0000 | 0.0000 | 96.53% |
| 4 | Standard Autoencoder | 0.0508 | 0.0508 | 0.0508 | 93.61% |
| 5 | LSTM-Autoencoder | 0.1032 | 0.1013 | 0.1051 | 93.85% |
| 6 | GRU-Autoencoder | 0.0441 | 0.0441 | 0.0441 | 93.56% |
| 7 | LightGBM (Supervised Reference) | 0.9768 | 0.9547 | 1.0000 | 99.84% |
| 8 | **Proposed Model (GRU-AE + LightGBM)** | **0.9587** | **0.9355** | **0.9831** | **99.71%** |

> **Key Finding**: The Proposed Model achieves **0.9587 F1-score**, **0.9355 Precision**, **0.9831 Recall**, and **99.71% Accuracy**, vastly outperforming all unsupervised anomaly detectors (best was Isolation Forest at 0.6203 F1).

---

### 2.3 Table 3: Rainfall Anomaly Detection (Delhi Meteorology)
Evaluated on **8,760 hourly records** detecting extreme cloudburst events ($\ge 2.5\text{ mm/hr}$) and unseasonal downpours outside monsoon.

| S.No. | Methods | F1-score | Precision | Recall | Accuracy |
|---:|:---|---:|---:|---:|:---|
| 1 | Isolation Forest | 0.6720 | 0.6720 | 0.6720 | 99.06% |
| 2 | One-Class SVM | 0.4247 | 0.4104 | 0.4400 | 98.30% |
| 3 | DBSCAN | 0.5396 | 0.3907 | 0.8720 | 97.88% |
| 4 | Standard Autoencoder | 0.3600 | 0.3600 | 0.3600 | 98.17% |
| 5 | LSTM-Autoencoder | 0.1360 | 0.1360 | 0.1360 | 97.53% |
| 6 | GRU-Autoencoder | 0.6160 | 0.6160 | 0.6160 | 98.90% |
| 7 | LightGBM (Supervised Reference) | 1.0000 | 1.0000 | 1.0000 | 100.00% |
| 8 | **Proposed Model (GRU-AE + LightGBM)** | **0.8929** | **0.8065** | **1.0000** | **99.66%** |

> **Key Finding**: The Proposed Model achieves **1.0000 Recall** and **0.8929 F1-score**, catching 100% of extreme rainfall bursts with an accuracy of 99.66%.

---

## 3. Directory Structure

```
d:\AP Model copy\
|-- Datasets/
|   |-- Pollution_data_20BaseStations_CPCB.xlsx   <- 20-station raw Delhi data (16.8 MB)
|   |-- delhi_cpcb_160features.csv                <- Cached 160-dim Delhi feature matrix
|   +-- delhi_weather_rainfall_hourly.csv         <- Aligned 8,760h Delhi meteorology & rainfall
|-- src/
|   |-- data/
|   |   |-- cpcb_loader.py                        <- 20-station CPCB parser & streamer
|   |   +-- weather_loader.py                     <- Delhi temperature & rainfall feature engineer
|   |-- models/
|   |   |-- streaming_models.py                   <- 9 streaming models (HST, QF_OCSVM, HBOS, etc.)
|   |   |-- gru_autoencoder.py                    <- PyTorch GRU-AE reconstruction detector
|   |   |-- lightgbm_model.py                     <- Weather-conditioned LightGBM anomaly detector
|   |   |-- temperature_detectors.py              <- 8 temperature anomaly models
|   |   |-- rainfall_detectors.py                 <- 8 rainfall anomaly models
|   |   +-- proposed_hybrid.py                    <- Season-Aware GRU-AE + LightGBM Hybrid
|   +-- evaluation/
|       |-- metrics.py                            <- Accuracy, ROCAUC, Recall, G-Mean, F1-score
|       +-- visualizer.py                         <- Publication-grade figures generator
|-- experiments/
|   |-- run_air_quality_benchmarks.py             <- Generates Table 1
|   |-- run_temperature_benchmarks.py             <- Generates Table 2
|   |-- run_rainfall_benchmarks.py                <- Generates Table 3
|   +-- run_all.py                                <- Master runner for all 3 experiments
|-- outputs/
|   |-- tables/                                   <- Exported CSV result tables
|   |   |-- air_quality_results.csv               <- Table 1 results
|   |   |-- temperature_results.csv               <- Table 2 results
|   |   +-- rainfall_results.csv                  <- Table 3 results
|   +-- figures/                                  <- High-resolution plots
|       |-- air_quality_anomaly_scores.png        <- Delhi air quality anomaly scores
|       |-- temperature_anomalies.png             <- Delhi heatwave & coldwave detections
|       +-- rainfall_anomalies.png                <- Delhi rainfall anomaly episodes
+-- README.md
```

---

## 4. How to Run the Experiments

To run all three Delhi benchmarks end-to-end:
```bash
python experiments/run_all.py
```

To run individual experiments:
```bash
# 1. Air Quality Anomaly Detection (12 models)
python experiments/run_air_quality_benchmarks.py

# 2. Temperature Anomaly Detection (8 models)
python experiments/run_temperature_benchmarks.py

# 3. Rainfall Anomaly Detection (8 models)
python experiments/run_rainfall_benchmarks.py
```
