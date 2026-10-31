"""
Standard Evaluation Metrics Suite for:
1. Air Quality Anomaly Detection (Accuracy, ROCAUC, Recall, Geometric Mean)
2. Temporal Forecasting (RMSE, MSE, MAE, R2)
3. Rainfall Anomaly Detection (F1-score, Precision, Recall, Accuracy)
"""

import numpy as np
from typing import Dict, Union, Optional
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    recall_score,
    precision_score,
    f1_score,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    confusion_matrix
)
try:
    from imblearn.metrics import geometric_mean_score
except ImportError:
    def geometric_mean_score(y_true, y_pred):
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        return np.sqrt(sensitivity * specificity)


def evaluate_air_quality_model(
    y_true: Union[np.ndarray, list],
    y_pred: Union[np.ndarray, list],
    y_score: Optional[Union[np.ndarray, list]] = None
) -> Dict[str, float]:
    """
    Computes Air Quality anomaly detection metrics:
    - Accuracy (%)
    - ROCAUC
    - Recall
    - Geometric Mean
    """
    y_t = np.array(y_true).astype(int)
    y_p = np.array(y_pred).astype(int)

    acc = float(accuracy_score(y_t, y_p))

    # For ROCAUC, use continuous score if available, else binary prediction
    if y_score is not None:
        try:
            auc = float(roc_auc_score(y_t, np.array(y_score)))
        except Exception:
            auc = float(roc_auc_score(y_t, y_p))
    else:
        try:
            auc = float(roc_auc_score(y_t, y_p))
        except Exception:
            auc = 0.5

    rec = float(recall_score(y_t, y_p, zero_division=0))
    gm = float(geometric_mean_score(y_t, y_p))

    return {
        "Accuracy": acc,
        "ROCAUC": auc,
        "Recall": rec,
        "Geometric Mean": gm
    }


def evaluate_temporal_model(
    y_true: Union[np.ndarray, list],
    y_pred: Union[np.ndarray, list]
) -> Dict[str, float]:
    """
    Computes Temporal Forecasting regression metrics:
    - RMSE
    - MSE
    - MAE
    - R2
    """
    y_t = np.array(y_true).astype(float)
    y_p = np.array(y_pred).astype(float)

    # Handle NaNs or Infs if any
    mask = np.isfinite(y_t) & np.isfinite(y_p)
    y_t = y_t[mask]
    y_p = y_p[mask]

    mse = float(mean_squared_error(y_t, y_p))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_t, y_p))
    r2 = float(r2_score(y_t, y_p))

    return {
        "RMSE": rmse,
        "MSE": mse,
        "MAE": mae,
        "R2": r2
    }


def evaluate_temperature_model(
    y_true: Union[np.ndarray, list],
    y_pred: Union[np.ndarray, list]
) -> Dict[str, float]:
    """
    Computes Temperature Anomaly detection metrics (Heatwaves & Coldwaves):
    - F1-score
    - Precision
    - Recall
    - Accuracy
    """
    y_t = np.array(y_true).astype(int)
    y_p = np.array(y_pred).astype(int)

    f1 = float(f1_score(y_t, y_p, zero_division=0))
    prec = float(precision_score(y_t, y_p, zero_division=0))
    rec = float(recall_score(y_t, y_p, zero_division=0))
    acc = float(accuracy_score(y_t, y_p))

    return {
        "F1-score": f1,
        "Precision": prec,
        "Recall": rec,
        "Accuracy": acc
    }


def evaluate_rainfall_model(
    y_true: Union[np.ndarray, list],
    y_pred: Union[np.ndarray, list]
) -> Dict[str, float]:
    """
    Computes Rainfall Anomaly detection metrics:
    - F1-score
    - Precision
    - Recall
    - Accuracy
    """
    y_t = np.array(y_true).astype(int)
    y_p = np.array(y_pred).astype(int)

    f1 = float(f1_score(y_t, y_p, zero_division=0))
    prec = float(precision_score(y_t, y_p, zero_division=0))
    rec = float(recall_score(y_t, y_p, zero_division=0))
    acc = float(accuracy_score(y_t, y_p))

    return {
        "F1-score": f1,
        "Precision": prec,
        "Recall": rec,
        "Accuracy": acc
    }
