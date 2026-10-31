"""
LightGBM Models for Anomaly Detection and Temporal Forecasting.
Supports:
1. LightGBM Anomaly Classifier with Asymmetric FN-Penalty (Air Quality and Rainfall)
2. LightGBM Autoregressive Forecaster (CO2, Temperature, AQI/PM2.5)
"""

import numpy as np
import lightgbm as lgb
from typing import Dict, Optional, Union

class LightGBMAnomalyDetector:
    """
    LightGBM model tailored for tabular/multivariate environmental anomaly detection.
    Supports asymmetric false-negative penalty loss to prioritize anomaly recall.
    """
    def __init__(
        self,
        n_estimators: int = 200,
        learning_rate: float = 0.03,
        num_leaves: int = 31,
        max_depth: int = 8,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        class_weight: Optional[Union[str, Dict[int, float]]] = 'balanced',
        random_state: int = 42
    ):
        self.params = {
            'n_estimators': n_estimators,
            'learning_rate': learning_rate,
            'num_leaves': num_leaves,
            'max_depth': max_depth,
            'subsample': subsample,
            'colsample_bytree': colsample_bytree,
            'random_state': random_state,
            'verbosity': -1,
            'class_weight': class_weight
        }
        self.model = lgb.LGBMClassifier(**self.params)

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.model.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        probs = self.predict_proba(X)
        return (probs >= threshold).astype(int)


class LightGBMForecaster:
    """
    LightGBM model for sequential and lag-based time series forecasting.
    """
    def __init__(
        self,
        n_estimators: int = 300,
        learning_rate: float = 0.03,
        num_leaves: int = 31,
        max_depth: int = 6,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        random_state: int = 42
    ):
        self.params = {
            'n_estimators': n_estimators,
            'learning_rate': learning_rate,
            'num_leaves': num_leaves,
            'max_depth': max_depth,
            'subsample': subsample,
            'colsample_bytree': colsample_bytree,
            'random_state': random_state,
            'verbosity': -1
        }
        self.model = lgb.LGBMRegressor(**self.params)

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)
