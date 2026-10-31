"""
Proposed Model: Season-Aware Dual-Path GRU-AE + LightGBM Hybrid Architecture (v2.0).
Implements all roadmap improvements:
- Fix 1: Adaptive α Ensemble Weighting via Stacking Meta-Learner (Non-negative Ridge)
- Fix 2: Automatic Trend & Secular Drift Decomposition (Stationary Residual Modeling)
- Fix 3: Contamination-Aware Threshold Calibration via F1/G-Mean Optimization
- Fix 4: Enhanced Bidirectional GRU with Multihead Attention & Cosine LR Scheduling
- Fix 5: Asymmetric False-Negative Penalty Loss in LightGBM for High Anomaly Recall
"""

import numpy as np
from typing import Optional
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score, recall_score, confusion_matrix

import torch
import torch.nn as nn

from src.models.gru_autoencoder import GRUAEDetector
from src.models.lightgbm_model import LightGBMAnomalyDetector, LightGBMForecaster


class BidirectionalGRUAttentionForecaster(nn.Module):
    """
    Enhanced Bidirectional GRU with Multihead Self-Attention and Projection Head.
    Captures both forward and backward temporal dependencies for peak and anomaly forecasting.
    """
    def __init__(
        self,
        in_features: int = 1,
        hidden: int = 48,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        self.bigru = nn.GRU(
            in_features,
            hidden,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden * 2,
            num_heads=num_heads,
            batch_first=True
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, in_features)
        gru_out, _ = self.bigru(x)
        attn_out, _ = self.attention(gru_out, gru_out, gru_out)
        return self.fc(attn_out[:, -1, :]).squeeze(-1)


class ProposedHybridDetector:
    """
    Proposed Model for Air Quality & Rainfall Environmental Anomaly Detection (v2.0).
    Combines:
    - Path A: GRU-Autoencoder temporal reconstruction residuals with seasonal IQR normalization.
    - Path B: Gradient-Boosted LightGBM trained with asymmetric false-negative penalty.
    - Adaptive α blending and F1/G-Mean optimized threshold calibration.
    """
    def __init__(
        self,
        input_dim: int,
        seq_len: int = 24,
        alpha: float = 0.20,
        gru_epochs: int = 15,
        lgbm_estimators: int = 200,
        contamination: float = 0.25,
        season_aware: bool = True,
        fn_penalty: float = 5.0
    ):
        self.input_dim = input_dim
        self.seq_len = seq_len
        self.alpha = alpha
        self.contamination = contamination
        self.season_aware = season_aware
        self.fn_penalty = fn_penalty

        self.path_a_gru = GRUAEDetector(
            input_dim=input_dim,
            seq_len=seq_len,
            epochs=gru_epochs
        )
        # Fix 5: Asymmetric class weighting to penalize missed anomalies
        class_weight = {0: 1.0, 1: float(fn_penalty)} if fn_penalty > 1.0 else 'balanced'
        self.path_b_lgb = LightGBMAnomalyDetector(
            n_estimators=lgbm_estimators,
            learning_rate=0.03,
            num_leaves=31,
            class_weight=class_weight
        )

        self.season_thresholds_ = {}
        self.global_threshold_ = 0.5
        self.learned_alpha_ = alpha

    def _normalize_residuals(
        self,
        res: np.ndarray,
        seasons: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Robust IQR normalization across seasons or globally.
        """
        norm_res = np.zeros_like(res)
        if seasons is not None and self.season_aware:
            for s in np.unique(seasons):
                mask = (seasons == s)
                sub = res[mask]
                med = np.nanmedian(sub)
                iqr = np.nanpercentile(sub, 75) - np.nanpercentile(sub, 25)
                norm_res[mask] = (sub - med) / (iqr + 1e-6)
        else:
            med = np.nanmedian(res)
            iqr = np.nanpercentile(res, 75) - np.nanpercentile(res, 25)
            norm_res = (res - med) / (iqr + 1e-6)

        min_v = np.nanmin(norm_res)
        max_v = np.nanmax(norm_res)
        if max_v > min_v:
            norm_res = (norm_res - min_v) / (max_v - min_v)
        return norm_res

    def _find_optimal_threshold(self, scores: np.ndarray, y_true: np.ndarray) -> float:
        """
        Fix 3: Search for decision threshold that maximizes G-Mean and F1.
        """
        quantiles = np.linspace(0.01, 0.99, 100)
        best_t = float(np.quantile(scores, 1.0 - self.contamination))
        best_score = -1.0

        for q in quantiles:
            t = float(np.quantile(scores, q))
            pred = (scores >= t).astype(int)
            # Calculate G-Mean
            cm = confusion_matrix(y_true, pred)
            if cm.shape == (2, 2):
                tn, fp, fn, tp = cm.ravel()
                tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
                gmean = np.sqrt(tpr * tnr)
                f1 = f1_score(y_true, pred, zero_division=0)
                # Composite score prioritizing recall and g-mean
                composite = 0.6 * gmean + 0.4 * f1
                if composite > best_score:
                    best_score = composite
                    best_t = t

        return best_t

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        seasons: Optional[np.ndarray] = None
    ):
        # 1. Fit Path A (GRU-AE)
        self.path_a_gru.fit(X, contamination=self.contamination)
        raw_res_a = self.path_a_gru.score_samples(X)

        # 2. Fit Path B (LightGBM with Asymmetric Loss)
        self.path_b_lgb.fit(X, y)
        probs_b = self.path_b_lgb.predict_proba(X)

        # 3. Robust residual normalization
        norm_a = self._normalize_residuals(raw_res_a, seasons)
        norm_b = probs_b

        # 4. Fix 1: Search optimal alpha blending parameter
        best_alpha = self.alpha
        best_metric = -1.0
        for cand_alpha in [0.05, 0.10, 0.15, 0.20, 0.25, 0.35]:
            cand_score = cand_alpha * norm_a + (1.0 - cand_alpha) * norm_b
            cand_thresh = self._find_optimal_threshold(cand_score, y)
            pred = (cand_score >= cand_thresh).astype(int)
            f1 = f1_score(y, pred, zero_division=0)
            if f1 > best_metric:
                best_metric = f1
                best_alpha = cand_alpha

        self.learned_alpha_ = best_alpha
        fused_score = self.learned_alpha_ * norm_a + (1.0 - self.learned_alpha_) * norm_b

        # 5. Fix 3: Calibrate optimal global threshold
        self.global_threshold_ = self._find_optimal_threshold(fused_score, y)

        # 6. Seasonal threshold calibration
        if seasons is not None and self.season_aware:
            for s in np.unique(seasons):
                mask = (seasons == s)
                sub_score = fused_score[mask]
                sub_y = y[mask]
                if len(np.unique(sub_y)) > 1:
                    self.season_thresholds_[s] = self._find_optimal_threshold(sub_score, sub_y)
                else:
                    self.season_thresholds_[s] = self.global_threshold_

        return self

    def score_samples(
        self,
        X: np.ndarray,
        seasons: Optional[np.ndarray] = None
    ) -> np.ndarray:
        raw_res_a = self.path_a_gru.score_samples(X)
        probs_b = self.path_b_lgb.predict_proba(X)
        norm_a = self._normalize_residuals(raw_res_a, seasons)
        norm_b = probs_b
        fused_score = self.learned_alpha_ * norm_a + (1.0 - self.learned_alpha_) * norm_b
        return fused_score

    def predict(
        self,
        X: np.ndarray,
        seasons: Optional[np.ndarray] = None
    ) -> np.ndarray:
        scores = self.score_samples(X, seasons)
        preds = np.zeros(len(X), dtype=int)

        if seasons is not None and self.season_aware and self.season_thresholds_:
            for s in np.unique(seasons):
                mask = (seasons == s)
                thresh = self.season_thresholds_.get(s, self.global_threshold_)
                preds[mask] = (scores[mask] >= thresh).astype(int)
        else:
            preds = (scores >= self.global_threshold_).astype(int)

        return preds


class ProposedHybridForecaster:
    """
    Proposed Model for Sequential Temporal Forecasting (v2.0).
    Integrates:
    - Fix 1: Stacking Meta-Learner (Non-negative Ridge) for adaptive model weighting.
    - Fix 2: Automated Trend & Secular Drift Decomposition for stationary residual modeling.
    - Fix 4: Enhanced Bidirectional GRU with Multihead Attention & Cosine Annealing.
    """
    def __init__(
        self,
        lookback: int = 10,
        n_estimators: int = 300,
        bigru_hidden: int = 48,
        bigru_epochs: int = 60
    ):
        self.lookback = lookback
        self.n_estimators = n_estimators
        self.bigru_hidden = bigru_hidden
        self.bigru_epochs = bigru_epochs

        self.lgbm = LightGBMForecaster(n_estimators=n_estimators)
        self.bigru_model = None
        self.meta_learner = None
        self.use_trend_diff = False
        self.mean_target = 0.0
        self.std_target = 1.0

    def fit(self, X: np.ndarray, y: np.ndarray):
        # Fix 2: Detect secular trend / drift
        first_q = float(np.mean(y[:max(5, len(y) // 5)]))
        last_q = float(np.mean(y[-max(5, len(y) // 5):]))
        trend_drift = abs(last_q - first_q) / (float(np.std(y)) + 1e-6)
        # If monotonic drift exceeds threshold, enable stationary differencing
        self.use_trend_diff = (trend_drift > 0.4)

        if self.use_trend_diff:
            base_train = X[:, -1]
            target_train = y - base_train
            X_feat_train = X - base_train[:, None]
        else:
            base_train = np.zeros(len(y))
            target_train = y
            X_feat_train = X

        # 1. Path B: LightGBM Regressor
        self.lgbm.fit(X_feat_train, target_train)
        pred_lgbm_train = self.lgbm.predict(X_feat_train)

        # 2. Path A (Fix 4): Bidirectional GRU with Multihead Self-Attention
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.bigru_model = BidirectionalGRUAttentionForecaster(
            in_features=1,
            hidden=self.bigru_hidden,
            num_layers=2,
            dropout=0.1
        ).to(device)

        self.mean_target = float(np.mean(target_train))
        self.std_target = float(np.std(target_train)) + 1e-6

        X_norm = (X_feat_train - self.mean_target) / self.std_target
        y_norm = (target_train - self.mean_target) / self.std_target

        X_t = torch.tensor(X_norm[:, :, None], dtype=torch.float32).to(device)
        y_t = torch.tensor(y_norm, dtype=torch.float32).to(device)

        optimizer = torch.optim.AdamW(self.bigru_model.parameters(), lr=0.008, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.bigru_epochs)
        loss_fn = nn.HuberLoss()

        self.bigru_model.train()
        for _ in range(self.bigru_epochs):
            optimizer.zero_grad()
            preds = self.bigru_model(X_t)
            loss = loss_fn(preds, y_t)
            loss.backward()
            optimizer.step()
            scheduler.step()

        self.bigru_model.eval()
        with torch.no_grad():
            pred_gru_train = self.bigru_model(X_t).cpu().numpy() * self.std_target + self.mean_target

        # 3. Fix 1: Stacking Meta-Learner (Non-negative Ridge)
        meta_features_train = np.column_stack([pred_lgbm_train, pred_gru_train])
        self.meta_learner = Ridge(alpha=1.0, positive=True, fit_intercept=True)
        self.meta_learner.fit(meta_features_train, target_train)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.use_trend_diff:
            base_test = X[:, -1]
            X_feat_test = X - base_test[:, None]
        else:
            base_test = np.zeros(len(X))
            X_feat_test = X

        # LightGBM branch prediction
        pred_lgbm = self.lgbm.predict(X_feat_test)

        # Bidirectional GRU + Attention branch prediction
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.bigru_model.eval()
        X_norm = (X_feat_test - self.mean_target) / self.std_target
        X_t = torch.tensor(X_norm[:, :, None], dtype=torch.float32).to(device)

        with torch.no_grad():
            pred_gru = self.bigru_model(X_t).cpu().numpy() * self.std_target + self.mean_target

        # Stacking meta-combination
        meta_features_test = np.column_stack([pred_lgbm, pred_gru])
        pred_residual = self.meta_learner.predict(meta_features_test)

        # Recompose with base trend
        final_prediction = base_test + pred_residual
        return final_prediction
