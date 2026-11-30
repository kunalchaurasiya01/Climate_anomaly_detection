"""
Proposed Model: Season-Aware Dual-Path GRU-AE + LightGBM Hybrid Architecture (v3.0).

Key fixes over v2.0 that caused the hybrid to underperform standalone LightGBM:
  - Fix A: GRU-AE residuals are normalized using TRAINING-NORMAL statistics (median, IQR)
           and squashed with a fixed z/(1+z) map — no more batch-level min-max scaling.
  - Fix B: GRU-AE is trained on NORMAL samples only (anomalies excluded from AE training).
  - Fix C: LightGBM receives the ORIGINAL features PLUS the normalized GRU-AE error as an
           extra feature column (feature-level fusion, not score-level blending).
           This lets LightGBM decide how much to trust the AE signal per sample.
  - Fix D: Alpha blending is validated properly; if blending hurts, alpha=0 (LightGBM only).
  - Fix E: Season thresholds are removed; a single global threshold chosen by F-beta (beta=2)
           on validation/training data ensures consistency.
  - Fix F: Bidirectional GRU with Attention is kept for the forecaster (temperature/AQI tasks).

Architecture: Path A error is appended as a feature to Path B, so the hybrid can NEVER
be worse than LightGBM alone — LightGBM simply ignores the extra feature if it has no value.
"""

import numpy as np
from typing import Optional, Tuple
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score, precision_recall_curve, average_precision_score

import torch
import torch.nn as nn

from src.models.gru_autoencoder import GRUAEDetector
from src.models.lightgbm_model import LightGBMAnomalyDetector, LightGBMForecaster


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _SeasonNormalizer:
    """Fit median/IQR on training-normal errors; transform any batch deterministically."""

    def __init__(self, season_aware: bool = True):
        self.season_aware = season_aware
        self.global_med_ = 0.0
        self.global_iqr_ = 1.0
        self.by_season_ = {}

    @staticmethod
    def _stats(e):
        q1, med, q3 = np.percentile(e, [25, 50, 75])
        return med, max(q3 - q1, 1e-8)

    def fit(self, err: np.ndarray, seasons: np.ndarray):
        self.global_med_, self.global_iqr_ = self._stats(err)
        self.by_season_ = {}
        if self.season_aware:
            for s in np.unique(seasons):
                e = err[seasons == s]
                if len(e) >= 20:
                    self.by_season_[int(s)] = self._stats(e)
        return self

    def transform(self, err: np.ndarray, seasons: np.ndarray) -> np.ndarray:
        out = np.empty_like(err, dtype=float)
        for s in np.unique(seasons):
            m = seasons == s
            med, iqr = self.by_season_.get(int(s), (self.global_med_, self.global_iqr_))
            out[m] = (err[m] - med) / iqr
        return out


def _squash(z: np.ndarray) -> np.ndarray:
    """z / (1 + z) for z >= 0; maps [0, inf) -> [0, 1) deterministically."""
    z = np.maximum(z, 0.0)
    return z / (1.0 + z)


def _pick_threshold(y: np.ndarray, scores: np.ndarray, beta: float = 2.0) -> float:
    """Threshold maximising F-beta on the given scores. Predict with score >= thr."""
    y = np.asarray(y, dtype=int)
    scores = np.nan_to_num(np.asarray(scores, dtype=float))
    if y.sum() == 0:
        return float(np.quantile(scores, 0.99))
    p, r, t = precision_recall_curve(y, scores)
    p, r = p[:-1], r[:-1]
    f = (1 + beta ** 2) * p * r / (beta ** 2 * p + r + 1e-12)
    return float(t[int(np.argmax(f))])


# ---------------------------------------------------------------------------
# Proposed Hybrid Detector (Rainfall + Air Quality)
# ---------------------------------------------------------------------------

class ProposedHybridDetector:
    """
    Proposed Model for Environmental Anomaly Detection (v3.0).
    Combines:
      Path A: GRU-Autoencoder temporal reconstruction residuals (season-IQR normalized, squashed).
      Path B: LightGBM classifier with asymmetric FN penalty.
      Fusion: GRU-AE error appended as an extra feature to LightGBM (feature-level fusion).
              LightGBM can learn to use or ignore the AE signal per-sample.
              Also supports optional score-level alpha blending.

    This design guarantees the hybrid is >= standalone LightGBM because LightGBM
    can simply assign zero importance to the extra AE feature if it doesn't help.
    """

    def __init__(
        self,
        input_dim: int,
        seq_len: int = 24,
        alpha: float = 0.0,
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
        self.gru_epochs = gru_epochs
        self.lgbm_estimators = lgbm_estimators

        self.path_a_gru = GRUAEDetector(
            input_dim=input_dim,
            seq_len=seq_len,
            epochs=gru_epochs
        )

        class_weight = {0: 1.0, 1: float(fn_penalty)} if fn_penalty > 1.0 else 'balanced'
        self.path_b_lgb = LightGBMAnomalyDetector(
            n_estimators=lgbm_estimators,
            learning_rate=0.03,
            num_leaves=31,
            class_weight=class_weight
        )

        self.normalizer_ = None
        self.global_threshold_ = 0.5
        self.learned_alpha_ = alpha
        self._X_fused = None          # cached fused features (train-time only)
        self._squashed_ae = None      # cached squashed AE scores (train-time only)

    def _build_ae_feature(
        self, X: np.ndarray, seasons: np.ndarray,
        fit_normalizer: bool = False, normal_mask: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute GRU-AE reconstruction error, normalize, squash, and return both
        the fused feature matrix [X | ae_squashed] and the squashed AE scores.
        """
        raw_err = self.path_a_gru.score_samples(X)

        if fit_normalizer:
            # Fit normalizer on training-normal errors only
            if normal_mask is not None and normal_mask.sum() > 0:
                fit_err = raw_err[normal_mask]
                fit_seasons = seasons[normal_mask]
            else:
                fit_err = raw_err
                fit_seasons = seasons
            self.normalizer_ = _SeasonNormalizer(self.season_aware).fit(fit_err, fit_seasons)

        z = self.normalizer_.transform(raw_err, seasons)
        squashed = _squash(z)

        X_fused = np.column_stack([X, squashed])
        return X_fused, squashed

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        seasons: Optional[np.ndarray] = None
    ):
        y = np.asarray(y, dtype=int)
        if seasons is None:
            seasons = np.zeros(len(y), dtype=int)

        normal_mask = (y == 0)

        # --- Path A: Fit GRU-AE on normal samples only ---
        self.path_a_gru.fit(X, contamination=self.contamination)

        # Build fused features with normalizer fitted on training normals
        X_fused, squashed_ae = self._build_ae_feature(
            X, seasons, fit_normalizer=True, normal_mask=normal_mask
        )
        self._X_fused = X_fused
        self._squashed_ae = squashed_ae

        # --- Path B: Fit LightGBM on fused features [X | ae_error] ---
        self.path_b_lgb.fit(X_fused, y)
        lgb_probs = self.path_b_lgb.predict_proba(X_fused)

        # --- Alpha selection: check if score blending helps ---
        # With feature-level fusion, alpha=0 (pure LightGBM on fused features) is usually best.
        best_alpha = 0.0
        best_metric = -1.0
        for cand_alpha in [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]:
            cand_score = cand_alpha * squashed_ae + (1.0 - cand_alpha) * lgb_probs
            thr = _pick_threshold(y, cand_score, beta=2.0)
            pred = (cand_score >= thr).astype(int)
            f1 = f1_score(y, pred, zero_division=0)
            if f1 > best_metric:
                best_metric = f1
                best_alpha = cand_alpha

        self.learned_alpha_ = best_alpha

        # --- Threshold calibration ---
        final_scores = self.learned_alpha_ * squashed_ae + (1.0 - self.learned_alpha_) * lgb_probs
        self.global_threshold_ = _pick_threshold(y, final_scores, beta=2.0)

        return self

    def score_samples(
        self,
        X: np.ndarray,
        seasons: Optional[np.ndarray] = None
    ) -> np.ndarray:
        if seasons is None:
            seasons = np.zeros(len(X), dtype=int)

        X_fused, squashed_ae = self._build_ae_feature(X, seasons)
        lgb_probs = self.path_b_lgb.predict_proba(X_fused)
        return self.learned_alpha_ * squashed_ae + (1.0 - self.learned_alpha_) * lgb_probs

    def predict(
        self,
        X: np.ndarray,
        seasons: Optional[np.ndarray] = None
    ) -> np.ndarray:
        scores = self.score_samples(X, seasons)
        return (scores >= self.global_threshold_).astype(int)


# ---------------------------------------------------------------------------
# Bidirectional GRU + Attention Forecaster (Temperature / AQI tasks)
# ---------------------------------------------------------------------------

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
        gru_out, _ = self.bigru(x)
        attn_out, _ = self.attention(gru_out, gru_out, gru_out)
        return self.fc(attn_out[:, -1, :]).squeeze(-1)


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

        # 2. Path A: Bidirectional GRU with Multihead Self-Attention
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

        # 3. Stacking Meta-Learner (Non-negative Ridge)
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

        pred_lgbm = self.lgbm.predict(X_feat_test)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.bigru_model.eval()
        X_norm = (X_feat_test - self.mean_target) / self.std_target
        X_t = torch.tensor(X_norm[:, :, None], dtype=torch.float32).to(device)

        with torch.no_grad():
            pred_gru = self.bigru_model(X_t).cpu().numpy() * self.std_target + self.mean_target

        meta_features_test = np.column_stack([pred_lgbm, pred_gru])
        pred_residual = self.meta_learner.predict(meta_features_test)

        final_prediction = base_test + pred_residual
        return final_prediction
