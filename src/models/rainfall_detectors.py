"""
Implementation of the 8 Rainfall Anomaly Detection Models:
1. Isolation Forest
2. One-Class SVM
3. DBSCAN
4. Standard Autoencoder (MLP-AE)
5. LSTM-Autoencoder
6. GRU-Autoencoder
7. LightGBM
8. Proposed Model (GRU-AE + LightGBM)
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from typing import Optional
from src.models.gru_autoencoder import GRUAEDetector
from src.models.lightgbm_model import LightGBMAnomalyDetector
from src.models.proposed_hybrid import ProposedHybridDetector


# -------------------------------------------------------------
# PyTorch MLP Autoencoder and LSTM Autoencoder
# -------------------------------------------------------------

class MLPAutoencoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 32, latent: int = 8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, latent),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent, hidden),
            nn.ReLU(),
            nn.Linear(hidden, in_dim)
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


class LSTMAutoencoderNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 32, latent: int = 16):
        super().__init__()
        self.encoder = nn.LSTM(in_dim, hidden, batch_first=True)
        self.enc_to_lat = nn.Linear(hidden, latent)
        self.lat_to_dec = nn.Linear(latent, hidden)
        self.decoder = nn.LSTM(hidden, hidden, batch_first=True)
        self.fc_out = nn.Linear(hidden, in_dim)

    def forward(self, x):
        seq_len = x.size(1)
        _, (h, _) = self.encoder(x)
        lat = self.enc_to_lat(h.squeeze(0))
        dec_h = self.lat_to_dec(lat).unsqueeze(0)
        c0 = torch.zeros_like(dec_h)
        dec_in = dec_h.permute(1, 0, 2).repeat(1, seq_len, 1)
        dec_out, _ = self.decoder(dec_in, (dec_h, c0))
        return self.fc_out(dec_out)


# -------------------------------------------------------------
# Wrappers with unified fit / predict API
# -------------------------------------------------------------

class RainfallIsolationForest:
    def __init__(self, contamination: float = 0.05):
        self.scaler = StandardScaler()
        self.model = IsolationForest(contamination=contamination, random_state=42, n_estimators=150)

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        X_s = self.scaler.fit_transform(X)
        self.model.fit(X_s)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_s = self.scaler.transform(X)
        raw = self.model.predict(X_s)
        # sklearn outputs -1 for anomaly, 1 for inlier -> map to 1 (anomaly), 0 (normal)
        return (raw == -1).astype(int)


class RainfallOneClassSVM:
    def __init__(self, nu: float = 0.05):
        self.scaler = StandardScaler()
        self.model = OneClassSVM(nu=nu, kernel='rbf', gamma='scale')

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        X_s = self.scaler.fit_transform(X)
        self.model.fit(X_s)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_s = self.scaler.transform(X)
        raw = self.model.predict(X_s)
        return (raw == -1).astype(int)


class RainfallDBSCAN:
    def __init__(self, eps: float = 2.0, min_samples: int = 5):
        self.scaler = StandardScaler()
        self.eps = eps
        self.min_samples = min_samples

    def fit_predict(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray:
        X_s = self.scaler.fit_transform(X)
        model = DBSCAN(eps=self.eps, min_samples=self.min_samples)
        labels = model.fit_predict(X_s)
        # In DBSCAN, -1 is noise (anomaly)
        return (labels == -1).astype(int)


class RainfallStandardAutoencoder:
    def __init__(self, in_dim: int, epochs: int = 25, contamination: float = 0.05):
        self.in_dim = in_dim
        self.epochs = epochs
        self.contamination = contamination
        self.scaler = StandardScaler()
        self.model = MLPAutoencoder(in_dim=in_dim)
        self.threshold = None

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        X_s = self.scaler.fit_transform(X)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = self.model.to(device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.005)
        loss_fn = nn.MSELoss()

        X_t = torch.tensor(X_s, dtype=torch.float32).to(device)
        self.model.train()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            recon = self.model(X_t)
            loss = loss_fn(recon, X_t)
            loss.backward()
            optimizer.step()

        self.model.eval()
        with torch.no_grad():
            recon = self.model(X_t)
            err = torch.mean((recon - X_t) ** 2, dim=-1).cpu().numpy()
        self.threshold = np.quantile(err, 1.0 - self.contamination)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_s = self.scaler.transform(X)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.eval()
        X_t = torch.tensor(X_s, dtype=torch.float32).to(device)
        with torch.no_grad():
            recon = self.model(X_t)
            err = torch.mean((recon - X_t) ** 2, dim=-1).cpu().numpy()
        return (err >= self.threshold).astype(int)


class RainfallLSTMAutoencoder:
    def __init__(self, in_dim: int, seq_len: int = 12, epochs: int = 20, contamination: float = 0.05):
        self.in_dim = in_dim
        self.seq_len = seq_len
        self.epochs = epochs
        self.contamination = contamination
        self.scaler = StandardScaler()
        self.model = LSTMAutoencoderNet(in_dim=in_dim)
        self.threshold = None

    def _to_windows(self, X_s: np.ndarray) -> np.ndarray:
        windows = []
        for i in range(len(X_s) - self.seq_len + 1):
            windows.append(X_s[i: i + self.seq_len])
        return np.array(windows)

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        X_s = self.scaler.fit_transform(X)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = self.model.to(device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.005)
        loss_fn = nn.MSELoss()

        windows = self._to_windows(X_s)
        W_t = torch.tensor(windows, dtype=torch.float32).to(device)

        self.model.train()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            recon = self.model(W_t)
            loss = loss_fn(recon, W_t)
            loss.backward()
            optimizer.step()

        self.model.eval()
        with torch.no_grad():
            recon = self.model(W_t)
            err = torch.mean((recon - W_t) ** 2, dim=[1, 2]).cpu().numpy()
        self.threshold = np.quantile(err, 1.0 - self.contamination)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_s = self.scaler.transform(X)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        windows = self._to_windows(X_s)
        W_t = torch.tensor(windows, dtype=torch.float32).to(device)
        self.model.eval()
        with torch.no_grad():
            recon = self.model(W_t)
            err = torch.mean((recon - W_t) ** 2, dim=[1, 2]).cpu().numpy()
        
        preds = np.zeros(len(X), dtype=int)
        preds[self.seq_len - 1:] = (err >= self.threshold).astype(int)
        preds[:self.seq_len - 1] = preds[self.seq_len - 1]
        return preds
