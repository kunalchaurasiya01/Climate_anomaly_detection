"""
PyTorch Implementation of GRU-Autoencoder (GRU-AE).
Supports:
1. Reconstruction-based Anomaly Detection (Residual Error R(t) = ||X(t) - X̂(t)||)
2. Temporal Forecasting (predicting next step or horizon from sequence)
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional


class GRUAutoencoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim1: int = 64,
        latent_dim: int = 32,
        num_layers: int = 1,
        dropout: float = 0.1
    ):
        super(GRUAutoencoder, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim1 = hidden_dim1
        self.latent_dim = latent_dim

        # Encoder
        self.encoder_gru1 = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim1,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.encoder_gru2 = nn.GRU(
            input_size=hidden_dim1,
            hidden_size=latent_dim,
            num_layers=1,
            batch_first=True
        )

        # Decoder
        self.decoder_gru1 = nn.GRU(
            input_size=latent_dim,
            hidden_size=hidden_dim1,
            num_layers=1,
            batch_first=True
        )
        self.decoder_gru2 = nn.GRU(
            input_size=hidden_dim1,
            hidden_size=hidden_dim1,
            num_layers=1,
            batch_first=True
        )
        self.fc_out = nn.Linear(hidden_dim1, input_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch_size, seq_len, input_dim)
        out1, _ = self.encoder_gru1(x)
        _, h2 = self.encoder_gru2(out1)
        # h2: (1, batch_size, latent_dim) -> (batch_size, latent_dim)
        return h2.squeeze(0)

    def decode(self, latent: torch.Tensor, seq_len: int) -> torch.Tensor:
        # latent: (batch_size, latent_dim)
        # Repeat across seq_len
        repeated = latent.unsqueeze(1).repeat(1, seq_len, 1)
        out1, _ = self.decoder_gru1(repeated)
        out2, _ = self.decoder_gru2(out1)
        recon = self.fc_out(out2)
        return recon

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        latent = self.encode(x)
        recon = self.decode(latent, seq_len)
        return recon


class GRUAEDetector:
    """
    Wrapper for training, scoring, and thresholding GRU-Autoencoder on multivariate time series.
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dim1: int = 64,
        latent_dim: int = 32,
        seq_len: int = 24,
        learning_rate: float = 1e-3,
        epochs: int = 10,
        batch_size: int = 128,
        device: Optional[str] = None
    ):
        self.input_dim = input_dim
        self.seq_len = seq_len
        self.epochs = epochs
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.model = GRUAutoencoder(
            input_dim=input_dim,
            hidden_dim1=hidden_dim1,
            latent_dim=latent_dim
        ).to(self.device)

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.criterion = nn.MSELoss(reduction='none')
        self.mean_ = None
        self.std_ = None
        self.threshold_ = None

    def _prepare_windows(self, X: np.ndarray) -> np.ndarray:
        windows = []
        for i in range(len(X) - self.seq_len + 1):
            windows.append(X[i: i + self.seq_len])
        return np.array(windows)

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None, contamination: float = 0.25):
        # Normalize
        self.mean_ = np.nanmean(X, axis=0, keepdims=True)
        self.std_ = np.nanstd(X, axis=0, keepdims=True) + 1e-6
        X_norm = (X - self.mean_) / self.std_
        X_norm = np.nan_to_num(X_norm, nan=0.0)

        # Train on sequences
        if len(X) > self.seq_len:
            windows = self._prepare_windows(X_norm)
        else:
            windows = X_norm.reshape(1, len(X), -1)

        dataset = torch.utils.data.TensorDataset(torch.tensor(windows, dtype=torch.float32))
        loader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self.model.train()
        for epoch in range(self.epochs):
            for (batch_x,) in loader:
                batch_x = batch_x.to(self.device)
                self.optimizer.zero_grad()
                recon = self.model(batch_x)
                loss = torch.mean((batch_x - recon) ** 2)
                loss.backward()
                self.optimizer.step()

        # Compute threshold based on training reconstruction errors
        scores = self.score_samples(X)
        self.threshold_ = np.quantile(scores, 1.0 - contamination)
        return self

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """
        Computes pointwise reconstruction residual score for each row in X.
        """
        self.model.eval()
        X_norm = (X - self.mean_) / self.std_
        X_norm = np.nan_to_num(X_norm, nan=0.0)

        scores = np.zeros(len(X))

        if len(X) < self.seq_len:
            pad_len = self.seq_len - len(X)
            padded = np.pad(X_norm, ((pad_len, 0), (0, 0)), mode='edge')
            windows = padded.reshape(1, self.seq_len, -1)
            t_win = torch.tensor(windows, dtype=torch.float32).to(self.device)
            with torch.no_grad():
                recon = self.model(t_win).cpu().numpy()[0]
            err = np.mean((padded - recon) ** 2, axis=-1)[pad_len:]
            return err

        windows = self._prepare_windows(X_norm)
        t_win = torch.tensor(windows, dtype=torch.float32)
        loader = torch.utils.data.DataLoader(t_win, batch_size=self.batch_size, shuffle=False)

        all_recon = []
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(self.device)
                recon = self.model(batch)
                all_recon.append(recon.cpu().numpy())
        all_recon = np.concatenate(all_recon, axis=0)

        # Vectorized squared error at the last step of each window
        err_last = np.mean((windows[:, -1, :] - all_recon[:, -1, :]) ** 2, axis=-1)
        scores[self.seq_len - 1:] = err_last
        # Fill prefix with first computed score
        scores[:self.seq_len - 1] = scores[self.seq_len - 1]
        return scores

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.score_samples(X)
        return (scores > self.threshold_).astype(int)
