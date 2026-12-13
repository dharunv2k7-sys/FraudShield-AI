"""Deep Learning Autoencoder + Pure-NumPy Isolation Forest for unseen-fraud anomaly detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from fraudshield.utils.math_utils import NumpyRobustScaler, PureIsolationForest


class FraudAutoencoderNet(nn.Module):
    """Symmetric Deep Autoencoder trained strictly on legitimate transactions
    so previously unseen fraud patterns exhibit high reconstruction error.
    """

    def __init__(self, input_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 24),
            nn.LayerNorm(24),
            nn.SiLU(),
            nn.Linear(24, 8),
        )
        self.decoder = nn.Sequential(
            nn.Linear(8, 24),
            nn.LayerNorm(24),
            nn.SiLU(),
            nn.Linear(24, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.decoder(z)


@dataclass
class UnseenFraudAnomalyDetector:
    """Unsupervised anomaly detection combining a PyTorch Deep Autoencoder
    and Isolation Forest trained exclusively on legitimate transactions.
    """

    random_seed: int = 42
    epochs: int = 25
    batch_size: int = 256
    lr: float = 1e-3
    scaler: NumpyRobustScaler = field(default_factory=NumpyRobustScaler)
    net: FraudAutoencoderNet | None = None
    iso_forest: PureIsolationForest | None = None
    ae_p90: float = 0.5
    ae_p99: float = 2.0
    iso_p90: float = 0.5
    iso_p99: float = 0.65
    train_losses: List[float] = field(default_factory=list)

    def fit(self, X_normal: np.ndarray) -> "UnseenFraudAnomalyDetector":
        """Fit strictly on normal (non-fraudulent) transactions."""
        torch.manual_seed(self.random_seed)
        np.random.seed(self.random_seed)

        X_scaled = np.clip(self.scaler.fit_transform(X_normal), -8.0, 8.0).astype(np.float32)
        input_dim = X_scaled.shape[1]

        self.net = FraudAutoencoderNet(input_dim)
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        criterion = nn.SmoothL1Loss(beta=1.0)

        dataset = TensorDataset(torch.from_numpy(X_scaled))
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self.train_losses = []
        self.net.train()
        for _ in range(self.epochs):
            epoch_loss = 0.0
            n_batches = 0
            for (batch_x,) in loader:
                optimizer.zero_grad()
                recon = self.net(batch_x)
                loss = criterion(recon, batch_x)
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item())
                n_batches += 1
            self.train_losses.append(round(epoch_loss / max(1, n_batches), 5))

        # Calibrate reconstruction error quantiles on normal baseline
        ae_errors = self._raw_ae_error(X_scaled)
        self.ae_p90 = float(np.percentile(ae_errors, 90))
        self.ae_p99 = float(max(self.ae_p90 + 1e-3, np.percentile(ae_errors, 99.2)))

        # Fit Pure-NumPy Isolation Forest on normal baseline
        self.iso_forest = PureIsolationForest(
            n_estimators=120,
            max_samples=256,
            random_seed=self.random_seed,
        ).fit(X_scaled)
        iso_raw = self.iso_forest.anomaly_score(X_scaled)
        self.iso_p90 = float(np.percentile(iso_raw, 90))
        self.iso_p99 = float(max(self.iso_p90 + 1e-3, np.percentile(iso_raw, 99.2)))
        return self

    def _raw_ae_error(self, X_scaled: np.ndarray) -> np.ndarray:
        if self.net is None:
            raise RuntimeError("Autoencoder not fitted.")
        self.net.eval()
        with torch.no_grad():
            tensor_x = torch.from_numpy(X_scaled.astype(np.float32))
            recon = self.net(tensor_x)
            mse = torch.mean((recon - tensor_x) ** 2, dim=1).numpy()
        return mse

    def predict_anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        """Return calibrated anomaly probabilities in [0, 1] highlighting unusual
        or previously unseen transaction behaviors.
        """
        if self.net is None or self.iso_forest is None:
            raise RuntimeError("UnseenFraudAnomalyDetector must be fitted first.")
        X_scaled = np.clip(self.scaler.transform(X), -10.0, 10.0).astype(np.float32)

        ae_err = self._raw_ae_error(X_scaled)
        ae_norm = (ae_err - self.ae_p90) / max(1e-4, self.ae_p99 - self.ae_p90)
        ae_prob = 1.0 / (1.0 + np.exp(-2.2 * (ae_norm - 0.55)))

        iso_raw = self.iso_forest.anomaly_score(X_scaled)
        iso_norm = (iso_raw - self.iso_p90) / max(1e-4, self.iso_p99 - self.iso_p90)
        iso_prob = 1.0 / (1.0 + np.exp(-2.4 * (iso_norm - 0.50)))

        combined = 0.65 * ae_prob + 0.35 * iso_prob
        return np.clip(combined, 0.0, 1.0)
