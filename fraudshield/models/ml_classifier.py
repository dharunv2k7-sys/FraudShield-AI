"""Supervised Tabular Machine Learning + Deep Neural Classifier (LightGBM + PyTorch MLP)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from fraudshield.utils.math_utils import NumpyStandardScaler


class TabularMLPNet(nn.Module):
    """Deep tabular neural network complementing LightGBM GBDT."""

    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


@dataclass
class TabularFraudClassifier:
    """Calibrated supervised ensemble combining LightGBM GBDT (native Booster API)
    and a PyTorch Tabular Deep Neural Network for tabular behavioral & graph-augmented fraud scoring.
    """

    feature_names: List[str] = field(default_factory=list)
    random_seed: int = 42
    lgbm_booster: lgb.Booster | None = None
    mlp_net: TabularMLPNet | None = None
    scaler: NumpyStandardScaler = field(default_factory=NumpyStandardScaler)
    feature_importances_: Dict[str, float] = field(default_factory=dict)

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: List[str]) -> "TabularFraudClassifier":
        """Fit LightGBM Booster and PyTorch TabularMLP with class-imbalance weighting."""
        self.feature_names = list(feature_names)
        X_scaled = self.scaler.fit_transform(X).astype(np.float32)

        n_pos = max(1, int(np.sum(y == 1)))
        n_neg = max(1, int(np.sum(y == 0)))
        scale_pos = min(20.0, float(n_neg / n_pos))

        # 1. Native LightGBM Booster (zero sklearn dependency)
        train_data = lgb.Dataset(X_scaled, label=y.astype(np.float32), feature_name=self.feature_names)
        params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "learning_rate": 0.05,
            "num_leaves": 31,
            "feature_fraction": 0.85,
            "bagging_fraction": 0.85,
            "bagging_freq": 1,
            "scale_pos_weight": scale_pos,
            "seed": self.random_seed,
            "verbose": -1,
        }
        self.lgbm_booster = lgb.train(params, train_data, num_boost_round=220)

        # 2. PyTorch Tabular MLP
        torch.manual_seed(self.random_seed)
        self.mlp_net = TabularMLPNet(X_scaled.shape[1])
        pos_w = torch.tensor([min(10.0, scale_pos)], dtype=torch.float32)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        optimizer = torch.optim.AdamW(self.mlp_net.parameters(), lr=2e-3, weight_decay=1e-4)

        ds = TensorDataset(torch.from_numpy(X_scaled), torch.from_numpy(y.astype(np.float32)))
        loader = DataLoader(ds, batch_size=256, shuffle=True)

        self.mlp_net.train()
        for _ in range(18):
            for bx, by in loader:
                optimizer.zero_grad()
                logits = self.mlp_net(bx)
                loss = criterion(logits, by)
                loss.backward()
                optimizer.step()

        raw_imp = self.lgbm_booster.feature_importance(importance_type="gain").astype(float)
        total_imp = max(1.0, float(np.sum(raw_imp)))
        self.feature_importances_ = {
            name: round(float(val / total_imp), 4)
            for name, val in sorted(zip(self.feature_names, raw_imp), key=lambda kv: kv[1], reverse=True)
        }
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return calibrated fraud probabilities in [0, 1]."""
        if self.lgbm_booster is None or self.mlp_net is None:
            raise RuntimeError("TabularFraudClassifier must be fitted before calling predict_proba.")
        X_scaled = self.scaler.transform(X).astype(np.float32)
        p_lgbm = np.asarray(self.lgbm_booster.predict(X_scaled), dtype=np.float64)

        self.mlp_net.eval()
        with torch.no_grad():
            p_mlp = torch.sigmoid(self.mlp_net(torch.from_numpy(X_scaled))).numpy().astype(np.float64)

        probs = 0.72 * p_lgbm + 0.28 * p_mlp
        return np.clip(probs, 0.0, 1.0)

    def explain_row(self, x_row: np.ndarray, top_k: int = 4) -> List[Tuple[str, float]]:
        """Return top contributing features for a single transaction based on
        normalized feature deviation multiplied by learned model importance.
        """
        x_scaled = np.abs(self.scaler.transform(x_row.reshape(1, -1))[0])
        contributions = []
        for idx, name in enumerate(self.feature_names):
            imp = self.feature_importances_.get(name, 0.01)
            contributions.append((name, round(float(x_scaled[idx] * imp), 4)))
        contributions.sort(key=lambda kv: kv[1], reverse=True)
        return contributions[:top_k]
