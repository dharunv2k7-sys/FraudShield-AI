"""Graph ML: PyTorch GraphSAGE Neural Network for transaction network fraud detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from fraudshield.utils.math_utils import NumpyStandardScaler


class GraphSAGELayer(nn.Module):
    """Inductive GraphSAGE layer aggregating mean neighbor embeddings alongside self embeddings."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin_self = nn.Linear(in_dim, out_dim)
        self.lin_neigh = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        neigh_agg = torch.matmul(adj_norm, x)
        out = self.lin_self(x) + self.lin_neigh(neigh_agg)
        return self.norm(out)


class GraphSAGENet(nn.Module):
    """2-layer GraphSAGE network for account-level fraud ring risk classification."""

    def __init__(self, in_dim: int, hidden_dim: int = 32):
        super().__init__()
        self.sage1 = GraphSAGELayer(in_dim, hidden_dim)
        self.sage2 = GraphSAGELayer(hidden_dim, hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 16),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.sage1(x, adj_norm))
        h = F.dropout(h, p=0.15, training=self.training)
        h = F.silu(self.sage2(h, adj_norm))
        return self.classifier(h).squeeze(-1)


def _build_row_normalized_adj(num_nodes: int, edge_index: np.ndarray) -> torch.Tensor:
    """Construct row-normalized adjacency matrix [N, N] for mean neighbor aggregation."""
    if num_nodes == 0:
        return torch.zeros((0, 0), dtype=torch.float32)
    adj = torch.zeros((num_nodes, num_nodes), dtype=torch.float32)
    if edge_index.size > 0:
        src = torch.from_numpy(edge_index[0]).long()
        dst = torch.from_numpy(edge_index[1]).long()
        adj[dst, src] = 1.0
    row_sum = adj.sum(dim=1, keepdim=True).clamp(min=1.0)
    return adj / row_sum


@dataclass
class GraphMLFraudModel:
    """Trains a PyTorch GraphSAGE network on the account transaction/shared-entity graph
    and fuses node-level network risk with transaction-level shared-infrastructure signals.
    """

    hidden_dim: int = 32
    epochs: int = 45
    lr: float = 5e-3
    random_seed: int = 42
    scaler: NumpyStandardScaler = field(default_factory=NumpyStandardScaler)
    net: GraphSAGENet | None = None
    account_risk_map: Dict[str, float] = field(default_factory=dict)
    train_losses: List[float] = field(default_factory=list)

    def fit(
        self,
        node_ids: List[str],
        X_nodes: np.ndarray,
        edge_index: np.ndarray,
        node_labels: np.ndarray,
    ) -> "GraphMLFraudModel":
        """Train GraphSAGE on account node features, graph topology, and account fraud labels."""
        torch.manual_seed(self.random_seed)
        np.random.seed(self.random_seed)

        X_scaled = self.scaler.fit_transform(X_nodes).astype(np.float32)
        x_tensor = torch.from_numpy(X_scaled)
        adj_norm = _build_row_normalized_adj(len(node_ids), edge_index)
        y_tensor = torch.from_numpy(node_labels.astype(np.float32))

        n_pos = max(1.0, float(np.sum(node_labels == 1)))
        n_neg = max(1.0, float(np.sum(node_labels == 0)))
        pos_weight = torch.tensor([min(2.5, max(1.0, 0.5 * n_neg / n_pos))], dtype=torch.float32)

        self.net = GraphSAGENet(in_dim=X_scaled.shape[1], hidden_dim=self.hidden_dim)
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-3)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        self.train_losses = []
        self.net.train()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            logits = self.net(x_tensor, adj_norm)
            loss = criterion(logits, y_tensor)
            loss.backward()
            optimizer.step()
            self.train_losses.append(round(float(loss.item()), 5))

        self.net.eval()
        with torch.no_grad():
            probs = torch.sigmoid(self.net(x_tensor, adj_norm)).numpy()
        self.account_risk_map = {nid: float(p) for nid, p in zip(node_ids, probs)}
        return self

    def predict_graph_proba(
        self,
        df: pd.DataFrame,
        graph_features_df: pd.DataFrame,
        node_ids: List[str] | None = None,
        X_nodes: np.ndarray | None = None,
        edge_index: np.ndarray | None = None,
    ) -> np.ndarray:
        """Score transactions using inductive GraphSAGE account embeddings plus
        transaction-specific shared-device/shared-IP ring indicators.
        """
        if self.net is None:
            raise RuntimeError("GraphMLFraudModel must be fitted before prediction.")

        risk_lookup = dict(self.account_risk_map)
        if node_ids is not None and X_nodes is not None and edge_index is not None and len(node_ids) > 0:
            X_scaled = self.scaler.transform(X_nodes).astype(np.float32)
            x_tensor = torch.from_numpy(X_scaled)
            adj_norm = _build_row_normalized_adj(len(node_ids), edge_index)
            self.net.eval()
            with torch.no_grad():
                probs = torch.sigmoid(self.net(x_tensor, adj_norm)).numpy()
            for nid, p in zip(node_ids, probs):
                risk_lookup[nid] = float(p)

        accounts = df["account_id"].astype(str).tolist()
        recipients = df["recipient_account_id"].astype(str).tolist()
        shared_dev = graph_features_df["shared_device_accounts"].to_numpy(dtype=float)
        shared_ip = graph_features_df["shared_ip_accounts"].to_numpy(dtype=float)
        is_ring = graph_features_df["is_ring_member"].to_numpy(dtype=float)

        src_risk = np.array([risk_lookup.get(acc, 0.05) for acc in accounts], dtype=float)
        dst_risk = np.array([risk_lookup.get(rec, 0.0) if rec.startswith("ACC_") else 0.0 for rec in recipients], dtype=float)

        infra_ring_risk = 1.0 - np.exp(-0.55 * np.maximum(0.0, shared_dev - 1.0) - 0.45 * np.maximum(0.0, shared_ip - 1.0))
        node_risk = np.maximum(src_risk, 0.85 * dst_risk)
        # Attenuate pure account-prior risk when transaction shows no shared infra or ring signal
        base_graph = np.where(
            (shared_dev >= 2.0) | (shared_ip >= 2.0) | (is_ring > 0.5),
            0.40 * node_risk + 0.45 * infra_ring_risk + 0.15 * is_ring,
            0.35 * node_risk,
        )
        # Multi-account shared device+IP cluster is a strong direct ring signal even for dormant accounts
        multi_ring_boost = np.where((shared_dev >= 3.0) & (shared_ip >= 3.0), 0.88 * infra_ring_risk, 0.0)
        graph_prob = np.maximum(base_graph, multi_ring_boost)
        return np.clip(graph_prob, 0.0, 1.0)
