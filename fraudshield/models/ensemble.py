"""Unified Hybrid FraudShield Ensemble combining ML + Deep Learning Anomaly + Graph ML."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from fraudshield.config import PipelineConfig
from fraudshield.features.behavioral import detect_suspicious_patterns
from fraudshield.models.anomaly_detector import UnseenFraudAnomalyDetector
from fraudshield.models.graph_ml import GraphMLFraudModel
from fraudshield.models.ml_classifier import TabularFraudClassifier


def classify_risk_tier(prob: float, cfg: PipelineConfig | None = None) -> str:
    c = cfg or PipelineConfig()
    if prob >= c.threshold_critical:
        return "CRITICAL"
    if prob >= c.threshold_high:
        return "HIGH"
    if prob >= c.threshold_medium:
        return "MEDIUM"
    return "LOW"


@dataclass
class FraudShieldEnsemble:
    """Combines supervised Tabular ML, unsupervised Deep Autoencoder + Isolation Forest,
    and GraphSAGE Graph ML into calibrated fraud probability scores and explanations.
    """

    config: PipelineConfig
    ml_model: TabularFraudClassifier
    anomaly_model: UnseenFraudAnomalyDetector
    graph_model: GraphMLFraudModel

    def score_transactions(
        self,
        df: pd.DataFrame,
        X_all: np.ndarray,
        X_behavioral: np.ndarray,
        features_df: pd.DataFrame,
        graph_features_df: pd.DataFrame,
        node_ids: List[str] | None = None,
        X_nodes: np.ndarray | None = None,
        edge_index: np.ndarray | None = None,
    ) -> pd.DataFrame:
        """Compute individual model probabilities, fused FraudShield probability,
        risk tier, suspicious patterns, and top explanation drivers.
        """
        p_ml = self.ml_model.predict_proba(X_all)
        p_anom = self.anomaly_model.predict_anomaly_scores(X_behavioral)
        p_graph = self.graph_model.predict_graph_proba(
            df=df,
            graph_features_df=graph_features_df,
            node_ids=node_ids,
            X_nodes=X_nodes,
            edge_index=edge_index,
        )

        # Weighted fusion + zero-day anomaly / graph-ring safeguard
        w_ml = self.config.weight_ml
        w_anom = self.config.weight_anomaly
        w_graph = self.config.weight_graph

        weighted = w_ml * p_ml + w_anom * p_anom + w_graph * p_graph
        # Zero-day safeguard: strong unsupervised anomaly or strong graph ring elevates risk
        zero_day_guard = np.where(p_anom >= 0.80, 0.78 * p_anom + 0.22 * p_graph, 0.0)
        ring_guard = np.where(p_graph >= 0.72, 0.72 * p_graph + 0.28 * np.maximum(p_ml, p_anom), 0.0)
        p_fused = np.clip(np.maximum.reduce([weighted, zero_day_guard, ring_guard]), 0.0, 1.0)

        merged_feat = pd.concat([features_df.reset_index(drop=True), graph_features_df.reset_index(drop=True)], axis=1)
        patterns = detect_suspicious_patterns(df.reset_index(drop=True), merged_feat)

        risk_tiers = [classify_risk_tier(float(p), self.config) for p in p_fused]
        top_reasons: List[str] = []
        for i in range(len(df)):
            if patterns[i]:
                top_reasons.append(", ".join(patterns[i][:3]))
            else:
                drivers = self.ml_model.explain_row(X_all[i], top_k=2)
                top_reasons.append(", ".join(f"{name}" for name, _ in drivers))

        out = df.reset_index(drop=True).copy()
        out["ml_probability"] = np.round(p_ml, 4)
        out["anomaly_probability"] = np.round(p_anom, 4)
        out["graph_probability"] = np.round(p_graph, 4)
        out["fraud_probability"] = np.round(p_fused, 4)
        out["risk_tier"] = risk_tiers
        out["suspicious_patterns"] = ["; ".join(p) if p else "NONE" for p in patterns]
        out["risk_drivers"] = top_reasons
        out["is_flagged"] = (p_fused >= self.config.threshold_high).astype(int)
        return out
