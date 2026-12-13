"""End-to-end FraudShield AI training, evaluation, persistence, and inference pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

from fraudshield.config import ARTIFACTS_DIR, DATA_DIR, PipelineConfig
from fraudshield.data.generator import generate_transaction_dataset
from fraudshield.data.loader import summarize_dataset
from fraudshield.features.behavioral import BEHAVIORAL_NUMERIC_FEATURES, BehavioralProfiler
from fraudshield.features.graph_features import (
    GRAPH_NUMERIC_FEATURES,
    TransactionGraphBuilder,
    extract_suspicious_network,
)
from fraudshield.models.anomaly_detector import UnseenFraudAnomalyDetector
from fraudshield.models.ensemble import FraudShieldEnsemble
from fraudshield.models.graph_ml import GraphMLFraudModel
from fraudshield.models.ml_classifier import TabularFraudClassifier
from fraudshield.utils.math_utils import binary_classification_metrics


ALL_FEATURE_NAMES = BEHAVIORAL_NUMERIC_FEATURES + GRAPH_NUMERIC_FEATURES


def _compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.50) -> Dict[str, Any]:
    return binary_classification_metrics(y_true, y_prob, threshold=threshold)


@dataclass
class FraudShieldPipeline:
    """Full FraudShield AI system managing feature engineering, ML + DL + Graph ML models,
    training, evaluation, persistence, and real-time / batch scoring.
    """

    config: PipelineConfig
    profiler: BehavioralProfiler
    graph_builder: TransactionGraphBuilder
    ensemble: FraudShieldEnsemble
    metrics_report: Dict[str, Any]

    @classmethod
    def train_and_evaluate(
        cls,
        df: pd.DataFrame | None = None,
        config: PipelineConfig | None = None,
        save_artifacts: bool = True,
    ) -> "FraudShieldPipeline":
        """Train all models (Tabular ML, Deep Autoencoder + IsoForest, GraphSAGE)
        with strict chronological + zero-day unseen-fraud separation.
        """
        cfg = config or PipelineConfig()
        raw_df = df.copy() if df is not None else generate_transaction_dataset(cfg)
        raw_df = raw_df.sort_values("timestamp").reset_index(drop=True)

        # Chronological split; also ensure unseen fraud types stay strictly in test set
        unseen_set = set(cfg.unseen_fraud_types)
        if "fraud_type" in raw_df.columns:
            is_unseen_row = raw_df["fraud_type"].astype(str).isin(unseen_set)
        else:
            is_unseen_row = pd.Series(False, index=raw_df.index)

        split_idx = int(len(raw_df) * (1.0 - cfg.test_size))
        train_mask = (raw_df.index < split_idx) & (~is_unseen_row)
        test_mask = ~train_mask

        train_df = raw_df[train_mask].reset_index(drop=True)
        test_df = raw_df[test_mask].reset_index(drop=True)

        # 1. Behavioral features (fit on train only)
        profiler = BehavioralProfiler().fit(train_df)
        train_beh_df = profiler.transform(train_df)
        test_beh_df = profiler.transform(test_df)

        # 2. Graph construction & structural features
        # Fit training graph on train_df, then inductive full graph on train+test for test scoring
        train_graph = TransactionGraphBuilder().fit(train_df)
        train_graph_df = train_graph.transform(train_df)

        full_graph = TransactionGraphBuilder().fit(raw_df)
        test_graph_df = full_graph.transform(test_df)

        X_train_beh = train_beh_df[BEHAVIORAL_NUMERIC_FEATURES].to_numpy(dtype=np.float32)
        X_test_beh = test_beh_df[BEHAVIORAL_NUMERIC_FEATURES].to_numpy(dtype=np.float32)

        X_train_all = np.hstack([X_train_beh, train_graph_df[GRAPH_NUMERIC_FEATURES].to_numpy(dtype=np.float32)])
        X_test_all = np.hstack([X_test_beh, test_graph_df[GRAPH_NUMERIC_FEATURES].to_numpy(dtype=np.float32)])

        y_train = train_df["is_fraud"].to_numpy(dtype=int)
        y_test = test_df["is_fraud"].to_numpy(dtype=int)

        # 3. Train Supervised Tabular ML (LightGBM + HistGradientBoosting)
        ml_model = TabularFraudClassifier(random_seed=cfg.random_seed)
        ml_model.fit(X_train_all, y_train, ALL_FEATURE_NAMES)

        # 4. Train Unsupervised Deep Autoencoder + Isolation Forest STRICTLY on legitimate transactions
        normal_mask = y_train == 0
        anomaly_model = UnseenFraudAnomalyDetector(
            random_seed=cfg.random_seed,
            epochs=cfg.ae_epochs,
            batch_size=cfg.ae_batch_size,
            lr=cfg.ae_lr,
        )
        anomaly_model.fit(X_train_beh[normal_mask])

        # 5. Train GraphSAGE Graph Neural Network on training account graph
        node_ids_tr, X_nodes_tr, edge_index_tr = train_graph.build_account_node_table(train_df)
        acc_stats_grp = train_df.groupby("account_id")["is_fraud"]
        acc_fraud_rate = acc_stats_grp.mean().to_dict()
        acc_fraud_cnt = acc_stats_grp.sum().to_dict()
        node_labels_tr = np.array(
            [1.0 if (acc_fraud_rate.get(nid, 0.0) >= 0.12 or acc_fraud_cnt.get(nid, 0) >= 2) else 0.0 for nid in node_ids_tr],
            dtype=np.float32,
        )

        graph_model = GraphMLFraudModel(
            hidden_dim=cfg.gnn_hidden_dim,
            epochs=cfg.gnn_epochs,
            lr=cfg.gnn_lr,
            random_seed=cfg.random_seed,
        )
        graph_model.fit(node_ids_tr, X_nodes_tr, edge_index_tr, node_labels_tr)

        ensemble = FraudShieldEnsemble(
            config=cfg,
            ml_model=ml_model,
            anomaly_model=anomaly_model,
            graph_model=graph_model,
        )

        # Evaluate on test split (including inductive graph snapshot)
        node_ids_full, X_nodes_full, edge_index_full = full_graph.build_account_node_table(raw_df)
        scored_test = ensemble.score_transactions(
            df=test_df,
            X_all=X_test_all,
            X_behavioral=X_test_beh,
            features_df=test_beh_df,
            graph_features_df=test_graph_df,
            node_ids=node_ids_full,
            X_nodes=X_nodes_full,
            edge_index=edge_index_full,
        )

        # Compute comprehensive metrics
        metrics_ml = _compute_metrics(y_test, scored_test["ml_probability"].to_numpy(), threshold=0.50)
        metrics_anom = _compute_metrics(y_test, scored_test["anomaly_probability"].to_numpy(), threshold=0.55)
        metrics_graph = _compute_metrics(y_test, scored_test["graph_probability"].to_numpy(), threshold=0.50)
        metrics_ens = _compute_metrics(y_test, scored_test["fraud_probability"].to_numpy(), threshold=cfg.threshold_high)

        # Zero-Day Unseen Fraud Benchmark (evaluate recall on held-out unseen fraud typologies vs normal)
        if "fraud_type" in test_df.columns:
            unseen_test_mask = test_df["fraud_type"].astype(str).isin(unseen_set).to_numpy()
        else:
            unseen_test_mask = np.zeros(len(test_df), dtype=bool)

        unseen_eval: Dict[str, Any] = {"count": int(unseen_test_mask.sum())}
        if unseen_test_mask.any():
            unseen_eval["ml_recall_at_0_50"] = round(float((scored_test.loc[unseen_test_mask, "ml_probability"] >= 0.50).mean()), 4)
            unseen_eval["anomaly_recall_at_0_55"] = round(float((scored_test.loc[unseen_test_mask, "anomaly_probability"] >= 0.55).mean()), 4)
            unseen_eval["graph_recall_at_0_50"] = round(float((scored_test.loc[unseen_test_mask, "graph_probability"] >= 0.50).mean()), 4)
            unseen_eval["ensemble_recall_at_high"] = round(float((scored_test.loc[unseen_test_mask, "fraud_probability"] >= cfg.threshold_high).mean()), 4)
            unseen_eval["ensemble_recall_at_medium"] = round(float((scored_test.loc[unseen_test_mask, "fraud_probability"] >= cfg.threshold_medium).mean()), 4)

        # Fraud-type detection breakdown
        by_type: Dict[str, Dict[str, Any]] = {}
        if "fraud_type" in scored_test.columns:
            for ftype, grp in scored_test.groupby("fraud_type"):
                by_type[str(ftype)] = {
                    "count": int(len(grp)),
                    "avg_fraud_probability": round(float(grp["fraud_probability"].mean()), 4),
                    "avg_anomaly_probability": round(float(grp["anomaly_probability"].mean()), 4),
                    "avg_graph_probability": round(float(grp["graph_probability"].mean()), 4),
                    "flagged_rate_medium": round(float((grp["fraud_probability"] >= cfg.threshold_medium).mean()), 4),
                    "flagged_rate_high": round(float((grp["fraud_probability"] >= cfg.threshold_high).mean()), 4),
                }

        metrics_report: Dict[str, Any] = {
            "dataset_summary": summarize_dataset(raw_df),
            "split": {
                "train_rows": int(len(train_df)),
                "test_rows": int(len(test_df)),
                "train_fraud_count": int(y_train.sum()),
                "test_fraud_count": int(y_test.sum()),
            },
            "models": {
                "tabular_ml": metrics_ml,
                "deep_anomaly": metrics_anom,
                "graph_ml": metrics_graph,
                "fraudshield_ensemble": metrics_ens,
            },
            "unseen_fraud_benchmark": unseen_eval,
            "by_fraud_type": by_type,
            "feature_importances": ml_model.feature_importances_,
            "training_curves": {
                "autoencoder_loss": anomaly_model.train_losses,
                "graphsage_loss": graph_model.train_losses,
            },
        }

        pipeline = cls(
            config=cfg,
            profiler=profiler,
            graph_builder=full_graph,
            ensemble=ensemble,
            metrics_report=metrics_report,
        )

        if save_artifacts:
            pipeline.save(ARTIFACTS_DIR)
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            raw_df.to_csv(DATA_DIR / "transactions.csv", index=False)
            scored_full = pipeline.score_dataframe(raw_df)
            scored_full.to_csv(DATA_DIR / "scored_transactions.csv", index=False)

        return pipeline

    def score_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Score an entire transaction DataFrame using the trained hybrid system."""
        work = df.sort_values("timestamp").reset_index(drop=True)
        beh_df = self.profiler.transform(work)

        # Build an inductive graph combining historical context + incoming batch
        batch_graph = TransactionGraphBuilder().fit(work)
        graph_df = batch_graph.transform(work)
        node_ids, X_nodes, edge_index = batch_graph.build_account_node_table(work)

        X_beh = beh_df[BEHAVIORAL_NUMERIC_FEATURES].to_numpy(dtype=np.float32)
        X_all = np.hstack([X_beh, graph_df[GRAPH_NUMERIC_FEATURES].to_numpy(dtype=np.float32)])

        return self.ensemble.score_transactions(
            df=work,
            X_all=X_all,
            X_behavioral=X_beh,
            features_df=beh_df,
            graph_features_df=graph_df,
            node_ids=node_ids,
            X_nodes=X_nodes,
            edge_index=edge_index,
        )

    def predict_single(self, tx: Dict[str, Any]) -> Dict[str, Any]:
        """Score a single transaction payload in real time."""
        row = {
            "transaction_id": tx.get("transaction_id", "TXN_LIVE_0001"),
            "timestamp": tx.get("timestamp", "2026-01-30T03:15:00"),
            "account_id": str(tx["account_id"]),
            "merchant_id": str(tx.get("merchant_id", "MRC_0001")),
            "recipient_account_id": str(tx.get("recipient_account_id", tx.get("merchant_id", "MRC_0001"))),
            "device_id": str(tx["device_id"]),
            "ip_address": str(tx["ip_address"]),
            "amount": float(tx["amount"]),
            "currency": str(tx.get("currency", "USD")),
            "channel": str(tx.get("channel", "online_web")),
            "merchant_category": str(tx.get("merchant_category", "electronics")),
            "country": str(tx.get("country", "US")),
            "is_international": int(tx.get("is_international", 0)),
        }
        single_df = pd.DataFrame([row])
        beh_df = self.profiler.transform(single_df)
        graph_df = self.graph_builder.transform(single_df)

        X_beh = beh_df[BEHAVIORAL_NUMERIC_FEATURES].to_numpy(dtype=np.float32)
        X_all = np.hstack([X_beh, graph_df[GRAPH_NUMERIC_FEATURES].to_numpy(dtype=np.float32)])

        scored = self.ensemble.score_transactions(
            df=single_df,
            X_all=X_all,
            X_behavioral=X_beh,
            features_df=beh_df,
            graph_features_df=graph_df,
        )
        rec = scored.iloc[0].to_dict()
        rec["recommended_action"] = (
            "BLOCK_AND_ESCALATE"
            if rec["risk_tier"] == "CRITICAL"
            else "STEP_UP_MFA_VERIFICATION"
            if rec["risk_tier"] == "HIGH"
            else "MONITOR"
            if rec["risk_tier"] == "MEDIUM"
            else "APPROVE"
        )
        return rec

    def save(self, directory: Path | str = ARTIFACTS_DIR) -> None:
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "config": self.config,
                "profiler": self.profiler,
                "graph_builder": self.graph_builder,
                "ensemble": self.ensemble,
                "metrics_report": self.metrics_report,
            },
            out_dir / "fraudshield_pipeline.joblib",
        )
        with open(out_dir / "metrics_report.json", "w", encoding="utf-8") as f:
            json.dump(self.metrics_report, f, indent=2)

    @classmethod
    def load(cls, directory: Path | str = ARTIFACTS_DIR) -> "FraudShieldPipeline":
        path = Path(directory) / "fraudshield_pipeline.joblib"
        bundle = joblib.load(path)
        return cls(
            config=bundle["config"],
            profiler=bundle["profiler"],
            graph_builder=bundle["graph_builder"],
            ensemble=bundle["ensemble"],
            metrics_report=bundle["metrics_report"],
        )

