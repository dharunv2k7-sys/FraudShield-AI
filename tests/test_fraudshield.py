"""Comprehensive test suite for FraudShield AI."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from fraudshield.config import PipelineConfig
from fraudshield.data.generator import generate_transaction_dataset
from fraudshield.data.loader import load_and_normalize_csv
from fraudshield.features.behavioral import BEHAVIORAL_NUMERIC_FEATURES, BehavioralProfiler
from fraudshield.features.graph_features import (
    GRAPH_NUMERIC_FEATURES,
    TransactionGraphBuilder,
    extract_suspicious_network,
)
from fraudshield.pipeline import FraudShieldPipeline


def test_dataset_generator_and_unseen_split() -> None:
    cfg = PipelineConfig(n_accounts=120, n_merchants=30, n_transactions=2000)
    df = generate_transaction_dataset(cfg)
    assert len(df) == 2000
    assert {"transaction_id", "account_id", "device_id", "ip_address", "amount", "is_fraud", "fraud_type"}.issubset(df.columns)
    assert df["is_fraud"].sum() > 20
    assert set(cfg.unseen_fraud_types).issubset(set(df["fraud_type"].unique()))


def test_behavioral_and_graph_features_no_nans() -> None:
    cfg = PipelineConfig(n_accounts=100, n_merchants=25, n_transactions=1500)
    df = generate_transaction_dataset(cfg)

    profiler = BehavioralProfiler().fit(df)
    beh_df = profiler.transform(df)
    assert beh_df[BEHAVIORAL_NUMERIC_FEATURES].isna().sum().sum() == 0

    graph_builder = TransactionGraphBuilder().fit(df)
    graph_df = graph_builder.transform(df)
    assert graph_df[GRAPH_NUMERIC_FEATURES].isna().sum().sum() == 0

    mule_rows = df["fraud_type"] == "mule_ring"
    if mule_rows.any():
        assert (graph_df.loc[mule_rows.values, "shared_device_accounts"] >= 2).any()


def test_end_to_end_pipeline_and_unseen_fraud_detection(tmp_path) -> None:
    cfg = PipelineConfig(
        n_accounts=180,
        n_merchants=40,
        n_transactions=3000,
        ae_epochs=8,
        gnn_epochs=15,
    )
    pipeline = FraudShieldPipeline.train_and_evaluate(config=cfg, save_artifacts=False)
    ens_metrics = pipeline.metrics_report["models"]["fraudshield_ensemble"]
    assert ens_metrics["roc_auc"] >= 0.85

    unseen_bench = pipeline.metrics_report["unseen_fraud_benchmark"]
    assert unseen_bench["count"] > 0
    assert unseen_bench["anomaly_recall_at_0_55"] >= 0.40

    # Persistence roundtrip
    pipeline.save(tmp_path)
    loaded = FraudShieldPipeline.load(tmp_path)

    legit_pred = loaded.predict_single(
        {
            "account_id": "ACC_0001",
            "merchant_id": "MRC_0001",
            "device_id": "DEV_0001",
            "ip_address": "172.20.10.5",
            "amount": 38.50,
            "channel": "card_present",
            "merchant_category": "groceries",
            "country": "US",
            "is_international": 0,
            "timestamp": "2026-01-29T13:00:00",
        }
    )
    fraud_pred = loaded.predict_single(
        {
            "account_id": "ACC_0001",
            "merchant_id": "MRC_0010",
            "recipient_account_id": "CRYPTO_VAULT_01",
            "device_id": "DEV_UNKNOWN_999",
            "ip_address": "172.250.99.99",
            "amount": 18500.0,
            "channel": "wire_transfer",
            "merchant_category": "crypto_exchange",
            "country": "RU",
            "is_international": 1,
            "timestamp": "2026-01-29T03:10:00",
        }
    )
    assert 0.0 <= legit_pred["fraud_probability"] <= 1.0
    assert 0.0 <= fraud_pred["fraud_probability"] <= 1.0
    assert fraud_pred["fraud_probability"] > legit_pred["fraud_probability"]
    assert fraud_pred["risk_tier"] in {"HIGH", "CRITICAL"}


def test_suspicious_network_extraction_and_csv_loader() -> None:
    cfg = PipelineConfig(n_accounts=120, n_merchants=30, n_transactions=1200)
    df = generate_transaction_dataset(cfg)
    scores = np.where(df["is_fraud"].to_numpy() == 1, 0.92, 0.05)
    net = extract_suspicious_network(df, scores, min_risk_score=0.60, max_transactions=60)
    assert len(net["nodes"]) > 0
    assert len(net["edges"]) > 0

    csv_buf = io.StringIO("amount,account_id,country\n120.5,USER_1,US\n9800.0,USER_2,RU\n")
    norm_df = load_and_normalize_csv(csv_buf)
    assert len(norm_df) == 2
    assert "transaction_id" in norm_df.columns
    assert "device_id" in norm_df.columns


def test_fastapi_endpoints() -> None:
    from fraudshield.api import server

    cfg = PipelineConfig(
        n_accounts=160,
        n_merchants=35,
        n_transactions=2200,
        ae_epochs=6,
        gnn_epochs=12,
    )
    test_pipeline = FraudShieldPipeline.train_and_evaluate(config=cfg, save_artifacts=False)
    server.get_pipeline.cache_clear()
    server.get_pipeline = lambda: test_pipeline  # type: ignore[assignment]

    client = TestClient(server.app)
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_pred = client.post(
        "/predict",
        json={
            "account_id": "ACC_0010",
            "merchant_id": "MRC_0005",
            "device_id": "DEV_ATO_99",
            "ip_address": "172.220.11.45",
            "amount": 7500.0,
            "channel": "online_web",
            "merchant_category": "crypto_exchange",
            "country": "NG",
            "is_international": 1,
        },
    )
    assert r_pred.status_code == 200
    body = r_pred.json()
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert "recommended_action" in body

    csv_payload = "transaction_id,timestamp,account_id,amount,channel,merchant_category,country\nT1,2026-01-30T03:00:00,ACC_0010,9500,wire_transfer,crypto_exchange,RU\n"
    r_batch = client.post("/analyze-batch", files={"file": ("sample.csv", csv_payload, "text/csv")})
    assert r_batch.status_code == 200
    assert r_batch.json()["summary"]["total_transactions"] == 1
