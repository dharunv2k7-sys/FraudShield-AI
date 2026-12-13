"""FastAPI server exposing real-time FraudShield AI scoring, batch analysis, and graph endpoints."""

from __future__ import annotations

import io
from functools import lru_cache
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from fraudshield.config import ARTIFACTS_DIR, DATA_DIR
from fraudshield.data.loader import load_and_normalize_csv, summarize_dataset
from fraudshield.features.graph_features import extract_suspicious_network
from fraudshield.pipeline import FraudShieldPipeline


app = FastAPI(
    title="FraudShield AI API",
    description="Intelligent Financial Fraud Detection combining Machine Learning, Deep Learning Anomaly Detection, and Graph ML.",
    version="1.0.0",
)


class TransactionRequest(BaseModel):
    transaction_id: Optional[str] = Field(default="TXN_LIVE_0001")
    timestamp: Optional[str] = Field(default="2026-01-30T03:15:00")
    account_id: str = Field(..., examples=["ACC_0042"])
    merchant_id: str = Field(default="MRC_0010")
    recipient_account_id: Optional[str] = Field(default=None)
    device_id: str = Field(..., examples=["DEV_NEW_999"])
    ip_address: str = Field(..., examples=["198.51.100.12"])
    amount: float = Field(..., ge=0.0, examples=[5400.0])
    currency: str = Field(default="USD")
    channel: str = Field(default="online_web")
    merchant_category: str = Field(default="crypto_exchange")
    country: str = Field(default="NG")
    is_international: int = Field(default=1, ge=0, le=1)


@lru_cache(maxsize=1)
def get_pipeline() -> FraudShieldPipeline:
    if not (ARTIFACTS_DIR / "fraudshield_pipeline.joblib").exists():
        return FraudShieldPipeline.train_and_evaluate(save_artifacts=True)
    return FraudShieldPipeline.load(ARTIFACTS_DIR)


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "service": "FraudShield AI"}


@app.get("/metrics")
def metrics() -> Dict[str, Any]:
    pipeline = get_pipeline()
    return pipeline.metrics_report


@app.post("/predict")
def predict_transaction(tx: TransactionRequest) -> Dict[str, Any]:
    pipeline = get_pipeline()
    payload = tx.model_dump()
    if payload["recipient_account_id"] is None:
        payload["recipient_account_id"] = payload["merchant_id"]
    return pipeline.predict_single(payload)


@app.post("/analyze-batch")
async def analyze_batch(file: UploadFile = File(...)) -> Dict[str, Any]:
    try:
        raw_bytes = await file.read()
        df = load_and_normalize_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}") from exc

    pipeline = get_pipeline()
    scored = pipeline.score_dataframe(df)
    top_flagged = (
        scored.sort_values("fraud_probability", ascending=False)
        .head(25)[
            [
                "transaction_id",
                "timestamp",
                "account_id",
                "amount",
                "channel",
                "country",
                "fraud_probability",
                "ml_probability",
                "anomaly_probability",
                "graph_probability",
                "risk_tier",
                "suspicious_patterns",
            ]
        ]
        .to_dict(orient="records")
    )
    return {
        "summary": summarize_dataset(df),
        "flagged_count": int(scored["is_flagged"].sum()),
        "critical_count": int((scored["risk_tier"] == "CRITICAL").sum()),
        "top_suspicious_transactions": top_flagged,
    }


@app.get("/graph/subgraph")
def get_suspicious_subgraph(min_risk: float = 0.60, max_transactions: int = 100) -> Dict[str, Any]:
    scored_path = DATA_DIR / "scored_transactions.csv"
    if scored_path.exists():
        scored = pd.read_csv(scored_path)
    else:
        pipeline = get_pipeline()
        raw_path = DATA_DIR / "transactions.csv"
        if raw_path.exists():
            raw_df = pd.read_csv(raw_path)
        else:
            from fraudshield.data.generator import generate_transaction_dataset
            raw_df = generate_transaction_dataset(pipeline.config)
        scored = pipeline.score_dataframe(raw_df)

    return extract_suspicious_network(
        df=scored,
        scores=scored["fraud_probability"].to_numpy(dtype=float),
        min_risk_score=min_risk,
        max_transactions=max_transactions,
    )
