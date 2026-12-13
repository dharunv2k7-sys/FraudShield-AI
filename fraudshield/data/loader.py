"""Dataset loading, schema validation, normalization, and EDA summary utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd


COLUMN_ALIASES = {
    "tx_id": "transaction_id",
    "id": "transaction_id",
    "time": "timestamp",
    "date": "timestamp",
    "user_id": "account_id",
    "customer_id": "account_id",
    "nameOrig": "account_id",
    "nameDest": "recipient_account_id",
    "amt": "amount",
    "type": "channel",
    "category": "merchant_category",
    "isFraud": "is_fraud",
    "Class": "is_fraud",
}


def load_and_normalize_csv(source: str | Path | Any) -> pd.DataFrame:
    """Load a transaction CSV from path or file-like object and normalize columns
    into the FraudShield canonical schema.
    """
    df = pd.read_csv(source)
    rename_map = {col: COLUMN_ALIASES[col] for col in df.columns if col in COLUMN_ALIASES and COLUMN_ALIASES[col] not in df.columns}
    if rename_map:
        df = df.rename(columns=rename_map)

    n = len(df)
    if "transaction_id" not in df.columns:
        df["transaction_id"] = [f"TXN_{i:06d}" for i in range(n)]
    if "timestamp" not in df.columns:
        base = pd.Timestamp("2026-01-01")
        df["timestamp"] = [(base + pd.Timedelta(minutes=i * 3)).strftime("%Y-%m-%dT%H:%M:%S") for i in range(n)]
    else:
        # Handle numeric timestamps (e.g. seconds offset like Kaggle CreditCard)
        if pd.api.types.is_numeric_dtype(df["timestamp"]):
            base = pd.Timestamp("2026-01-01")
            df["timestamp"] = pd.to_datetime(base) + pd.to_timedelta(df["timestamp"], unit="s")
            df["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S")
        else:
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce").fillna(pd.Timestamp("2026-01-01")).dt.strftime("%Y-%m-%dT%H:%M:%S")

    if "account_id" not in df.columns:
        df["account_id"] = [f"ACC_{i % 200:04d}" for i in range(n)]
    if "merchant_id" not in df.columns:
        df["merchant_id"] = [f"MRC_{i % 60:04d}" for i in range(n)]
    if "recipient_account_id" not in df.columns:
        df["recipient_account_id"] = df["merchant_id"]
    if "device_id" not in df.columns:
        df["device_id"] = "DEV_" + df["account_id"].astype(str)
    if "ip_address" not in df.columns:
        df["ip_address"] = "172.16.0.1"
    if "amount" not in df.columns:
        raise ValueError("Input CSV must contain an 'amount' (or 'amt') column.")
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0).clip(lower=0.0)

    if "currency" not in df.columns:
        df["currency"] = "USD"
    if "channel" not in df.columns:
        df["channel"] = "online_web"
    if "merchant_category" not in df.columns:
        df["merchant_category"] = "general"
    if "country" not in df.columns:
        df["country"] = "US"
    if "is_international" not in df.columns:
        df["is_international"] = 0

    df["account_id"] = df["account_id"].astype(str)
    df["merchant_id"] = df["merchant_id"].astype(str)
    df["recipient_account_id"] = df["recipient_account_id"].astype(str)
    df["device_id"] = df["device_id"].astype(str)
    df["ip_address"] = df["ip_address"].astype(str)

    if "is_fraud" in df.columns:
        df["is_fraud"] = pd.to_numeric(df["is_fraud"], errors="coerce").fillna(0).astype(int)
    if "fraud_type" not in df.columns and "is_fraud" in df.columns:
        df["fraud_type"] = np.where(df["is_fraud"] == 1, "fraud", "legitimate")

    return df.sort_values("timestamp").reset_index(drop=True)


def summarize_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute exploratory statistics for a transaction dataset."""
    summary: Dict[str, Any] = {
        "total_transactions": int(len(df)),
        "unique_accounts": int(df["account_id"].nunique()),
        "unique_merchants": int(df["merchant_id"].nunique()),
        "unique_devices": int(df["device_id"].nunique()),
        "unique_ips": int(df["ip_address"].nunique()),
        "total_volume": float(df["amount"].sum()),
        "mean_amount": float(df["amount"].mean()),
        "median_amount": float(df["amount"].median()),
        "p95_amount": float(df["amount"].quantile(0.95)),
    }
    if "is_fraud" in df.columns:
        fraud_count = int(df["is_fraud"].sum())
        summary["fraud_count"] = fraud_count
        summary["fraud_rate"] = float(fraud_count / max(1, len(df)))
        if "fraud_type" in df.columns:
            summary["fraud_type_counts"] = df["fraud_type"].value_counts().to_dict()
    return summary
