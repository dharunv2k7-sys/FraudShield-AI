"""Realistic financial transaction dataset and fraud-ring simulator."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from fraudshield.config import PipelineConfig


HOME_COUNTRIES = ["US", "UK", "CA", "DE", "IN", "SG", "AU"]
HIGH_RISK_COUNTRIES = ["NG", "RU", "BR", "UA", "VN"]
CURRENCIES = {"US": "USD", "UK": "GBP", "CA": "CAD", "DE": "EUR", "IN": "INR", "SG": "SGD", "AU": "AUD"}
CHANNELS = ["card_present", "online_web", "mobile_app", "wire_transfer", "p2p_transfer", "atm"]
MERCHANT_CATEGORIES = [
    "groceries",
    "dining",
    "utilities",
    "electronics",
    "travel",
    "luxury_goods",
    "crypto_exchange",
    "gaming",
    "wire_remittance",
    "pharmacy",
]


def _make_ip(rng: np.random.Generator, subnet: int) -> str:
    return f"172.{subnet}.{int(rng.integers(1, 254))}.{int(rng.integers(2, 254))}"


def generate_transaction_dataset(config: PipelineConfig | None = None) -> pd.DataFrame:
    """Generate a realistic financial transaction dataset with behavioral baselines,
    known fraud typologies, graph-structured mule rings, and held-out unseen fraud patterns.
    """
    cfg = config or PipelineConfig()
    rng = np.random.default_rng(cfg.random_seed)

    start_time = datetime(2026, 1, 1, 0, 0, 0)
    total_days = 30

    # Create account behavioral profiles
    accounts: List[Dict] = []
    for i in range(cfg.n_accounts):
        home_country = str(rng.choice(HOME_COUNTRIES, p=[0.42, 0.14, 0.10, 0.10, 0.12, 0.06, 0.06]))
        accounts.append(
            {
                "account_id": f"ACC_{i:04d}",
                "home_country": home_country,
                "currency": CURRENCIES[home_country],
                "home_device": f"DEV_{i:04d}",
                "home_ip": _make_ip(rng, int(rng.integers(16, 64))),
                "mean_log_amt": float(rng.uniform(3.2, 5.2)),
                "std_log_amt": float(rng.uniform(0.35, 0.75)),
                "peak_hour": int(rng.integers(9, 21)),
            }
        )

    # Create merchant catalog
    merchants: List[Dict] = []
    for j in range(cfg.n_merchants):
        cat = str(rng.choice(MERCHANT_CATEGORIES, p=[0.18, 0.18, 0.12, 0.12, 0.10, 0.06, 0.06, 0.07, 0.05, 0.06]))
        merchants.append(
            {
                "merchant_id": f"MRC_{j:04d}",
                "category": cat,
                "country": str(rng.choice(HOME_COUNTRIES)),
            }
        )
    merchants_by_cat: Dict[str, List[Dict]] = {}
    for m in merchants:
        merchants_by_cat.setdefault(m["category"], []).append(m)

    n_fraud_total = int(cfg.n_transactions * cfg.fraud_ratio)
    n_legit = cfg.n_transactions - n_fraud_total

    rows: List[Dict] = []

    # 1. Legitimate baseline transactions across full 30-day window
    for _ in range(n_legit):
        acc = accounts[int(rng.integers(0, cfg.n_accounts))]
        day_offset = float(rng.uniform(0, total_days))
        hour = int(np.clip(rng.normal(acc["peak_hour"], 3.5), 0, 23))
        minute = int(rng.integers(0, 60))
        second = int(rng.integers(0, 60))
        ts = start_time + timedelta(days=int(day_offset), hours=hour, minutes=minute, seconds=second)

        amount = float(np.round(np.exp(rng.normal(acc["mean_log_amt"], acc["std_log_amt"])), 2))
        amount = max(1.5, min(amount, 4500.0))

        # Occasional legitimate travel / secondary personal device
        is_travel = rng.random() < 0.04
        country = str(rng.choice(HOME_COUNTRIES)) if is_travel else acc["home_country"]
        device = f"DEV_ALT_{acc['account_id']}" if rng.random() < 0.05 else acc["home_device"]
        ip = _make_ip(rng, 90) if is_travel else acc["home_ip"]

        cat = str(
            rng.choice(
                ["groceries", "dining", "utilities", "electronics", "travel", "pharmacy", "gaming", "luxury_goods"],
                p=[0.26, 0.24, 0.16, 0.10, 0.08, 0.08, 0.05, 0.03],
            )
        )
        merch = rng.choice(merchants_by_cat.get(cat, merchants))
        channel = str(rng.choice(["card_present", "online_web", "mobile_app", "p2p_transfer", "atm"], p=[0.38, 0.28, 0.22, 0.08, 0.04]))
        recipient = (
            f"ACC_{int(rng.integers(0, cfg.n_accounts)):04d}"
            if channel == "p2p_transfer"
            else merch["merchant_id"]
        )

        rows.append(
            {
                "timestamp": ts,
                "account_id": acc["account_id"],
                "merchant_id": merch["merchant_id"],
                "recipient_account_id": recipient,
                "device_id": device,
                "ip_address": ip,
                "amount": amount,
                "currency": acc["currency"],
                "channel": channel,
                "merchant_category": cat,
                "country": country,
                "is_international": int(country != acc["home_country"]),
                "is_fraud": 0,
                "fraud_type": "legitimate",
            }
        )

    # 2. Known Fraud Typologies (distributed across days 0..29)
    n_known_fraud = int(n_fraud_total * 0.78)
    n_unseen_fraud = n_fraud_total - n_known_fraud

    # Allocate known fraud subtypes
    n_burst = max(10, int(n_known_fraud * 0.22))
    n_ato = max(10, int(n_known_fraud * 0.22))
    n_mule = max(12, int(n_known_fraud * 0.26))
    n_smurf = max(10, int(n_known_fraud * 0.16))
    raw_travel = max(8, n_known_fraud - (n_burst + n_ato + n_mule + n_smurf))
    n_travel = (raw_travel // 2) * 2
    n_burst += raw_travel - n_travel

    # 2a. Card Testing Bursts (rapid online bursts on victim accounts)
    burst_victims = rng.choice(cfg.n_accounts, size=max(4, n_burst // 5), replace=False)
    for idx in range(n_burst):
        acc = accounts[int(burst_victims[idx % len(burst_victims)])]
        base_day = int((idx * 27) / max(1, n_burst))
        ts = start_time + timedelta(days=base_day, hours=int(rng.integers(1, 5)), minutes=int(rng.integers(0, 20)), seconds=idx % 60)
        merch = rng.choice(merchants_by_cat.get("gaming", merchants) + merchants_by_cat.get("electronics", merchants))
        rows.append(
            {
                "timestamp": ts,
                "account_id": acc["account_id"],
                "merchant_id": merch["merchant_id"],
                "recipient_account_id": merch["merchant_id"],
                "device_id": f"DEV_BOT_{idx % 4:02d}",
                "ip_address": _make_ip(rng, 210 + (idx % 3)),
                "amount": float(np.round(rng.uniform(4.5, 48.0), 2)),
                "currency": acc["currency"],
                "channel": "online_web",
                "merchant_category": merch["category"],
                "country": str(rng.choice(HIGH_RISK_COUNTRIES)),
                "is_international": 1,
                "is_fraud": 1,
                "fraud_type": "card_testing_burst",
            }
        )

    # 2b. Account Takeover (new device + foreign IP + massive spend spike at off-hours)
    for idx in range(n_ato):
        acc = accounts[int(rng.integers(0, cfg.n_accounts))]
        day_offset = int(rng.integers(0, total_days))
        ts = start_time + timedelta(days=day_offset, hours=int(rng.integers(0, 5)), minutes=int(rng.integers(0, 60)), seconds=int(rng.integers(0, 60)))
        cat = str(rng.choice(["electronics", "luxury_goods", "crypto_exchange"]))
        merch = rng.choice(merchants_by_cat.get(cat, merchants))
        rows.append(
            {
                "timestamp": ts,
                "account_id": acc["account_id"],
                "merchant_id": merch["merchant_id"],
                "recipient_account_id": merch["merchant_id"],
                "device_id": f"DEV_ATO_{idx % 12:03d}",
                "ip_address": _make_ip(rng, 220 + (idx % 5)),
                "amount": float(np.round(rng.uniform(2200.0, 9800.0), 2)),
                "currency": acc["currency"],
                "channel": str(rng.choice(["online_web", "mobile_app"])),
                "merchant_category": cat,
                "country": str(rng.choice(HIGH_RISK_COUNTRIES)),
                "is_international": 1,
                "is_fraud": 1,
                "fraud_type": "account_takeover",
            }
        )

    # 2c. Mule Rings (connected account clusters sharing attacker devices & proxy IPs)
    n_rings = 5
    ring_size = 6
    ring_accounts_pool = rng.choice(cfg.n_accounts, size=n_rings * ring_size, replace=False)
    for idx in range(n_mule):
        ring_id = idx % n_rings
        ring_members = ring_accounts_pool[ring_id * ring_size : (ring_id + 1) * ring_size]
        src_pos = idx % ring_size
        dst_pos = (src_pos + 1) % ring_size
        src_acc = accounts[int(ring_members[src_pos])]
        dst_acc = accounts[int(ring_members[dst_pos])]

        day_offset = int((idx * 28) / max(1, n_mule))
        ts = start_time + timedelta(days=day_offset, hours=int(rng.integers(0, 24)), minutes=int(rng.integers(0, 60)), seconds=int(rng.integers(0, 60)))
        merch = rng.choice(merchants_by_cat.get("wire_remittance", merchants))

        rows.append(
            {
                "timestamp": ts,
                "account_id": src_acc["account_id"],
                "merchant_id": merch["merchant_id"],
                "recipient_account_id": dst_acc["account_id"],
                "device_id": f"DEV_RING_{ring_id:02d}_{idx % 2}",
                "ip_address": f"198.51.{100 + ring_id}.{10 + (idx % 3)}",
                "amount": float(np.round(rng.uniform(1400.0, 6500.0), 2)),
                "currency": src_acc["currency"],
                "channel": str(rng.choice(["p2p_transfer", "wire_transfer"])),
                "merchant_category": "wire_remittance",
                "country": str(rng.choice(HIGH_RISK_COUNTRIES + ["US"])),
                "is_international": 1,
                "is_fraud": 1,
                "fraud_type": "mule_ring",
            }
        )

    # 2d. Structuring / Smurfing (repeated transfers just under $10,000 threshold)
    smurf_accounts = rng.choice(cfg.n_accounts, size=max(4, n_smurf // 6), replace=False)
    for idx in range(n_smurf):
        acc = accounts[int(smurf_accounts[idx % len(smurf_accounts)])]
        day_offset = int((idx * 27) / max(1, n_smurf))
        ts = start_time + timedelta(days=day_offset, hours=int(rng.integers(8, 22)), minutes=int(rng.integers(0, 60)), seconds=int(rng.integers(0, 60)))
        merch = rng.choice(merchants_by_cat.get("wire_remittance", merchants))
        rows.append(
            {
                "timestamp": ts,
                "account_id": acc["account_id"],
                "merchant_id": merch["merchant_id"],
                "recipient_account_id": f"EXT_MULE_{idx % 6:02d}",
                "device_id": acc["home_device"],
                "ip_address": acc["home_ip"],
                "amount": float(np.round(rng.uniform(9150.0, 9940.0), 2)),
                "currency": acc["currency"],
                "channel": "wire_transfer",
                "merchant_category": "wire_remittance",
                "country": acc["home_country"],
                "is_international": 0,
                "is_fraud": 1,
                "fraud_type": "structuring_smurfing",
            }
        )

    # 2e. Impossible Travel (pairs of distant-country transactions within 25 minutes)
    for idx in range(n_travel // 2):
        acc = accounts[int(rng.integers(0, cfg.n_accounts))]
        day_offset = int(rng.integers(0, total_days))
        ts1 = start_time + timedelta(days=day_offset, hours=int(rng.integers(6, 20)), minutes=int(rng.integers(0, 50)))
        ts2 = ts1 + timedelta(minutes=int(rng.integers(5, 25)))
        merch1 = rng.choice(merchants_by_cat.get("travel", merchants))
        merch2 = rng.choice(merchants_by_cat.get("luxury_goods", merchants))

        c1, c2 = rng.choice(["US", "SG", "UK", "NG", "RU", "BR"], size=2, replace=False)
        for ts_i, m_i, c_i, dev_i in [(ts1, merch1, str(c1), acc["home_device"]), (ts2, merch2, str(c2), f"DEV_TRV_{idx % 5:02d}")]:
            rows.append(
                {
                    "timestamp": ts_i,
                    "account_id": acc["account_id"],
                    "merchant_id": m_i["merchant_id"],
                    "recipient_account_id": m_i["merchant_id"],
                    "device_id": dev_i,
                    "ip_address": _make_ip(rng, 240 + (idx % 4)),
                    "amount": float(np.round(rng.uniform(850.0, 3900.0), 2)),
                    "currency": acc["currency"],
                    "channel": "card_present",
                    "merchant_category": m_i["category"],
                    "country": c_i,
                    "is_international": int(c_i != acc["home_country"]),
                    "is_fraud": 1,
                    "fraud_type": "impossible_travel",
                }
            )

    # 3. Held-Out Unseen (Zero-Day) Fraud Typologies
    # Placed strictly in the last 22% of the timeline (days 23..29) so chronological train split never sees them!
    n_unseen_1 = n_unseen_fraud // 2
    n_unseen_2 = n_unseen_fraud - n_unseen_1

    # 3a. unseen_crypto_drain: atypical high-value crypto + remittance drain via fresh rotating hardware & odd hours
    for idx in range(n_unseen_1):
        acc = accounts[int(rng.integers(0, cfg.n_accounts))]
        day_offset = int(rng.integers(24, total_days))
        ts = start_time + timedelta(days=day_offset, hours=int(rng.integers(2, 5)), minutes=int(rng.integers(0, 60)), seconds=int(rng.integers(0, 60)))
        merch = rng.choice(merchants_by_cat.get("crypto_exchange", merchants))
        rows.append(
            {
                "timestamp": ts,
                "account_id": acc["account_id"],
                "merchant_id": merch["merchant_id"],
                "recipient_account_id": f"CRYPTO_VAULT_{idx % 3:02d}",
                "device_id": f"DEV_ZERODAY_A_{idx:04d}",
                "ip_address": _make_ip(rng, 250),
                "amount": float(np.round(rng.uniform(11500.0, 24500.0), 2)),
                "currency": acc["currency"],
                "channel": "wire_transfer",
                "merchant_category": "crypto_exchange",
                "country": str(rng.choice(HIGH_RISK_COUNTRIES)),
                "is_international": 1,
                "is_fraud": 1,
                "fraud_type": "unseen_crypto_drain",
            }
        )

    # 3b. unseen_coordinated_micro_burst: domestic daytime moderate-amount bursts across a coordinated ring
    # Designed so single-tx supervised heuristics (high-risk country/night/huge-amount) do NOT fire,
    # testing Deep Autoencoder multi-feature anomaly + GraphSAGE ring detection.
    sink_merchant = merchants_by_cat.get("utilities", merchants)[0]
    dormant_pool = rng.choice(cfg.n_accounts, size=min(18, cfg.n_accounts), replace=False)
    for idx in range(n_unseen_2):
        acc = accounts[int(dormant_pool[idx % len(dormant_pool)])]
        day_offset = int(rng.integers(24, total_days))
        ts = start_time + timedelta(days=day_offset, hours=14, minutes=10 + (idx % 8), seconds=idx % 60)
        rows.append(
            {
                "timestamp": ts,
                "account_id": acc["account_id"],
                "merchant_id": sink_merchant["merchant_id"],
                "recipient_account_id": sink_merchant["merchant_id"],
                "device_id": f"DEV_ZERODAY_RING_{idx % 2}",
                "ip_address": f"203.0.113.{10 + (idx % 2)}",
                "amount": float(np.round(rng.uniform(410.0, 590.0), 2)),
                "currency": acc["currency"],
                "channel": "mobile_app",
                "merchant_category": "utilities",
                "country": acc["home_country"],
                "is_international": 0,
                "is_fraud": 1,
                "fraud_type": "unseen_coordinated_micro_burst",
            }
        )

    df = pd.DataFrame(rows)
    df = df.sort_values("timestamp").reset_index(drop=True)
    df.insert(0, "transaction_id", [f"TXN_{i:06d}" for i in range(len(df))])
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    return df
