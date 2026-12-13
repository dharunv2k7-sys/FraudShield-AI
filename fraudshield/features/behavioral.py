"""Behavioral profiling, velocity features, and suspicious pattern detection."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Tuple

import numpy as np
import pandas as pd


HIGH_RISK_COUNTRIES = {"NG", "RU", "BR", "UA", "VN"}
HIGH_RISK_CATEGORIES = {"crypto_exchange", "wire_remittance", "luxury_goods"}

BEHAVIORAL_NUMERIC_FEATURES = [
    "log_amount",
    "amount_zscore_account",
    "amount_ratio_to_median",
    "hour_sin",
    "hour_cos",
    "is_night_tx",
    "is_weekend",
    "is_international",
    "time_since_prev_tx_log",
    "tx_velocity_1h",
    "tx_velocity_24h",
    "amount_sum_24h_log",
    "is_new_device_for_account",
    "is_new_country_for_account",
    "is_impossible_travel",
    "is_structuring_range",
    "is_high_risk_country",
    "is_high_risk_category",
    "channel_idx",
    "category_idx",
    "country_idx",
]


@dataclass
class BehavioralProfiler:
    """Fits per-account behavioral baselines and categorical vocabularies,
    and computes causal velocity & behavioral drift features for batch or single-tx inference.
    """

    account_stats: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    global_mean_log_amt: float = 4.2
    global_std_log_amt: float = 0.8
    channel_vocab: Dict[str, int] = field(default_factory=dict)
    category_vocab: Dict[str, int] = field(default_factory=dict)
    country_vocab: Dict[str, int] = field(default_factory=dict)

    def fit(self, df: pd.DataFrame) -> "BehavioralProfiler":
        """Learn global vocabularies and per-account historical baselines from training data."""
        log_amts = np.log1p(df["amount"].to_numpy(dtype=float))
        self.global_mean_log_amt = float(np.mean(log_amts)) if len(log_amts) else 4.2
        self.global_std_log_amt = float(max(0.25, np.std(log_amts))) if len(log_amts) else 0.8

        self.channel_vocab = {v: i + 1 for i, v in enumerate(sorted(df["channel"].astype(str).unique()))}
        self.category_vocab = {v: i + 1 for i, v in enumerate(sorted(df["merchant_category"].astype(str).unique()))}
        self.country_vocab = {v: i + 1 for i, v in enumerate(sorted(df["country"].astype(str).unique()))}

        self.account_stats = {}
        # Use non-fraud transactions when available to anchor clean behavioral baselines
        baseline_df = df[df["is_fraud"] == 0] if "is_fraud" in df.columns and (df["is_fraud"] == 0).any() else df
        for acc_id, grp in baseline_df.groupby("account_id", sort=False):
            amts = grp["amount"].to_numpy(dtype=float)
            log_a = np.log1p(amts)
            home_country = str(grp["country"].mode().iloc[0]) if len(grp) else "US"
            known_devices = set(grp["device_id"].astype(str).unique())
            last_ts = pd.to_datetime(grp["timestamp"]).max()
            last_country = str(grp.sort_values("timestamp")["country"].iloc[-1])
            self.account_stats[str(acc_id)] = {
                "mean_amt": float(np.mean(amts)),
                "std_amt": float(max(10.0, np.std(amts))),
                "median_amt": float(np.median(amts)),
                "mean_log_amt": float(np.mean(log_a)),
                "std_log_amt": float(max(0.2, np.std(log_a))),
                "home_country": home_country,
                "known_devices": known_devices,
                "last_ts": last_ts.timestamp(),
                "last_country": last_country,
            }
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute causal behavioral, temporal, and velocity features without future leakage."""
        work = df.copy()
        work["_ts_dt"] = pd.to_datetime(work["timestamp"])
        work = work.sort_values("_ts_dt").reset_index(drop=True)

        n = len(work)
        ts_sec = work["_ts_dt"].astype("datetime64[ns]").astype("int64").to_numpy() / 1e9
        hours = work["_ts_dt"].dt.hour.to_numpy()
        dow = work["_ts_dt"].dt.day_of_week.to_numpy()

        amounts = work["amount"].to_numpy(dtype=float)
        log_amount = np.log1p(amounts)
        hour_sin = np.sin(2.0 * np.pi * hours / 24.0)
        hour_cos = np.cos(2.0 * np.pi * hours / 24.0)
        is_night_tx = ((hours >= 0) & (hours <= 5)).astype(float)
        is_weekend = (dow >= 5).astype(float)

        amount_zscore = np.zeros(n, dtype=float)
        amount_ratio_med = np.ones(n, dtype=float)
        time_since_prev_log = np.full(n, np.log1p(86400.0), dtype=float)
        vel_1h = np.ones(n, dtype=float)
        vel_24h = np.ones(n, dtype=float)
        amt_sum_24h_log = np.zeros(n, dtype=float)
        is_new_device = np.zeros(n, dtype=float)
        is_new_country = np.zeros(n, dtype=float)
        is_impossible_travel = np.zeros(n, dtype=float)

        # Online causal tracking per account
        history_1h: Dict[str, Deque[float]] = {}
        history_24h: Dict[str, Deque[Tuple[float, float]]] = {}
        seen_devices: Dict[str, set] = {}
        country_counts: Dict[str, Dict[str, int]] = {}
        last_tx_info: Dict[str, Tuple[float, str]] = {}
        running_sum: Dict[str, float] = {}
        running_sq_sum: Dict[str, float] = {}
        running_cnt: Dict[str, int] = {}

        accounts = work["account_id"].astype(str).tolist()
        devices = work["device_id"].astype(str).tolist()
        countries = work["country"].astype(str).tolist()

        for idx in range(n):
            acc = accounts[idx]
            t = float(ts_sec[idx])
            amt = float(amounts[idx])
            l_amt = float(log_amount[idx])
            dev = devices[idx]
            ctry = countries[idx]

            # Baseline stats (fall back to fitted stats or global defaults if unseen account)
            fitted = self.account_stats.get(acc)
            cnt = running_cnt.get(acc, 0)
            if cnt >= 3:
                mean_l = running_sum[acc] / cnt
                var_l = max(0.04, (running_sq_sum[acc] / cnt) - mean_l * mean_l)
                std_l = float(np.sqrt(var_l))
                med_a = float(np.expm1(mean_l))
            elif fitted is not None:
                mean_l = fitted["mean_log_amt"]
                std_l = fitted["std_log_amt"]
                med_a = fitted["median_amt"]
            else:
                mean_l = self.global_mean_log_amt
                std_l = self.global_std_log_amt
                med_a = float(np.expm1(mean_l))

            amount_zscore[idx] = float(np.clip((l_amt - mean_l) / max(0.2, std_l), -5.0, 10.0))
            amount_ratio_med[idx] = float(np.clip(amt / max(1.0, med_a), 0.0, 50.0))

            # Device novelty
            acc_devs = seen_devices.setdefault(acc, set(fitted["known_devices"]) if fitted else set())
            if acc_devs and dev not in acc_devs:
                is_new_device[idx] = 1.0
            acc_devs.add(dev)

            # Country novelty & impossible travel
            acc_ctrys = country_counts.setdefault(acc, {})
            if acc_ctrys:
                dominant_ctry = max(acc_ctrys, key=acc_ctrys.get)
                is_new_country[idx] = float(ctry != dominant_ctry)
            elif fitted is not None:
                is_new_country[idx] = float(ctry != fitted["home_country"])
            acc_ctrys[ctry] = acc_ctrys.get(ctry, 0) + 1

            prev = last_tx_info.get(acc)
            if prev is None and fitted is not None and t > fitted["last_ts"]:
                prev = (fitted["last_ts"], fitted["last_country"])
            if prev is not None:
                dt = max(1.0, t - prev[0])
                time_since_prev_log[idx] = float(np.log1p(min(dt, 604800.0)))
                if ctry != prev[1] and dt <= 3600.0:
                    is_impossible_travel[idx] = 1.0
            last_tx_info[acc] = (t, ctry)

            # Sliding 1h & 24h velocity
            q1 = history_1h.setdefault(acc, deque())
            q1.append(t)
            while q1 and (t - q1[0]) > 3600.0:
                q1.popleft()
            vel_1h[idx] = float(len(q1))

            q24 = history_24h.setdefault(acc, deque())
            q24.append((t, amt))
            while q24 and (t - q24[0][0]) > 86400.0:
                q24.popleft()
            vel_24h[idx] = float(len(q24))
            amt_sum_24h_log[idx] = float(np.log1p(sum(x[1] for x in q24)))

            # Update causal amount stats
            running_sum[acc] = running_sum.get(acc, 0.0) + l_amt
            running_sq_sum[acc] = running_sq_sum.get(acc, 0.0) + l_amt * l_amt
            running_cnt[acc] = cnt + 1

        feat = pd.DataFrame(
            {
                "transaction_id": work["transaction_id"].values,
                "log_amount": log_amount,
                "amount_zscore_account": amount_zscore,
                "amount_ratio_to_median": amount_ratio_med,
                "hour_sin": hour_sin,
                "hour_cos": hour_cos,
                "is_night_tx": is_night_tx,
                "is_weekend": is_weekend,
                "is_international": work["is_international"].to_numpy(dtype=float),
                "time_since_prev_tx_log": time_since_prev_log,
                "tx_velocity_1h": vel_1h,
                "tx_velocity_24h": vel_24h,
                "amount_sum_24h_log": amt_sum_24h_log,
                "is_new_device_for_account": is_new_device,
                "is_new_country_for_account": is_new_country,
                "is_impossible_travel": is_impossible_travel,
                "is_structuring_range": ((amounts >= 9000.0) & (amounts < 10000.0)).astype(float),
                "is_high_risk_country": work["country"].astype(str).isin(HIGH_RISK_COUNTRIES).astype(float).to_numpy(),
                "is_high_risk_category": work["merchant_category"].astype(str).isin(HIGH_RISK_CATEGORIES).astype(float).to_numpy(),
                "channel_idx": work["channel"].astype(str).map(lambda x: self.channel_vocab.get(x, 0)).to_numpy(dtype=float),
                "category_idx": work["merchant_category"].astype(str).map(lambda x: self.category_vocab.get(x, 0)).to_numpy(dtype=float),
                "country_idx": work["country"].astype(str).map(lambda x: self.country_vocab.get(x, 0)).to_numpy(dtype=float),
            }
        )
        return feat


def detect_suspicious_patterns(df: pd.DataFrame, features_df: pd.DataFrame) -> List[List[str]]:
    """Generate human-readable suspicious transaction pattern tags for each transaction."""
    tags_list: List[List[str]] = []
    vel_1h = features_df["tx_velocity_1h"].to_numpy()
    z_amt = features_df["amount_zscore_account"].to_numpy()
    new_dev = features_df["is_new_device_for_account"].to_numpy()
    imp_travel = features_df["is_impossible_travel"].to_numpy()
    structuring = features_df["is_structuring_range"].to_numpy()
    night = features_df["is_night_tx"].to_numpy()
    hr_country = features_df["is_high_risk_country"].to_numpy()
    hr_cat = features_df["is_high_risk_category"].to_numpy()
    shared_dev = features_df.get("shared_device_accounts", pd.Series(np.ones(len(df)))).to_numpy()
    shared_ip = features_df.get("shared_ip_accounts", pd.Series(np.ones(len(df)))).to_numpy()
    amounts = df["amount"].to_numpy()

    for i in range(len(df)):
        tags: List[str] = []
        if vel_1h[i] >= 3:
            tags.append("HIGH_VELOCITY_BURST")
        if imp_travel[i] > 0.5:
            tags.append("IMPOSSIBLE_TRAVEL")
        if structuring[i] > 0.5:
            tags.append("STRUCTURING_NEAR_10K")
        if new_dev[i] > 0.5 and (z_amt[i] >= 1.8 or amounts[i] >= 1500):
            tags.append("NEW_DEVICE_SPEND_SPIKE")
        elif z_amt[i] >= 2.5:
            tags.append("UNUSUAL_AMOUNT_DRIFT")
        if night[i] > 0.5 and hr_country[i] > 0.5:
            tags.append("ODD_HOUR_HIGH_RISK_GEO")
        if hr_cat[i] > 0.5 and amounts[i] >= 3000:
            tags.append("HIGH_RISK_CATEGORY_OUTFLOW")
        if shared_dev[i] >= 3 or shared_ip[i] >= 3:
            tags.append("SHARED_INFRASTRUCTURE_RING")
        tags_list.append(tags)
    return tags_list
