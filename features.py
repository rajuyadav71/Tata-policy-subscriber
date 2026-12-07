"""Shared feature building for Part B and copilot.py (Part D)."""
import numpy as np
import pandas as pd

ASOF = pd.Timestamp("2026-03-31")
WINDOW_START = pd.Timestamp("2025-10-01")   # six monthly cycles, Oct 2025 .. Mar 2026
NUM = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr", "hours_watched_per_week",
       "hd_hours_per_week", "sports_hours_per_week", "channels_watched", "support_calls_90d",
       "n_success_6m", "n_failed_6m", "recency_days"]
CAT = ["city", "plan_id", "payment_mode", "auto_renew"]
FEATURES = NUM + CAT
LEAK_CAT, LEAK_NUM = "closure_request_logged", "next_cycle_recharge_inr"


def recharge_features(rech: pd.DataFrame) -> pd.DataFrame:
    """Per-subscriber n_success_6m, n_failed_6m, recency_days from clean recharges as of 2026-03-31."""
    r = rech.copy()
    r["recharge_date"] = pd.to_datetime(r["recharge_date"])
    r = r[(r.recharge_date >= WINDOW_START) & (r.recharge_date <= ASOF)]
    ok, bad = r[r.status == "success"], r[r.status == "failed"]
    out = pd.DataFrame({"n_success_6m": ok.groupby("subscriber_id").size(),
                        "n_failed_6m": bad.groupby("subscriber_id").size(),
                        "recency_days": (ASOF - ok.groupby("subscriber_id").recharge_date.max()).dt.days})
    return out


def build_features(subs: pd.DataFrame, rech: pd.DataFrame) -> pd.DataFrame:
    """Join the three recharge features to subscribers. No recharge rows -> counts 0; recency stays missing."""
    f = recharge_features(rech)
    df = subs.merge(f, left_on="subscriber_id", right_index=True, how="left")
    df[["n_success_6m", "n_failed_6m"]] = df[["n_success_6m", "n_failed_6m"]].fillna(0).astype(int)
    return df
