"""Leakage-free temporal feature engineering and multi-snapshot panel builder.

Key industry principles enforced here:
1. Deterministic raw cleaning shared across training and inference.
2. Strict point-in-time filtering (<= snapshot_date) to eliminate target leakage.
3. Rolling multi-snapshot panel for training + untouched future OOT snapshot for testing.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from churn_ds.config import DATA_PROCESSED_DIR, DATA_RAW_DIR, TemporalSplitConfig

NA_VALUES = ["", "NULL", "None", "nan", "NaN"]

# Monthly training snapshots whose 30-day label windows end on or before 2026-09-30,
# leaving a clean gap before the 2026-10-31 Out-of-Time (OOT) test snapshot.
DEFAULT_TRAIN_SNAPSHOTS = (
    "2026-03-31",
    "2026-04-30",
    "2026-05-31",
    "2026-06-30",
    "2026-07-31",
    "2026-08-31",
)


def load_and_clean_raw_tables(
    raw_dir: Path = DATA_RAW_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load all 4 raw CSV tables and apply deterministic cleaning rules."""
    customers = pd.read_csv(
        raw_dir / "customers.csv",
        parse_dates=["signup_date"],
        keep_default_na=False,
        na_values=NA_VALUES,
    )
    subscriptions = pd.read_csv(
        raw_dir / "subscriptions.csv",
        parse_dates=["billing_date", "churn_date"],
    )
    usage = pd.read_csv(raw_dir / "usage_events.csv", parse_dates=["activity_date"])
    tickets = pd.read_csv(raw_dir / "support_tickets.csv", parse_dates=["created_date"])

    # Clean customers
    customers_clean = customers.drop_duplicates(subset=["customer_id"], keep="first").copy()
    customers_clean["company_size"] = customers_clean["company_size"].str.strip().fillna("Unknown")
    customers_clean["industry"] = customers_clean["industry"].fillna("Unknown")
    customers_clean["csm_assigned"] = customers_clean["csm_assigned"].astype(int)

    # Clean subscriptions (negative MRR glitches -> tier median)
    subs_clean = subscriptions.copy()
    subs_clean.loc[subs_clean["mrr_usd"] < 0, "mrr_usd"] = np.nan
    tier_medians = subs_clean.groupby("plan_tier")["mrr_usd"].transform("median")
    subs_clean["mrr_usd"] = subs_clean["mrr_usd"].fillna(tier_medians)

    # Clean usage (sensor out-of-bounds cap)
    usage_clean = usage.copy()
    usage_clean["key_feature_adoption_pct"] = usage_clean["key_feature_adoption_pct"].clip(0.0, 100.0)

    tickets_clean = tickets.copy()
    return customers_clean, subs_clean, usage_clean, tickets_clean


def build_snapshot_features(
    customers: pd.DataFrame,
    subscriptions: pd.DataFrame,
    usage: pd.DataFrame,
    tickets: pd.DataFrame,
    snapshot_date: str | pd.Timestamp,
    horizon_days: int = 30,
    include_target: bool = True,
) -> pd.DataFrame:
    """Build 1 row per active customer as of snapshot_date with zero future leakage."""
    snap = pd.Timestamp(snapshot_date)
    horizon_end = snap + pd.Timedelta(days=horizon_days)

    # 1. Determine active cohort as of snapshot_date
    cust_churn = subscriptions.groupby("customer_id", as_index=False)["churn_date"].max()
    cohort = customers.merge(cust_churn, on="customer_id", how="left")
    active_mask = (cohort["signup_date"] <= snap) & (
        cohort["churn_date"].isna() | (cohort["churn_date"] > snap)
    )
    df = cohort.loc[active_mask].copy()
    df["snapshot_date"] = snap
    df["tenure_days"] = (snap - df["signup_date"]).dt.days.astype(float)

    if include_target:
        df["churned_next_30d"] = (
            df["churn_date"].notna() & (df["churn_date"] <= horizon_end)
        ).astype(int)

    # 2. Strictly filter all historical tables to <= snapshot_date (ANTI-LEAKAGE GUARD)
    subs_hist = subscriptions[subscriptions["billing_date"] <= snap].sort_values("billing_date")
    usage_hist = usage[usage["activity_date"] <= snap]
    tkt_hist = tickets[tickets["created_date"] <= snap]

    # 3. Billing & subscription features
    latest_sub = subs_hist.groupby("customer_id", as_index=False).last()[
        ["customer_id", "plan_tier", "billing_cycle", "mrr_usd", "discount_pct"]
    ]
    df = df.merge(latest_sub, on="customer_id", how="left")

    subs_flags = subs_hist.assign(
        is_failed=(subs_hist["payment_status"] == "failed").astype(int),
        is_retried=(subs_hist["payment_status"] == "retried_paid").astype(int),
        in_30d=(subs_hist["billing_date"] > snap - pd.Timedelta(days=30)).astype(int),
        in_90d=(subs_hist["billing_date"] > snap - pd.Timedelta(days=90)).astype(int),
    )
    subs_flags["failed_30d"] = subs_flags["is_failed"] * subs_flags["in_30d"]
    subs_flags["failed_90d"] = subs_flags["is_failed"] * subs_flags["in_90d"]
    subs_flags["retried_90d"] = subs_flags["is_retried"] * subs_flags["in_90d"]

    billing_agg = subs_flags.groupby("customer_id", as_index=False).agg(
        total_invoices_count=("invoice_id", "count"),
        failed_payments_30d=("failed_30d", "sum"),
        failed_payments_90d=("failed_90d", "sum"),
        retried_payments_90d=("retried_90d", "sum"),
        invoices_90d=("in_90d", "sum"),
    )
    billing_agg["failed_payment_rate_90d"] = billing_agg["failed_payments_90d"] / billing_agg["invoices_90d"].clip(lower=1)

    last_fail = (
        subs_hist[subs_hist["payment_status"] == "failed"]
        .groupby("customer_id", as_index=False)["billing_date"]
        .max()
        .rename(columns={"billing_date": "last_fail_date"})
    )
    df = df.merge(billing_agg.drop(columns=["invoices_90d"]), on="customer_id", how="left")
    df = df.merge(last_fail, on="customer_id", how="left")
    df["days_since_last_failed_payment"] = (snap - df["last_fail_date"]).dt.days.fillna(999.0)
    df = df.drop(columns=["last_fail_date"])

    # 4. Product telemetry & usage velocity features
    u_14d = (
        usage_hist[usage_hist["activity_date"] > snap - pd.Timedelta(days=14)]
        .groupby("customer_id", as_index=False)
        .agg(
            active_users_14d_mean=("active_users", "mean"),
            sessions_14d_mean=("sessions_count", "mean"),
            adoption_14d_mean=("key_feature_adoption_pct", "mean"),
        )
    )
    u_prev30 = (
        usage_hist[
            (usage_hist["activity_date"] <= snap - pd.Timedelta(days=14))
            & (usage_hist["activity_date"] > snap - pd.Timedelta(days=45))
        ]
        .groupby("customer_id", as_index=False)
        .agg(
            active_users_prev30_mean=("active_users", "mean"),
            sessions_prev30_mean=("sessions_count", "mean"),
            adoption_prev30_mean=("key_feature_adoption_pct", "mean"),
        )
    )
    u_30d = (
        usage_hist[usage_hist["activity_date"] > snap - pd.Timedelta(days=30)]
        .groupby("customer_id", as_index=False)
        .agg(
            active_users_30d_mean=("active_users", "mean"),
            sessions_30d_mean=("sessions_count", "mean"),
            api_calls_30d_mean=("api_calls", "mean"),
            adoption_30d_mean=("key_feature_adoption_pct", "mean"),
            latency_30d_mean=("avg_latency_ms", "mean"),
        )
    )
    u_90d = (
        usage_hist[usage_hist["activity_date"] > snap - pd.Timedelta(days=90)]
        .groupby("customer_id", as_index=False)
        .agg(
            sessions_90d_mean=("sessions_count", "mean"),
            last_activity_date=("activity_date", "max"),
        )
    )

    for sub_df in (u_14d, u_prev30, u_30d, u_90d):
        df = df.merge(sub_df, on="customer_id", how="left")

    df["days_since_last_activity"] = (snap - df["last_activity_date"]).dt.days.fillna(90.0)
    df = df.drop(columns=["last_activity_date"])

    # Velocity ratios (smoothed with +1.0 to avoid zero division)
    df["usage_velocity_ratio"] = (df["sessions_14d_mean"].fillna(0.0) + 1.0) / (
        df["sessions_prev30_mean"].fillna(0.0) + 1.0
    )
    df["active_users_velocity_ratio"] = (df["active_users_14d_mean"].fillna(0.0) + 1.0) / (
        df["active_users_prev30_mean"].fillna(0.0) + 1.0
    )
    df["adoption_trend"] = df["adoption_14d_mean"] - df["adoption_prev30_mean"]
    df["api_calls_30d_log_mean"] = np.log1p(df["api_calls_30d_mean"].clip(lower=0.0))

    # Drop intermediate baseline helper columns not needed directly, or keep clean set
    df = df.drop(columns=["api_calls_30d_mean", "active_users_prev30_mean", "adoption_14d_mean", "adoption_prev30_mean"])

    # 5. Support ticket & informative missingness features
    tkt_30d = tkt_hist[tkt_hist["created_date"] > snap - pd.Timedelta(days=30)].copy()
    tkt_30d["is_urgent_outage"] = ((tkt_30d["priority"] == "urgent") | (tkt_30d["category"] == "outage")).astype(int)
    tkt_30d_agg = tkt_30d.groupby("customer_id", as_index=False).agg(
        tickets_30d_count=("ticket_id", "count"),
        urgent_or_outage_tickets_30d=("is_urgent_outage", "sum"),
    )

    tkt_90d = tkt_hist[tkt_hist["created_date"] > snap - pd.Timedelta(days=90)].copy()
    tkt_90d["is_billing"] = (tkt_90d["category"] == "billing").astype(int)
    tkt_90d["is_open"] = tkt_90d["resolution_hours"].isna().astype(int)
    tkt_90d_agg = tkt_90d.groupby("customer_id", as_index=False).agg(
        tickets_90d_count=("ticket_id", "count"),
        billing_tickets_90d=("is_billing", "sum"),
        open_unresolved_tickets_90d=("is_open", "sum"),
        avg_resolution_hours_90d=("resolution_hours", "mean"),
        mean_csat_90d=("csat_score", "mean"),
        csat_responses_90d=("csat_score", "count"),
    )
    tkt_90d_agg["has_csat_response_90d"] = (tkt_90d_agg["csat_responses_90d"] > 0).astype(int)
    tkt_90d_agg = tkt_90d_agg.drop(columns=["csat_responses_90d"])

    df = df.merge(tkt_30d_agg, on="customer_id", how="left")
    df = df.merge(tkt_90d_agg, on="customer_id", how="left")

    count_cols = [
        "failed_payments_30d",
        "failed_payments_90d",
        "retried_payments_90d",
        "tickets_30d_count",
        "urgent_or_outage_tickets_30d",
        "tickets_90d_count",
        "billing_tickets_90d",
        "open_unresolved_tickets_90d",
        "has_csat_response_90d",
    ]
    for col in count_cols:
        df[col] = df[col].fillna(0).astype(int)

    # 6. Domain interaction features
    df["mrr_per_active_user"] = df["mrr_usd"] / df["active_users_30d_mean"].fillna(1.0).clip(lower=1.0)
    df["is_monthly_no_csm"] = ((df["billing_cycle"] == "monthly") & (df["csm_assigned"] == 0)).astype(int)

    # Remove raw date columns so models never accidentally consume raw timestamps
    drop_dates = [c for c in ["signup_date", "churn_date"] if c in df.columns]
    df = df.drop(columns=drop_dates)

    return df


def build_and_save_datasets(
    train_snapshots: tuple[str, ...] = DEFAULT_TRAIN_SNAPSHOTS,
    test_snapshot: str = TemporalSplitConfig().test_snapshot_date,
    output_dir: Path = DATA_PROCESSED_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate rolling-snapshot training panel and untouched Out-of-Time test dataset."""
    output_dir.mkdir(parents=True, exist_ok=True)
    customers, subs, usage, tickets = load_and_clean_raw_tables()

    train_frames = [
        build_snapshot_features(customers, subs, usage, tickets, snap_date, include_target=True)
        for snap_date in train_snapshots
    ]
    train_panel = pd.concat(train_frames, ignore_index=True)
    test_oot = build_snapshot_features(customers, subs, usage, tickets, test_snapshot, include_target=True)

    train_panel.to_csv(output_dir / "train_panel.csv", index=False)
    test_oot.to_csv(output_dir / "test_oot.csv", index=False)
    return train_panel, test_oot


if __name__ == "__main__":
    train_df, test_df = build_and_save_datasets()
    print(f"train_panel -> {len(train_df):,d} rows x {train_df.shape[1]} cols | positives={train_df['churned_next_30d'].sum()} ({train_df['churned_next_30d'].mean()*100:.2f}%)")
    print(f"test_oot    -> {len(test_df):,d} rows x {test_df.shape[1]} cols | positives={test_df['churned_next_30d'].sum()} ({test_df['churned_next_30d'].mean()*100:.2f}%)")
