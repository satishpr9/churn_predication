"""Generate a realistic, messy multi-table B2B SaaS dataset for churn modeling.

Simulates four relational warehouse tables:
1. customers.csv       - CRM customer attributes (with duplicates & dirty strings)
2. subscriptions.csv   - Billing history, MRR, failed payments, and churn dates
3. usage_events.csv    - Weekly product telemetry (with skewed counts & anomalies)
4. support_tickets.csv - Support interactions, resolution SLA, and missing CSAT
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from churn_ds.config import DATA_RAW_DIR, RANDOM_SEED


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))


def generate_saas_dataset(
    n_customers: int = 5000,
    output_dir: Path = DATA_RAW_DIR,
    seed: int = RANDOM_SEED,
) -> dict[str, Path]:
    """Create raw multi-table CSVs that mirror real-world SaaS warehouse extracts."""
    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Observation end date (warehouse extract date)
    extract_end = pd.Timestamp("2026-12-01")
    signup_start = pd.Timestamp("2025-01-01")
    signup_end = pd.Timestamp("2026-09-25")

    # 1. Generate Customers
    customer_ids = [f"CUST_{i:05d}" for i in range(1, n_customers + 1)]
    total_signup_days = (signup_end - signup_start).days
    signup_offsets = rng.integers(0, total_signup_days + 1, size=n_customers)
    signup_dates = pd.to_datetime(signup_start) + pd.to_timedelta(signup_offsets, unit="D")

    # Introduce subtle acquisition shift for later cohorts (realistic covariate shift)
    is_recent_cohort = signup_dates >= pd.Timestamp("2026-05-01")

    company_sizes = rng.choice(
        ["1-10", "11-50", "51-200", "201+"],
        size=n_customers,
        p=[0.42, 0.33, 0.17, 0.08],
    )
    industries = rng.choice(
        ["Fintech", "Healthcare", "E-commerce", "EdTech", "Logistics", "Media"],
        size=n_customers,
        p=[0.22, 0.15, 0.25, 0.14, 0.12, 0.12],
    )
    channels = np.where(
        is_recent_cohort,
        rng.choice(
            ["Organic", "Paid_Search", "Partner", "Outbound_Sales"],
            size=n_customers,
            p=[0.24, 0.44, 0.16, 0.16],
        ),
        rng.choice(
            ["Organic", "Paid_Search", "Partner", "Outbound_Sales"],
            size=n_customers,
            p=[0.32, 0.30, 0.18, 0.20],
        ),
    )
    regions = rng.choice(["NA", "EMEA", "APAC", "LATAM"], size=n_customers, p=[0.45, 0.28, 0.18, 0.09])

    # Latent customer engagement & health score (drives usage, tickets, and churn)
    tier_probs = {
        "1-10": [0.72, 0.25, 0.03],
        "11-50": [0.35, 0.50, 0.15],
        "51-200": [0.12, 0.48, 0.40],
        "201+": [0.05, 0.25, 0.70],
    }
    plan_tiers = np.array(
        [rng.choice(["Starter", "Growth", "Enterprise"], p=tier_probs[s]) for s in company_sizes]
    )
    billing_cycles = np.array(
        [
            rng.choice(["monthly", "annual"], p=[0.82, 0.18] if t == "Starter" else ([0.62, 0.38] if t == "Growth" else [0.30, 0.70]))
            for t in plan_tiers
        ]
    )
    csm_assigned = (plan_tiers == "Enterprise") | ((plan_tiers == "Growth") & (rng.random(n_customers) < 0.35))

    # Latent health & sticky factor
    base_health = (
        0.5 * (plan_tiers == "Enterprise").astype(float)
        + 0.25 * (plan_tiers == "Growth").astype(float)
        + 0.35 * (billing_cycles == "annual").astype(float)
        + 0.2 * (channels == "Organic").astype(float)
        - 0.25 * (channels == "Paid_Search").astype(float)
        + rng.normal(0, 0.55, size=n_customers)
    )

    # Determine whether/when customer experiences a health decline ("pre-churn decay")
    # Some customers never churn; others start declining at some month before cancelling
    churn_propensity = _sigmoid(-1.35 - 1.25 * base_health - 0.55 * csm_assigned.astype(float))
    will_ever_churn = rng.random(n_customers) < churn_propensity

    churn_dates = pd.Series([pd.NaT] * n_customers, dtype="datetime64[ns]")
    for i in range(n_customers):
        if will_ever_churn[i]:
            min_tenure = 35 if billing_cycles[i] == "monthly" else 120
            max_days = (extract_end - signup_dates[i]).days
            if max_days > min_tenure:
                # Monthly users can churn any month; annual tend to churn near renewal or abruptly
                churn_offset = int(rng.integers(min_tenure, max_days + 1))
                churn_dates.iloc[i] = signup_dates[i] + pd.Timedelta(days=churn_offset)

    # 2. Generate Subscriptions / Billing Invoices + Usage + Support Tickets
    tier_price = {"Starter": 49.0, "Growth": 149.0, "Enterprise": 499.0}
    sub_rows = []
    usage_rows = []
    ticket_rows = []

    ticket_counter = 1
    invoice_counter = 1

    for i, cid in enumerate(customer_ids):
        s_date = signup_dates[i]
        c_date = churn_dates.iloc[i]
        active_until = c_date if pd.notna(c_date) else extract_end
        tier = plan_tiers[i]
        cycle = billing_cycles[i]
        discount = int(rng.choice([0, 10, 20, 30], p=[0.65, 0.18, 0.12, 0.05]))
        base_mrr = tier_price[tier] * (1.0 - discount / 100.0)
        if cycle == "annual":
            base_mrr *= 0.85

        # Billing invoices every 30 days up to active_until
        b_date = s_date
        prev_failed = False
        while b_date <= active_until:
            days_to_churn = (c_date - b_date).days if pd.notna(c_date) else 9999
            fail_prob = 0.03 + (0.18 if days_to_churn <= 45 else 0.0) + (0.10 if prev_failed else 0.0)
            p_status = rng.choice(
                ["paid", "failed", "retried_paid"],
                p=[max(0.0, 1.0 - fail_prob), fail_prob * 0.65, fail_prob * 0.35],
            )
            prev_failed = p_status == "failed"

            sub_rows.append(
                {
                    "invoice_id": f"INV_{invoice_counter:07d}",
                    "customer_id": cid,
                    "billing_date": b_date.strftime("%Y-%m-%d"),
                    "plan_tier": tier,
                    "billing_cycle": cycle,
                    "mrr_usd": round(base_mrr * rng.uniform(0.96, 1.05), 2),
                    "discount_pct": discount,
                    "payment_status": p_status,
                    "churn_date": c_date.strftime("%Y-%m-%d") if pd.notna(c_date) else None,
                }
            )
            invoice_counter += 1
            b_date += pd.Timedelta(days=30)

        # Weekly usage snapshots from signup to active_until
        u_date = s_date + pd.Timedelta(days=3)
        base_seats = {"Starter": 3, "Growth": 12, "Enterprise": 45}[tier]
        base_sessions = {"Starter": 14, "Growth": 42, "Enterprise": 115}[tier]
        base_adoption = np.clip(48 + 18 * base_health[i] + rng.normal(0, 12), 10, 96)

        while u_date <= active_until:
            days_to_churn = (c_date - u_date).days if pd.notna(c_date) else 9999
            # Realistic pre-churn decay over the final 45 days before cancellation
            if days_to_churn <= 45:
                decay = np.clip(0.22 + 0.78 * (days_to_churn / 45.0), 0.15, 1.0)
            else:
                decay = 1.0

            active_users = max(1, int(rng.poisson(max(1.0, base_seats * decay * (1.0 + 0.15 * base_health[i])))))
            sessions = max(0, int(rng.poisson(max(0.5, base_sessions * decay))))
            api_calls = int(rng.lognormal(mean=np.log(max(5.0, sessions * 14 * decay)), sigma=0.55))
            adoption = float(np.clip(base_adoption * (0.75 + 0.25 * decay) + rng.normal(0, 4.0), 2.0, 100.0))
            latency_ms = float(np.clip(rng.normal(145 + (60 if days_to_churn <= 30 else 0), 28), 45, 900))

            usage_rows.append(
                {
                    "customer_id": cid,
                    "activity_date": u_date.strftime("%Y-%m-%d"),
                    "active_users": active_users,
                    "sessions_count": sessions,
                    "api_calls": api_calls,
                    "key_feature_adoption_pct": round(adoption, 2),
                    "avg_latency_ms": round(latency_ms, 1),
                }
            )
            u_date += pd.Timedelta(days=7)

        # Support tickets (Poisson driven by inverse health & pre-churn friction)
        tenure_weeks = max(1, (active_until - s_date).days // 7)
        expected_tickets = max(0.3, tenure_weeks * (0.045 - 0.015 * np.tanh(base_health[i])))
        if pd.notna(c_date):
            expected_tickets += 1.6
        n_tickets = int(rng.poisson(expected_tickets))

        for _ in range(n_tickets):
            span_days = max(1, (active_until - s_date).days)
            # Bias some tickets closer to churn date if customer churned
            if pd.notna(c_date) and rng.random() < 0.55:
                t_offset = max(0, span_days - int(rng.integers(1, min(span_days, 45) + 1)))
            else:
                t_offset = int(rng.integers(0, span_days + 1))
            t_date = s_date + pd.Timedelta(days=t_offset)
            days_to_churn = (c_date - t_date).days if pd.notna(c_date) else 9999

            if days_to_churn <= 35:
                cat = rng.choice(["billing", "bug", "onboarding", "feature_request", "outage"], p=[0.28, 0.30, 0.07, 0.07, 0.28])
                prio = rng.choice(["low", "medium", "high", "urgent"], p=[0.10, 0.25, 0.35, 0.30])
                res_hours = float(np.clip(rng.lognormal(mean=3.3, sigma=0.7), 1.0, 240.0))
                csat = int(rng.choice([1, 2, 3, 4, 5], p=[0.28, 0.30, 0.24, 0.12, 0.06]))
            else:
                cat = rng.choice(["billing", "bug", "onboarding", "feature_request", "outage"], p=[0.18, 0.25, 0.22, 0.27, 0.08])
                prio = rng.choice(["low", "medium", "high", "urgent"], p=[0.35, 0.42, 0.18, 0.05])
                res_hours = float(np.clip(rng.lognormal(mean=2.2, sigma=0.65), 0.5, 120.0))
                csat = int(rng.choice([1, 2, 3, 4, 5], p=[0.05, 0.08, 0.20, 0.37, 0.30]))

            ticket_rows.append(
                {
                    "ticket_id": f"TKT_{ticket_counter:07d}",
                    "customer_id": cid,
                    "created_date": t_date.strftime("%Y-%m-%d"),
                    "category": cat,
                    "priority": prio,
                    "resolution_hours": round(res_hours, 1),
                    "csat_score": csat,
                }
            )
            ticket_counter += 1

    customers_df = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "signup_date": signup_dates.strftime("%Y-%m-%d"),
            "company_size": company_sizes,
            "industry": industries,
            "acquisition_channel": channels,
            "region": regions,
            "csm_assigned": csm_assigned,
        }
    )
    subscriptions_df = pd.DataFrame(sub_rows)
    usage_df = pd.DataFrame(usage_rows)
    tickets_df = pd.DataFrame(ticket_rows)

    # 3. Inject Realistic Messy Data Issues (what real companies actually face!)
    # (a) Missing values & whitespace/casing inconsistencies in customers
    miss_size = rng.random(len(customers_df)) < 0.03
    customers_df.loc[miss_size, "company_size"] = None
    dirty_ws = rng.random(len(customers_df)) < 0.04
    customers_df.loc[dirty_ws & customers_df["company_size"].notna(), "company_size"] = (
        " " + customers_df.loc[dirty_ws & customers_df["company_size"].notna(), "company_size"] + " "
    )
    customers_df.loc[rng.random(len(customers_df)) < 0.025, "industry"] = None

    # (b) Duplicate rows in CRM extract (~0.5%)
    dup_sample = customers_df.sample(n=max(10, int(0.005 * len(customers_df))), random_state=seed)
    customers_df = pd.concat([customers_df, dup_sample], ignore_index=True)

    # (c) Corrupted MRR outliers & missing values in subscriptions
    bad_mrr_idx = subscriptions_df.sample(frac=0.002, random_state=seed).index
    subscriptions_df.loc[bad_mrr_idx[: len(bad_mrr_idx) // 2], "mrr_usd"] = -99.0
    subscriptions_df.loc[bad_mrr_idx[len(bad_mrr_idx) // 2 :], "mrr_usd"] = np.nan

    # (d) Out-of-bounds telemetry anomaly in usage_events
    bad_usage_idx = usage_df.sample(frac=0.0015, random_state=seed).index
    usage_df.loc[bad_usage_idx, "key_feature_adoption_pct"] = 145.0

    # (e) Missing CSAT (~45% survey non-response) & unresolved open tickets
    tickets_df.loc[rng.random(len(tickets_df)) < 0.45, "csat_score"] = np.nan
    tickets_df.loc[rng.random(len(tickets_df)) < 0.04, "resolution_hours"] = np.nan

    paths = {
        "customers": output_dir / "customers.csv",
        "subscriptions": output_dir / "subscriptions.csv",
        "usage_events": output_dir / "usage_events.csv",
        "support_tickets": output_dir / "support_tickets.csv",
    }
    customers_df.to_csv(paths["customers"], index=False)
    subscriptions_df.to_csv(paths["subscriptions"], index=False)
    usage_df.to_csv(paths["usage_events"], index=False)
    tickets_df.to_csv(paths["support_tickets"], index=False)

    return paths


if __name__ == "__main__":
    out = generate_saas_dataset()
    for name, path in out.items():
        df = pd.read_csv(path)
        print(f"{name:16s} -> {len(df):7,d} rows x {df.shape[1]} cols ({path})")
