"""Business ROI threshold optimization, SHAP explainability, and PSI drift monitoring."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from churn_ds.config import ARTIFACTS_DIR, BusinessROIConfig, DATA_PROCESSED_DIR, REPORTS_DIR
from churn_ds.train import TARGET_COL


def compute_roi_curve(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    roi_cfg: BusinessROIConfig = BusinessROIConfig(),
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Evaluate precision, recall, targeting volume, and net profit ($) across thresholds."""
    if thresholds is None:
        thresholds = np.round(np.linspace(0.02, 0.85, 84), 2)

    y_arr = np.asarray(y_true)
    p_arr = np.asarray(y_prob)
    expected_save_value = roi_cfg.avg_saved_ltv * roi_cfg.save_rate_if_targeted

    rows = []
    for thr in thresholds:
        targeted = p_arr >= thr
        n_targeted = int(targeted.sum())
        tp = int(((y_arr == 1) & targeted).sum())
        fp = int(((y_arr == 0) & targeted).sum())
        total_pos = int((y_arr == 1).sum())

        gross_saved = tp * expected_save_value
        total_cost = n_targeted * roi_cfg.retention_offer_cost
        net_profit = gross_saved - total_cost

        precision = tp / n_targeted if n_targeted > 0 else 0.0
        recall = tp / total_pos if total_pos > 0 else 0.0

        rows.append(
            {
                "threshold": float(thr),
                "n_targeted": n_targeted,
                "pct_targeted": round(100.0 * n_targeted / len(y_arr), 2),
                "tp_caught": tp,
                "fp_wasted": fp,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "gross_saved_usd": round(gross_saved, 2),
                "campaign_cost_usd": round(total_cost, 2),
                "net_profit_usd": round(net_profit, 2),
            }
        )
    return pd.DataFrame(rows)


def compute_psi(
    expected: np.ndarray | pd.Series,
    actual: np.ndarray | pd.Series,
    bins: int = 10,
) -> float:
    """Compute Population Stability Index (PSI) between baseline and production arrays.

    Rules of thumb:
      PSI < 0.10  -> Stable
      0.10..0.25  -> Moderate shift (monitor)
      PSI >= 0.25 -> Significant drift (investigate/retrain)
    """
    exp_arr = pd.Series(expected).dropna().to_numpy(dtype=float)
    act_arr = pd.Series(actual).dropna().to_numpy(dtype=float)
    if len(exp_arr) == 0 or len(act_arr) == 0:
        return 0.0

    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(exp_arr, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp_arr, bins=edges)
    act_counts, _ = np.histogram(act_arr, bins=edges)

    eps = 1e-4
    exp_pct = np.clip(exp_counts / max(1, exp_counts.sum()), eps, None)
    act_pct = np.clip(act_counts / max(1, act_counts.sum()), eps, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def get_top_shap_drivers(
    uncalibrated_pipeline,
    X_rows: pd.DataFrame,
    top_k: int = 3,
) -> list[list[dict[str, float | str]]]:
    """Return top-k SHAP feature contributions for each row in X_rows."""
    prep = uncalibrated_pipeline.named_steps["prep"]
    clf = uncalibrated_pipeline.named_steps["clf"]
    X_trans = prep.transform(X_rows)
    feat_names = prep.get_feature_names_out()

    explainer = shap.TreeExplainer(clf)
    shap_vals = explainer.shap_values(X_trans)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]

    explanations = []
    for i in range(len(X_rows)):
        row_shap = shap_vals[i]
        top_idx = np.argsort(np.abs(row_shap))[::-1][:top_k]
        drivers = [
            {
                "feature": str(feat_names[j]),
                "shap_impact": round(float(row_shap[j]), 4),
                "direction": "increases_risk" if row_shap[j] > 0 else "decreases_risk",
            }
            for j in top_idx
        ]
        explanations.append(drivers)
    return explanations


def run_business_and_explainability_analysis(
    processed_dir: Path = DATA_PROCESSED_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
    reports_dir: Path = REPORTS_DIR,
    roi_cfg: BusinessROIConfig = BusinessROIConfig(),
) -> dict:
    """Compute ROI optimal threshold, global SHAP summary, and PSI drift report."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(processed_dir / "train_panel.csv")
    test_df = pd.read_csv(processed_dir / "test_oot.csv")
    bundle = joblib.load(artifacts_dir / "churn_model.joblib")

    feature_cols = bundle["feature_cols"]
    cal_model = bundle["calibrated_model"]
    uncal_pipe = bundle["uncalibrated_pipeline"]

    X_train = train_df[feature_cols]
    X_test = test_df[feature_cols]
    y_test = test_df[TARGET_COL]

    train_probs = cal_model.predict_proba(X_train)[:, 1]
    test_probs = cal_model.predict_proba(X_test)[:, 1]

    # 1. Business ROI Curve
    roi_df = compute_roi_curve(y_test, test_probs, roi_cfg=roi_cfg)
    best_row = roi_df.loc[roi_df["net_profit_usd"].idxmax()].to_dict()
    naive_row = roi_df.loc[(roi_df["threshold"] - 0.50).abs().idxmin()].to_dict()
    break_even_prob = roi_cfg.retention_offer_cost / (roi_cfg.avg_saved_ltv * roi_cfg.save_rate_if_targeted)

    # Save threshold config for API serving
    threshold_cfg = {
        "optimal_threshold": float(best_row["threshold"]),
        "theoretical_breakeven": round(float(break_even_prob), 4),
        "best_oot_net_profit_usd": float(best_row["net_profit_usd"]),
        "naive_050_net_profit_usd": float(naive_row["net_profit_usd"]),
        "roi_assumptions": {
            "retention_offer_cost": roi_cfg.retention_offer_cost,
            "avg_saved_ltv": roi_cfg.avg_saved_ltv,
            "save_rate_if_targeted": roi_cfg.save_rate_if_targeted,
        },
    }
    (artifacts_dir / "threshold_config.json").write_text(json.dumps(threshold_cfg, indent=2), encoding="utf-8")

    # 2. Global SHAP Importance on OOT test
    prep = uncal_pipe.named_steps["prep"]
    clf = uncal_pipe.named_steps["clf"]
    X_test_trans = prep.transform(X_test)
    feat_names = prep.get_feature_names_out()
    explainer = shap.TreeExplainer(clf)
    shap_vals = explainer.shap_values(X_test_trans)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]

    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    shap_df = (
        pd.DataFrame({"feature": feat_names, "mean_abs_shap": mean_abs_shap})
        .sort_values("mean_abs_shap", ascending=False)
        .head(15)
    )

    # 3. PSI Drift Check (Train Panel vs OOT Production Snapshot)
    drift_features = [
        "tenure_days",
        "mrr_usd",
        "usage_velocity_ratio",
        "sessions_14d_mean",
        "failed_payments_30d",
        "tickets_30d_count",
    ]
    drift_rows = [
        {"feature": col, "psi": round(compute_psi(X_train[col], X_test[col]), 4)}
        for col in drift_features
    ]
    drift_rows.append({"feature": "predicted_churn_prob", "psi": round(compute_psi(train_probs, test_probs), 4)})
    drift_df = pd.DataFrame(drift_rows).sort_values("psi", ascending=False)

    # 4. Plots
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(roi_df["threshold"], roi_df["net_profit_usd"], linewidth=2, color="teal")
    axes[0].axvline(best_row["threshold"], color="green", linestyle="--", label=f"Optimal={best_row['threshold']:.2f} (${best_row['net_profit_usd']:,.0f})")
    axes[0].axvline(0.50, color="red", linestyle=":", label=f"Naive 0.50 (${naive_row['net_profit_usd']:,.0f})")
    axes[0].set_title("Expected Net Retention Profit vs. Probability Threshold")
    axes[0].set_xlabel("Decision Threshold (Target if P(churn) >= threshold)")
    axes[0].set_ylabel("Net Profit (USD)")
    axes[0].legend()

    axes[1].barh(drift_df["feature"][::-1], drift_df["psi"][::-1], color="steelblue")
    axes[1].axvline(0.10, color="orange", linestyle="--", label="Moderate Drift (0.10)")
    axes[1].axvline(0.25, color="red", linestyle="--", label="Alert Drift (0.25)")
    axes[1].set_title("Population Stability Index (Train vs. OOT 2026-10-31)")
    axes[1].set_xlabel("PSI")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(reports_dir / "roi_and_drift.png", dpi=150)
    plt.close(fig)

    fig2, ax2 = plt.subplots(figsize=(9, 6))
    ax2.barh(shap_df["feature"][::-1], shap_df["mean_abs_shap"][::-1], color="darkorchid")
    ax2.set_title("Top 15 Global Churn Drivers (Mean |SHAP Value| on OOT)")
    ax2.set_xlabel("Mean |SHAP impact on log-odds|")
    plt.tight_layout()
    plt.savefig(reports_dir / "shap_summary.png", dpi=150)
    plt.close(fig2)

    return {
        "threshold_config": threshold_cfg,
        "best_roi_row": best_row,
        "naive_050_row": naive_row,
        "top_shap": shap_df.head(10).to_dict(orient="records"),
        "drift": drift_df.to_dict(orient="records"),
    }


if __name__ == "__main__":
    res = run_business_and_explainability_analysis()
    print("=== ROI Threshold Optimization ===")
    print("Theoretical break-even P* :", res["threshold_config"]["theoretical_breakeven"])
    print("Optimal OOT Threshold     :", res["best_roi_row"])
    print("Naive 0.50 Threshold      :", res["naive_050_row"])
    print("\n=== Top 10 Global SHAP Drivers ===")
    print(pd.DataFrame(res["top_shap"]).to_string(index=False))
    print("\n=== PSI Drift Report (Train vs OOT) ===")
    print(pd.DataFrame(res["drift"]).to_string(index=False))
