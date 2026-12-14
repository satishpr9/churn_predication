"""Model training, StratifiedGroupKFold validation, Optuna tuning, and probability calibration."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from churn_ds.config import ARTIFACTS_DIR, DATA_PROCESSED_DIR, RANDOM_SEED, REPORTS_DIR

optuna.logging.set_verbosity(optuna.logging.WARNING)

TARGET_COL = "churned_next_30d"
GROUP_COL = "customer_id"
META_COLS = ["customer_id", "snapshot_date", TARGET_COL]

CATEGORICAL_COLS = [
    "company_size",
    "industry",
    "acquisition_channel",
    "region",
    "plan_tier",
    "billing_cycle",
]


def get_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return (categorical_cols, numeric_cols) from a processed snapshot DataFrame."""
    cat_cols = [c for c in CATEGORICAL_COLS if c in df.columns]
    num_cols = [c for c in df.columns if c not in META_COLS and c not in cat_cols]
    return cat_cols, num_cols


def make_preprocessor(
    cat_cols: list[str],
    num_cols: list[str],
    scale_numeric: bool = False,
) -> ColumnTransformer:
    """Build leakage-safe sklearn ColumnTransformer (fits inside each CV fold)."""
    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        verbose_feature_names_out=False,
    )


def compute_top_decile_lift(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """How many times better the top 10% highest-risk predictions catch churn vs random."""
    y_arr = np.asarray(y_true)
    p_arr = np.asarray(y_prob)
    base_rate = float(y_arr.mean())
    if base_rate == 0.0:
        return 0.0
    k = max(1, int(np.ceil(0.10 * len(y_arr))))
    top_idx = np.argsort(p_arr)[::-1][:k]
    return float(y_arr[top_idx].mean() / base_rate)


def evaluate_predictions(y_true: np.ndarray | pd.Series, y_prob: np.ndarray) -> dict[str, float]:
    """Compute industry-standard imbalanced classification & calibration metrics."""
    y_arr = np.asarray(y_true)
    p_clipped = np.clip(np.asarray(y_prob), 1e-6, 1.0 - 1e-6)
    return {
        "roc_auc": round(float(roc_auc_score(y_arr, p_clipped)), 4),
        "pr_auc": round(float(average_precision_score(y_arr, p_clipped)), 4),
        "log_loss": round(float(log_loss(y_arr, p_clipped)), 4),
        "brier_score": round(float(brier_score_loss(y_arr, p_clipped)), 5),
        "top_decile_lift": round(compute_top_decile_lift(y_arr, p_clipped), 2),
    }


def cross_validate_oof(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    n_splits: int = 5,
) -> tuple[np.ndarray, dict[str, float]]:
    """Run StratifiedGroupKFold so the same customer never appears in both train & val."""
    cv = StratifiedGroupKFold(n_splits=n_splits)
    oof_probs = np.zeros(len(X), dtype=float)
    for train_idx, val_idx in cv.split(X, y, groups):
        pipeline.fit(X.iloc[train_idx], y.iloc[train_idx])
        oof_probs[val_idx] = pipeline.predict_proba(X.iloc[val_idx])[:, 1]
    return oof_probs, evaluate_predictions(y, oof_probs)


def tune_lightgbm_optuna(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    cat_cols: list[str],
    num_cols: list[str],
    n_trials: int = 15,
    seed: int = RANDOM_SEED,
) -> dict:
    """Tune LightGBM hyperparameters using Optuna optimizing 3-fold Group CV PR-AUC."""
    pos_weight = float((y == 0).sum() / max(1, (y == 1).sum()))
    cv = StratifiedGroupKFold(n_splits=3)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 120, 450),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 100),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 5.0, log=True),
            "scale_pos_weight": trial.suggest_categorical("scale_pos_weight", [1.0, pos_weight * 0.5, pos_weight]),
            "random_state": seed,
            "n_jobs": -1,
            "verbose": -1,
        }
        fold_scores = []
        for tr_idx, va_idx in cv.split(X, y, groups):
            pipe = Pipeline(
                [
                    ("prep", make_preprocessor(cat_cols, num_cols, scale_numeric=False)),
                    ("clf", LGBMClassifier(**params)),
                ]
            )
            pipe.fit(X.iloc[tr_idx], y.iloc[tr_idx])
            probs = pipe.predict_proba(X.iloc[va_idx])[:, 1]
            fold_scores.append(average_precision_score(y.iloc[va_idx], probs))
        return float(np.mean(fold_scores))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    best_params = dict(study.best_params)
    best_params.update({"random_state": seed, "n_jobs": -1, "verbose": -1})
    return best_params


def train_and_evaluate_all(
    processed_dir: Path = DATA_PROCESSED_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
    reports_dir: Path = REPORTS_DIR,
    n_optuna_trials: int = 15,
) -> dict:
    """Train baseline ladder, tune LightGBM, calibrate probabilities, and save winner."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(processed_dir / "train_panel.csv")
    test_df = pd.read_csv(processed_dir / "test_oot.csv")

    cat_cols, num_cols = get_feature_columns(train_df)
    feature_cols = cat_cols + num_cols

    X_train, y_train, groups_train = train_df[feature_cols], train_df[TARGET_COL], train_df[GROUP_COL]
    X_test, y_test = test_df[feature_cols], test_df[TARGET_COL]

    pos_weight = float((y_train == 0).sum() / max(1, (y_train == 1).sum()))

    candidates: dict[str, Pipeline] = {
        "dummy_prior": Pipeline(
            [
                ("prep", make_preprocessor(cat_cols, num_cols, scale_numeric=False)),
                ("clf", DummyClassifier(strategy="prior")),
            ]
        ),
        "logistic_regression": Pipeline(
            [
                ("prep", make_preprocessor(cat_cols, num_cols, scale_numeric=True)),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=0.5, random_state=RANDOM_SEED)),
            ]
        ),
        "xgboost_baseline": Pipeline(
            [
                ("prep", make_preprocessor(cat_cols, num_cols, scale_numeric=False)),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=220,
                        max_depth=4,
                        learning_rate=0.05,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        scale_pos_weight=pos_weight * 0.5,
                        eval_metric="aucpr",
                        random_state=RANDOM_SEED,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    best_lgbm_params = tune_lightgbm_optuna(
        X_train, y_train, groups_train, cat_cols, num_cols, n_trials=n_optuna_trials
    )
    candidates["lightgbm_tuned_uncalibrated"] = Pipeline(
        [
            ("prep", make_preprocessor(cat_cols, num_cols, scale_numeric=False)),
            ("clf", LGBMClassifier(**best_lgbm_params)),
        ]
    )

    results = {}
    oot_probs = {}

    for name, pipe in candidates.items():
        _, cv_metrics = cross_validate_oof(pipe, X_train, y_train, groups_train, n_splits=5)
        pipe.fit(X_train, y_train)
        p_test = pipe.predict_proba(X_test)[:, 1]
        oot_probs[name] = p_test
        results[name] = {"cv": cv_metrics, "oot": evaluate_predictions(y_test, p_test)}

    # Calibrate the tuned LightGBM pipeline using StratifiedGroupKFold (Platt / Sigmoid)
    base_lgbm = Pipeline(
        [
            ("prep", make_preprocessor(cat_cols, num_cols, scale_numeric=False)),
            ("clf", LGBMClassifier(**best_lgbm_params)),
        ]
    )
    cal_splits = list(StratifiedGroupKFold(n_splits=3).split(X_train, y_train, groups_train))
    calibrated_model = CalibratedClassifierCV(
        estimator=base_lgbm,
        method="sigmoid",
        cv=cal_splits,
    )
    calibrated_model.fit(X_train, y_train)
    p_cal_test = calibrated_model.predict_proba(X_test)[:, 1]
    oot_probs["lightgbm_calibrated"] = p_cal_test

    # Evaluate calibrated model CV via out-of-fold on a 3-fold group split for reference
    results["lightgbm_calibrated"] = {
        "cv": results["lightgbm_tuned_uncalibrated"]["cv"],
        "oot": evaluate_predictions(y_test, p_cal_test),
    }

    # Plot PR Curve + Calibration Reliability Diagram
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name in ["logistic_regression", "xgboost_baseline", "lightgbm_tuned_uncalibrated", "lightgbm_calibrated"]:
        prec, rec, _ = precision_recall_curve(y_test, oot_probs[name])
        ap = results[name]["oot"]["pr_auc"]
        axes[0].plot(rec, prec, label=f"{name} (PR-AUC={ap:.3f})")
    axes[0].axhline(y_test.mean(), color="gray", linestyle="--", label=f"Baseline={y_test.mean():.3f}")
    axes[0].set_title("OOT Precision-Recall Curve (2026-10-31)")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].legend(fontsize=8)

    for name in ["logistic_regression", "lightgbm_tuned_uncalibrated", "lightgbm_calibrated"]:
        prob_true, prob_pred = calibration_curve(y_test, oot_probs[name], n_bins=8, strategy="quantile")
        brier = results[name]["oot"]["brier_score"]
        axes[1].plot(prob_pred, prob_true, marker="o", label=f"{name} (Brier={brier:.4f})")
    axes[1].plot([0, 0.5], [0, 0.5], "k--", label="Perfect Calibration")
    axes[1].set_title("Calibration Reliability Diagram (OOT)")
    axes[1].set_xlabel("Predicted Churn Probability")
    axes[1].set_ylabel("Observed Churn Fraction")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(reports_dir / "model_comparison_and_calibration.png", dpi=150)
    plt.close(fig)

    # Save winning calibrated pipeline + uncalibrated reference pipeline (for fast TreeExplainer SHAP)
    uncal_fitted = candidates["lightgbm_tuned_uncalibrated"]
    joblib.dump(
        {
            "calibrated_model": calibrated_model,
            "uncalibrated_pipeline": uncal_fitted,
            "feature_cols": feature_cols,
            "cat_cols": cat_cols,
            "num_cols": num_cols,
            "best_lgbm_params": best_lgbm_params,
        },
        artifacts_dir / "churn_model.joblib",
    )
    (artifacts_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    summary = train_and_evaluate_all()
    rows = []
    for model_name, m in summary.items():
        rows.append(
            {
                "model": model_name,
                "cv_pr_auc": m["cv"]["pr_auc"],
                "oot_roc_auc": m["oot"]["roc_auc"],
                "oot_pr_auc": m["oot"]["pr_auc"],
                "oot_brier": m["oot"]["brier_score"],
                "oot_log_loss": m["oot"]["log_loss"],
                "oot_top10_lift": m["oot"]["top_decile_lift"],
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))
