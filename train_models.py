#!/usr/bin/env python3
"""
train_models.py - Train Random Forest and Gradient Boosting models on the
credit-risk data and log EVERY run to MLflow.

For each run it records:
  * hyperparameters      (all model params + split/seed settings)
  * metrics              Accuracy, F1, AUC-ROC on train / validation / test
  * artifacts            fitted model, feature importances (CSV)
  * tags                 model family, baseline vs. tuned

Model selection should use the VALIDATION metrics (val_*). The test metrics
(test_*) are logged for the final report, but do not tune against them.

This file is both a CLI and a small library: the Streamlit app (app.py)
imports make_splits() and train_and_log() so that runs started from the app
are identical to runs started from the command line.

Setup
-----
    pip install mlflow scikit-learn pandas numpy matplotlib joblib

Run (pipeline.py must sit in the same folder)
---------------------------------------------
    python train_models.py --input credit_risk_dataset.csv
    mlflow ui --backend-store-uri sqlite:///mlflow.db      # then open http://127.0.0.1:5000

Outputs
-------
    mlflow.db / mlruns/        MLflow tracking store (the dashboard reads this)
    results/run_summary.csv    one row per run, sorted by validation AUC
    results/run_comparison.png bar chart comparing all runs
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.exceptions import MlflowException
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from pipeline import run_pipeline  # Project 1: raw CSV -> model-ready arrays

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("train")

SEED = 42


def normalise_uri(uri: str) -> str:
    """SQLAlchemy/MLflow need 'postgresql://'; some hosts hand out 'postgres://'."""
    return "postgresql://" + uri[len("postgres://"):] if uri.startswith("postgres://") else uri


# Deployment is configured through environment variables; local defaults are unchanged.
#   MLFLOW_TRACKING_URI   sqlite:///mlflow.db (default) | sqlite:////var/data/mlflow.db | postgresql://...
#   MLFLOW_ARTIFACT_ROOT  where models/importances are stored (default: ./mlruns)
DEFAULT_TRACKING_URI = normalise_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
ARTIFACT_ROOT = os.environ.get("MLFLOW_ARTIFACT_ROOT")
DEFAULT_EXPERIMENT = "credit-default-rf-vs-gb"

# --------------------------------------------------------------------------- #
# Experiment definitions: (run name, model class, hyperparameters, tag)
# 2 baselines (library defaults) + 10 tuned variants = 12 runs
# --------------------------------------------------------------------------- #
RF, GB = RandomForestClassifier, GradientBoostingClassifier

EXPERIMENTS = [
    # ---- Random Forest ----
    ("rf_baseline", RF, dict(n_estimators=100), "baseline"),
    ("rf_depth10", RF, dict(n_estimators=200, max_depth=10), "tuned"),
    ("rf_depth15_leaf5", RF, dict(n_estimators=300, max_depth=15, min_samples_leaf=5), "tuned"),
    (
        "rf_balanced",
        RF,
        dict(n_estimators=300, max_depth=15, min_samples_leaf=5, class_weight="balanced_subsample"),
        "tuned",
    ),
    (
        "rf_log2_features",
        RF,
        dict(n_estimators=300, min_samples_leaf=3, max_features="log2"),
        "tuned",
    ),
    ("rf_large_depth20", RF, dict(n_estimators=500, max_depth=20, min_samples_leaf=2), "tuned"),
    # ---- Gradient Boosting ----
    ("gb_baseline", GB, dict(), "baseline"),
    ("gb_lr005_n300", GB, dict(learning_rate=0.05, n_estimators=300, max_depth=3), "tuned"),
    ("gb_depth5", GB, dict(learning_rate=0.1, n_estimators=150, max_depth=5), "tuned"),
    (
        "gb_subsample",
        GB,
        dict(learning_rate=0.05, n_estimators=300, max_depth=4, subsample=0.8),
        "tuned",
    ),
    (
        "gb_depth6_regularised",
        GB,
        dict(
            learning_rate=0.05,
            n_estimators=200,
            max_depth=6,
            min_samples_leaf=20,
            subsample=0.8,
        ),
        "tuned",
    ),
    ("gb_shallow_depth2", GB, dict(learning_rate=0.1, n_estimators=100, max_depth=2), "tuned"),
]


# --------------------------------------------------------------------------- #
# Reusable building blocks
# --------------------------------------------------------------------------- #
def evaluate(model, X, y) -> dict[str, float]:
    """Accuracy, F1 (threshold 0.5) and AUC-ROC (from probabilities)."""
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    return {
        "accuracy": accuracy_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, proba),
    }


def make_splits(input_csv, artifacts_dir=None, seed: int = SEED) -> dict:
    """Raw CSV -> train / validation / test arrays (via the Project 1 pipeline).

    The pipeline already holds out a test set. A validation set is carved from
    the training portion so hyperparameters can be compared without touching
    the test data. Everything is seeded, so repeated calls give identical splits.
    """
    X_train_full, X_test, y_train_full, y_test, feature_names = run_pipeline(
        input_csv, output_dir=artifacts_dir
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.2, random_state=seed, stratify=y_train_full
    )
    return {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
        "feature_names": feature_names,
    }


def setup_mlflow(tracking_uri: str = DEFAULT_TRACKING_URI, experiment: str = DEFAULT_EXPERIMENT) -> None:
    mlflow.set_tracking_uri(normalise_uri(tracking_uri))
    if ARTIFACT_ROOT and mlflow.get_experiment_by_name(experiment) is None:
        # An experiment's artifact location is fixed when it is created
        mlflow.create_experiment(experiment, artifact_location=ARTIFACT_ROOT)
    mlflow.set_experiment(experiment)


def build_model(model_cls, params: dict, seed: int = SEED):
    model = model_cls(random_state=seed, **params)
    if "n_jobs" in model.get_params():
        model.set_params(n_jobs=-1)
    return model


def _trusted_types(model) -> list[str]:
    """Types that skops flags as untrusted inside a model WE JUST TRAINED.

    Recent MLflow versions save sklearn models with the `skops` format, which
    refuses types such as sklearn.tree._tree.Tree unless they are declared
    trusted. That check protects against loading files from strangers; here the
    model was created by this very process, so declaring its types is safe.
    """
    try:
        from skops.io import dumps, get_untrusted_types

        return sorted(get_untrusted_types(data=dumps(model)))
    except Exception:
        return ["sklearn.tree._tree.Tree"]


def log_sklearn_model(model) -> None:
    """Log the fitted model, coping with differences between MLflow versions."""
    trusted = _trusted_types(model)
    attempts = [
        dict(name="model", skops_trusted_types=trusted),          # MLflow with skops format
        dict(name="model"),                                       # MLflow 3.x without skops
        dict(artifact_path="model"),                              # MLflow 2.x
    ]
    last_error = None
    for kwargs in attempts:
        try:
            mlflow.sklearn.log_model(model, **kwargs)
            return
        except TypeError as exc:  # this MLflow version does not know that argument
            last_error = exc
        except MlflowException as exc:  # skops still unhappy -> use cloudpickle instead
            log.warning("skops format refused the model (%s); falling back to cloudpickle", exc)
            mlflow.sklearn.log_model(model, name="model", serialization_format="cloudpickle")
            return
    raise last_error


def train_and_log(
    run_name: str,
    model_cls,
    params: dict,
    tag: str,
    data: dict,
    output_dir: str | Path = "results",
    seed: int = SEED,
):
    """Fit one model and log its params, metrics, tags and artifacts to MLflow.

    Returns (fitted_model, metrics_dict). Call setup_mlflow() first.
    """
    model = build_model(model_cls, params, seed)
    X_train, y_train = data["X_train"], data["y_train"]

    with mlflow.start_run(run_name=run_name):
        mlflow.set_tags({"model_family": model_cls.__name__, "run_type": tag})

        # Log the model's COMPLETE parameter set (not just the ones we changed),
        # so every run is fully reproducible even if library defaults change.
        mlflow.log_params(model.get_params())
        mlflow.log_params(
            {
                "seed": seed,
                "n_train": len(X_train),
                "n_val": len(data["X_val"]),
                "n_test": len(data["X_test"]),
                "n_features": len(data["feature_names"]),
            }
        )

        start = time.time()
        model.fit(X_train, y_train)
        fit_seconds = time.time() - start

        metrics = {"fit_seconds": fit_seconds}
        for split in ("train", "val", "test"):
            scores = evaluate(model, data[f"X_{split}"], data[f"y_{split}"])
            for name, value in scores.items():
                metrics[f"{split}_{name}"] = value
        metrics["overfit_gap_auc"] = metrics["train_roc_auc"] - metrics["val_roc_auc"]
        mlflow.log_metrics(metrics)

        # Artifacts: feature importances + the fitted model itself
        imp = pd.DataFrame(
            {"feature": data["feature_names"], "importance": model.feature_importances_}
        ).sort_values("importance", ascending=False)
        safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", run_name)
        imp_path = Path(output_dir) / "feature_importances" / f"{safe_name}.csv"
        imp_path.parent.mkdir(parents=True, exist_ok=True)
        imp.to_csv(imp_path, index=False)
        mlflow.log_artifact(str(imp_path), artifact_path="feature_importances")
        log_sklearn_model(model)

    log.info(
        "%-24s val_auc=%.4f  val_f1=%.4f  test_auc=%.4f  (%.1fs)",
        run_name, metrics["val_roc_auc"], metrics["val_f1"],
        metrics["test_roc_auc"], fit_seconds,
    )
    return model, metrics


def save_summary(rows: list[dict], output_dir: str | Path) -> pd.DataFrame:
    """Write run_summary.csv and run_comparison.png (backup to the MLflow UI)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows).sort_values("val_roc_auc", ascending=False)
    summary.to_csv(out / "run_summary.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), sharey=True)
    order = summary.iloc[::-1]  # best run at top of the horizontal bars
    colors = order["model"].map({"RandomForestClassifier": "#2a9d8f", "GradientBoostingClassifier": "#e76f51"})
    for ax, (col, title) in zip(
        axes,
        [("val_roc_auc", "Validation AUC-ROC"), ("val_f1", "Validation F1"), ("val_accuracy", "Validation Accuracy")],
    ):
        ax.barh(order["run"], order[col], color=colors)
        lo = max(0.0, order[col].min() - 0.03)
        ax.set_xlim(lo, min(1.0, order[col].max() + 0.01))
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.3)
        for y_pos, v in enumerate(order[col]):
            ax.text(v, y_pos, f" {v:.3f}", va="center", fontsize=8)
    axes[0].legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color="#2a9d8f", label="Random Forest"),
            plt.Rectangle((0, 0), 1, 1, color="#e76f51", label="Gradient Boosting"),
        ],
        loc="lower right",
    )
    fig.suptitle(f"{len(summary)} training runs compared (validation set)")
    fig.tight_layout()
    fig.savefig(out / "run_comparison.png", dpi=150)
    plt.close(fig)
    return summary


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description="Train RF/GB models and log runs to MLflow")
    parser.add_argument("--input", required=True, help="Path to raw credit_risk_dataset.csv")
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--tracking-uri", default=DEFAULT_TRACKING_URI)
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    data = make_splits(args.input)
    log.info(
        "Split sizes -> train: %d | validation: %d | test: %d",
        len(data["X_train"]), len(data["X_val"]), len(data["X_test"]),
    )

    setup_mlflow(args.tracking_uri, args.experiment)

    rows = []
    for run_name, model_cls, params, tag in EXPERIMENTS:
        _, metrics = train_and_log(run_name, model_cls, params, tag, data, args.output_dir)
        rows.append({"run": run_name, "model": model_cls.__name__, "type": tag, **metrics})

    summary = save_summary(rows, args.output_dir)
    best = summary.iloc[0]
    log.info("Best run by validation AUC: %s (val_auc=%.4f, test_auc=%.4f)",
             best["run"], best["val_roc_auc"], best["test_roc_auc"])
    log.info("Saved %s and %s", Path(args.output_dir) / "run_summary.csv",
             Path(args.output_dir) / "run_comparison.png")
    log.info("View the dashboard: mlflow ui --backend-store-uri %s", args.tracking_uri)


if __name__ == "__main__":
    main()
