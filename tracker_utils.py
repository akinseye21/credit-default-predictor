"""
tracker_utils.py - helpers for the Streamlit experiment tracker.

Nothing in here imports Streamlit, so every function can be unit-tested or
reused in a notebook.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

MODEL_CLASSES = {
    "RandomForestClassifier": RandomForestClassifier,
    "GradientBoostingClassifier": GradientBoostingClassifier,
}
FAMILY_LABEL = {
    "RandomForestClassifier": "Random Forest",
    "GradientBoostingClassifier": "Gradient Boosting",
}
FAMILY_COLOR = {
    "RandomForestClassifier": "#2a9d8f",
    "GradientBoostingClassifier": "#e76f51",
}
METRIC_COLUMNS = [
    "val_accuracy", "val_f1", "val_roc_auc",
    "test_accuracy", "test_f1", "test_roc_auc",
    "train_roc_auc", "overfit_gap_auc", "fit_seconds",
]
APPLICANT_COLUMNS = [
    "person_age", "person_income", "person_home_ownership", "person_emp_length",
    "loan_intent", "loan_grade", "loan_amnt", "loan_int_rate",
    "loan_percent_income", "cb_person_default_on_file", "cb_person_cred_hist_length",
]


# --------------------------------------------------------------------------- #
# MLflow run table
# --------------------------------------------------------------------------- #
def _col(raw: pd.DataFrame, name: str, default=np.nan) -> pd.Series:
    return raw[name] if name in raw.columns else pd.Series(default, index=raw.index)


def tidy_runs(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn the frame returned by mlflow.search_runs() into a clean run table.

    Output columns: run_id, run_name, model_family, run_type, start_time,
    the metrics (no prefix) and every logged hyperparameter as `param_<name>`.
    """
    if raw is None or raw.empty:
        return pd.DataFrame()

    if "status" in raw.columns:
        raw = raw[raw["status"] == "FINISHED"]

    out = pd.DataFrame(
        {
            "run_id": _col(raw, "run_id"),
            "run_name": _col(raw, "tags.mlflow.runName"),
            "model_family": _col(raw, "tags.model_family"),
            "run_type": _col(raw, "tags.run_type"),
            "start_time": pd.to_datetime(_col(raw, "start_time"), errors="coerce"),
        }
    )
    for c in raw.columns:
        if c.startswith("metrics."):
            out[c[len("metrics."):]] = pd.to_numeric(raw[c], errors="coerce")
        elif c.startswith("params."):
            out["param_" + c[len("params."):]] = raw[c]
    out["family_label"] = out["model_family"].map(FAMILY_LABEL).fillna(out["model_family"])
    return out.sort_values("start_time", ascending=False).reset_index(drop=True)


def best_run(runs: pd.DataFrame, metric: str = "val_roc_auc") -> pd.Series | None:
    """Best run by a VALIDATION metric (never select on test metrics)."""
    if runs.empty or metric not in runs.columns or runs[metric].isna().all():
        return None
    return runs.loc[runs[metric].idxmax()]


def numeric_param_columns(runs: pd.DataFrame) -> list[str]:
    """Hyperparameter columns that are numeric and actually vary between runs."""
    cols = []
    for c in runs.columns:
        if not c.startswith("param_"):
            continue
        values = pd.to_numeric(runs[c], errors="coerce")
        if values.notna().sum() >= 2 and values.nunique() > 1:
            cols.append(c)
    return cols


# --------------------------------------------------------------------------- #
# Rebuild a model from its logged parameters (reproducibility fallback)
# --------------------------------------------------------------------------- #
def parse_param(value):
    """MLflow stores every param as a string; convert back to a Python value."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    s = str(value).strip()
    if s == "None":
        return None
    if s in ("True", "False"):
        return s == "True"
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    try:
        return float(s)
    except ValueError:
        return s


def rebuild_model_from_row(row: pd.Series):
    """Create an UNFITTED model with exactly the hyperparameters of a logged run."""
    cls = MODEL_CLASSES[row["model_family"]]
    model = cls()
    valid = model.get_params()
    params = {
        k[len("param_"):]: parse_param(v)
        for k, v in row.items()
        if k.startswith("param_") and k[len("param_"):] in valid and pd.notna(v)
    }
    return model.set_params(**params)


# --------------------------------------------------------------------------- #
# Applicant input -> raw dataframe row (the pipeline expects raw columns)
# --------------------------------------------------------------------------- #
def applicant_frame(**v) -> pd.DataFrame:
    """One raw applicant record. Use None / np.nan for unknown values."""
    row = {c: v.get(c, np.nan) for c in APPLICANT_COLUMNS}
    return pd.DataFrame([row], columns=APPLICANT_COLUMNS)


# --------------------------------------------------------------------------- #
# Figures (matplotlib Figure objects; Streamlit renders them with st.pyplot)
# --------------------------------------------------------------------------- #
def roc_figure(curves: dict[str, tuple[np.ndarray, np.ndarray]]) -> Figure:
    """curves: {label: (y_true, y_proba)}"""
    fig = Figure(figsize=(5, 4.2))
    ax = fig.subplots()
    for label, (y, p) in curves.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, label=f"{label} (AUC {roc_auc_score(y, p):.3f})", lw=2)
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def confusion_figure(y, pred, title: str = "Confusion matrix") -> Figure:
    cm = confusion_matrix(y, pred)
    fig = Figure(figsize=(4.2, 4.2))
    ax = fig.subplots()
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black", fontsize=12)
    ax.set_xticks([0, 1], ["No default", "Default"])
    ax.set_yticks([0, 1], ["No default", "Default"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def importance_figure(feature_names, importances, top: int = 10) -> Figure:
    imp = (
        pd.Series(importances, index=feature_names)
        .sort_values(ascending=False)
        .head(top)
        .iloc[::-1]
    )
    fig = Figure(figsize=(5.5, 4.2))
    ax = fig.subplots()
    ax.barh(imp.index, imp.values, color="#457b9d")
    ax.set_title(f"Top {len(imp)} feature importances")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return fig


def comparison_figure(runs: pd.DataFrame) -> Figure:
    """Validation AUC / F1 / accuracy for every run, best run on top."""
    order = runs.sort_values("val_roc_auc", ascending=True)
    fig = Figure(figsize=(13, max(3.5, 0.42 * len(order) + 1.5)))
    axes = fig.subplots(1, 3, sharey=True)
    colors = order["model_family"].map(FAMILY_COLOR).fillna("#888888")
    for ax, (col, title) in zip(
        axes,
        [("val_roc_auc", "Validation AUC-ROC"), ("val_f1", "Validation F1"),
         ("val_accuracy", "Validation accuracy")],
    ):
        vals = order[col]
        ax.barh(order["run_name"].astype(str), vals, color=colors)
        lo = max(0.0, vals.min() - 0.03)
        hi = min(1.0, vals.max() + 0.01)
        ax.set_xlim(lo, hi if hi > lo else lo + 0.05)
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.3)
        for y_pos, v in enumerate(vals):
            ax.text(v, y_pos, f" {v:.3f}", va="center", fontsize=8)
    fig.tight_layout()
    return fig


def param_scatter_figure(runs: pd.DataFrame, param_col: str, metric: str) -> Figure:
    fig = Figure(figsize=(6, 4.2))
    ax = fig.subplots()
    x_all = pd.to_numeric(runs[param_col], errors="coerce")
    for fam, grp in runs.groupby("model_family"):
        x = x_all.loc[grp.index]
        ok = x.notna() & grp[metric].notna()
        ax.scatter(x[ok], grp.loc[ok, metric], s=70, alpha=0.85,
                   color=FAMILY_COLOR.get(fam, "#888888"),
                   label=FAMILY_LABEL.get(fam, fam))
    ax.set_xlabel(param_col.replace("param_", ""))
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} vs {param_col.replace('param_', '')}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig
