"""
app.py - Streamlit app that shows how the credit-default models are trained,
tracked and compared.

Tabs
----
  1. Data & pipeline    what the raw data looks like and what the Project 1
                        pipeline turns it into
  2. Train a model      pick Random Forest / Gradient Boosting, set the
                        hyperparameters, train and LOG THE RUN TO MLFLOW
  3. Experiment tracker every run ever logged: params, Accuracy / F1 / AUC-ROC,
                        comparison charts, hyperparameter explorer, run inspector
  4. Predict            score a new applicant with any logged run

Run (pipeline.py, train_models.py, tracker_utils.py and the CSV in one folder)
-----------------------------------------------------------------------------
    pip install -r requirements.txt
    streamlit run app.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier

from tracker_utils import (
    FAMILY_LABEL, METRIC_COLUMNS, applicant_frame, best_run, comparison_figure,
    confusion_figure, importance_figure, numeric_param_columns, param_scatter_figure,
    rebuild_model_from_row, roc_figure, tidy_runs,
)
from train_models import (
    DEFAULT_EXPERIMENT, DEFAULT_TRACKING_URI, EXPERIMENTS, evaluate, make_splits,
    setup_mlflow, train_and_log,
)

ARTIFACT_DIR = Path("processed")
DEFAULT_CSV = "credit_risk_dataset.csv"

st.set_page_config(page_title="Credit Default Models + MLflow", page_icon="📊", layout="wide")


# --------------------------------------------------------------------------- #
# Cached loaders
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def load_raw(csv_path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(csv_path)


@st.cache_resource(show_spinner="Running the preprocessing pipeline...")
def load_data(csv_path: str, mtime: float) -> dict:
    """Run the Project 1 pipeline once and keep the arrays + fitted preprocessor."""
    data = make_splits(csv_path, artifacts_dir=ARTIFACT_DIR)
    data["preprocessor"] = joblib.load(ARTIFACT_DIR / "preprocessor.joblib")
    data["report"] = json.loads((ARTIFACT_DIR / "pipeline_report.json").read_text())
    return data


def fetch_runs(tracking_uri: str, experiment: str) -> pd.DataFrame:
    """All finished runs of the experiment as a tidy table (empty if none yet)."""
    try:
        mlflow.set_tracking_uri(tracking_uri)
        exp = mlflow.get_experiment_by_name(experiment)
        if exp is None:
            return pd.DataFrame()
        raw = mlflow.search_runs(experiment_ids=[exp.experiment_id])
        return tidy_runs(raw)
    except Exception as exc:  # unreachable store, corrupt db, ...
        st.error(f"Could not read MLflow runs from `{tracking_uri}`: {exc}")
        return pd.DataFrame()


@st.cache_resource(show_spinner="Loading the model for this run...")
def load_run_model(run_id: str, tracking_uri: str, _row: pd.Series, _data: dict):
    """Load the fitted model from MLflow; if that fails, rebuild it from the
    logged hyperparameters and refit on the same (seeded) training split."""
    mlflow.set_tracking_uri(tracking_uri)
    try:
        return mlflow.sklearn.load_model(f"runs:/{run_id}/model"), "loaded from MLflow artifacts"
    except Exception:
        model = rebuild_model_from_row(_row)
        model.fit(_data["X_train"], _data["y_train"])
        return model, "rebuilt from the logged hyperparameters and refit (same seed and split)"


# --------------------------------------------------------------------------- #
# Sidebar: data + tracking configuration
# --------------------------------------------------------------------------- #
st.sidebar.title("⚙️ Setup")
csv_path = st.sidebar.text_input("Raw CSV path", DEFAULT_CSV)
uploaded = st.sidebar.file_uploader("...or upload the CSV", type="csv")
if uploaded is not None:
    csv_path = "uploaded_data.csv"
    Path(csv_path).write_bytes(uploaded.getvalue())

# On a deployed (public) app the tracking store is fixed by the MLFLOW_TRACKING_URI variable
tracking_uri = st.sidebar.text_input(
    "MLflow tracking URI", DEFAULT_TRACKING_URI, disabled=bool(os.environ.get("MLFLOW_TRACKING_URI"))
)
experiment = st.sidebar.text_input("MLflow experiment", DEFAULT_EXPERIMENT)
st.sidebar.caption(
    "Open MLflow's own dashboard in a terminal with:\n\n"
    f"`mlflow ui --backend-store-uri {tracking_uri}`"
)

if not Path(csv_path).exists():
    st.title("📊 Credit default: models, tracked with MLflow")
    st.error(f"Could not find `{csv_path}`. Put the CSV next to app.py or upload it in the sidebar.")
    st.stop()

mtime = Path(csv_path).stat().st_mtime
raw_df = load_raw(csv_path, mtime)
data = load_data(csv_path, mtime)
feature_names = data["feature_names"]
setup_mlflow(tracking_uri, experiment)


@st.cache_resource(show_spinner="First start: training the two baseline models and logging them to MLflow...")
def seed_baselines(tracking_uri: str, experiment: str, _data: dict) -> bool:
    """Free hosts wipe the local MLflow store on every restart. When AUTO_SEED_BASELINES=1 and the
    experiment is empty, log the two baseline runs so the tracker is never blank (~10 seconds)."""
    if fetch_runs(tracking_uri, experiment).empty:
        for name, cls, prm, tag in EXPERIMENTS:
            if tag == "baseline":
                train_and_log(name, cls, prm, tag, _data)
    return True


if os.environ.get("AUTO_SEED_BASELINES") == "1":
    seed_baselines(tracking_uri, experiment, data)

st.title("📊 Credit default: models, tracked with MLflow")
st.caption(
    "Preprocessing pipeline → Random Forest & Gradient Boosting → every run logged to MLflow "
    "(hyperparameters, Accuracy, F1, AUC-ROC)."
)

tab_data, tab_train, tab_track, tab_predict = st.tabs(
    ["1 · Data & pipeline", "2 · Train a model", "3 · Experiment tracker", "4 · Predict"]
)


# =========================================================================== #
# TAB 1: data & pipeline
# =========================================================================== #
with tab_data:
    rep = data["report"]
    removed = rep.get("dropped_duplicates", 0) + rep.get("dropped_implausible_values", 0) \
        + rep.get("dropped_missing_target", 0)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Raw rows", f"{rep['rows_raw']:,}")
    c2.metric("Removed in cleaning", f"{removed:,}",
              help="Duplicate rows and impossible values such as age 144")
    c3.metric("Model-ready rows", f"{rep['rows_after_cleaning']:,}")
    c4.metric("Features after encoding", rep["n_features"])

    left, right = st.columns(2)
    with left:
        st.subheader("Raw data")
        st.dataframe(raw_df.head(8), hide_index=True)
        missing = raw_df.isna().sum()
        missing = missing[missing > 0]
        if len(missing):
            st.caption("Missing values per column (handled by median imputation + a missing flag)")
            st.bar_chart(missing)
    with right:
        st.subheader("Train / validation / test split")
        split_df = pd.DataFrame(
            {
                "split": ["train", "validation", "test"],
                "rows": [len(data["y_train"]), len(data["y_val"]), len(data["y_test"])],
                "default rate": [
                    f"{data['y_train'].mean():.1%}",
                    f"{data['y_val'].mean():.1%}",
                    f"{data['y_test'].mean():.1%}",
                ],
            }
        )
        st.dataframe(split_df, hide_index=True)
        st.caption(
            "Stratified splits keep the ~22% default rate identical everywhere. Models are compared on "
            "**validation**; the **test** set is only for the final report."
        )
        st.subheader("What the pipeline does")
        st.markdown(
            "- **Clean**: drop duplicates and impossible values (age > 100, 60+ years employed)\n"
            "- **Impute**: median for numbers (+ 0/1 *was-missing* flag), most frequent for categories\n"
            "- **Scale**: `log1p` for income and loan amount, then standardise all numbers\n"
            "- **Encode**: loan grade as ordered A→G, default flag as 0/1, the rest one-hot\n"
            "- All statistics are learned on the **training split only** (no leakage)"
        )

    st.subheader("Model-ready features (first 5 training rows)")
    st.dataframe(pd.DataFrame(data["X_train"][:5], columns=feature_names).round(3), hide_index=True)


# =========================================================================== #
# TAB 2: train a model
# =========================================================================== #
def hyperparameter_widgets(family: str, disabled: bool) -> dict:
    """Render the hyperparameter controls and return them as a params dict."""
    if family == "Random Forest":
        if disabled:
            st.caption("Baseline = library defaults with 100 trees (same as the `rf_baseline` experiment).")
            return {"n_estimators": 100}
        depth = st.slider("max_depth (0 = unlimited)", 0, 30, 10)
        max_features = st.selectbox("max_features", ["sqrt", "log2", "all"])
        class_weight = st.selectbox("class_weight", ["none", "balanced", "balanced_subsample"])
        return {
            "n_estimators": st.slider("n_estimators", 50, 600, 200, 50),
            "max_depth": None if depth == 0 else depth,
            "min_samples_leaf": st.slider("min_samples_leaf", 1, 30, 5),
            "max_features": None if max_features == "all" else max_features,
            "class_weight": None if class_weight == "none" else class_weight,
        }
    if disabled:
        st.caption("Baseline = all library defaults (same as the `gb_baseline` experiment).")
        return {}
    return {
        "learning_rate": st.select_slider("learning_rate", options=[0.01, 0.02, 0.05, 0.1, 0.2, 0.3], value=0.1),
        "n_estimators": st.slider("n_estimators", 50, 500, 150, 50),
        "max_depth": st.slider("max_depth", 1, 10, 3),
        "subsample": st.slider("subsample", 0.5, 1.0, 1.0, 0.05),
        "min_samples_leaf": st.slider("min_samples_leaf", 1, 50, 1),
    }


def show_run_result(result: dict) -> None:
    """Metrics table + ROC / confusion matrix / feature importances for one trained model."""
    model, metrics = result["model"], result["metrics"]
    st.success(f"Run **{result['run_name']}** trained and logged to MLflow "
               f"in {metrics['fit_seconds']:.1f}s.")

    table = pd.DataFrame(
        {
            split: [metrics[f"{s}_accuracy"], metrics[f"{s}_f1"], metrics[f"{s}_roc_auc"]]
            for split, s in [("Train", "train"), ("Validation", "val"), ("Test", "test")]
        },
        index=["Accuracy", "F1-score", "AUC-ROC"],
    ).T
    st.dataframe(table.style.format("{:.4f}"))
    gap = metrics["overfit_gap_auc"]
    if gap > 0.08:
        st.warning(f"Train AUC is {gap:.3f} higher than validation AUC: this model is overfitting. "
                   "Try a smaller max_depth or a larger min_samples_leaf.")
    else:
        st.info(f"Train-to-validation AUC gap is {gap:.3f}: no strong sign of overfitting.")

    p_val = model.predict_proba(data["X_val"])[:, 1]
    p_test = model.predict_proba(data["X_test"])[:, 1]
    a, b, c = st.columns(3)
    a.pyplot(roc_figure({"Validation": (data["y_val"], p_val), "Test": (data["y_test"], p_test)}))
    b.pyplot(confusion_figure(data["y_test"], (p_test >= 0.5).astype(int), "Test set @ threshold 0.5"))
    c.pyplot(importance_figure(feature_names, model.feature_importances_))


with tab_train:
    st.markdown(
        "Choose a model and its hyperparameters, then train. **Every run is written to MLflow** with its "
        "full parameter set, Accuracy / F1 / AUC-ROC on train, validation and test, and the fitted model."
    )
    left, right = st.columns([1, 2])
    with left:
        family = st.radio("Model family", ["Random Forest", "Gradient Boosting"], horizontal=True)
        use_defaults = st.checkbox("Baseline: use the library defaults", value=False)
        with st.form("train_form"):
            run_name = st.text_input("Run name", "rf_custom" if family == "Random Forest" else "gb_custom")
            params = hyperparameter_widgets(family, disabled=use_defaults)
            submitted = st.form_submit_button("Train & log to MLflow", type="primary")

    if submitted:
        cls = RandomForestClassifier if family == "Random Forest" else GradientBoostingClassifier
        with st.spinner(f"Training {family}..."):
            model, metrics = train_and_log(
                run_name, cls, params, "baseline" if use_defaults else "tuned", data
            )
        st.session_state["last_result"] = {"run_name": run_name, "model": model, "metrics": metrics}

    with right:
        if "last_result" in st.session_state:
            show_run_result(st.session_state["last_result"])
        else:
            st.info("No run yet. Set the hyperparameters on the left and press **Train & log to MLflow**.")

    with st.expander("Reproduce the full experiment grid (2 baselines + 10 tuned runs)"):
        st.caption("Runs every configuration defined in `train_models.py`. This can take a few minutes.")
        if st.button("Run all 12 experiments"):
            bar = st.progress(0.0)
            for i, (name, cls, prm, tag) in enumerate(EXPERIMENTS, start=1):
                bar.progress(i / len(EXPERIMENTS), text=f"{i}/{len(EXPERIMENTS)} · {name}")
                train_and_log(name, cls, prm, tag, data)
            st.success("All 12 runs logged. Open the **Experiment tracker** tab.")


# =========================================================================== #
# TAB 3: experiment tracker
# =========================================================================== #
with tab_track:
    runs = fetch_runs(tracking_uri, experiment)
    if runs.empty or "val_roc_auc" not in runs.columns:
        st.info(
            "No finished runs found for this experiment yet. Train one in the previous tab, or run "
            "`python train_models.py --input credit_risk_dataset.csv` in a terminal."
        )
    else:
        f1c, f2c, f3c = st.columns([2, 2, 1])
        fams = f1c.multiselect("Model family", sorted(runs["family_label"].dropna().unique()),
                               default=sorted(runs["family_label"].dropna().unique()))
        types = f2c.multiselect("Run type", sorted(runs["run_type"].dropna().unique()),
                                default=sorted(runs["run_type"].dropna().unique()))
        f3c.write("")
        f3c.button("🔄 Refresh")
        view = runs[runs["family_label"].isin(fams) & runs["run_type"].isin(types)].reset_index(drop=True)

        if view.empty:
            st.warning("No runs match the filters.")
        else:
            top = best_run(view, "val_roc_auc")
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Runs logged", len(view))
            k2.metric("Best run (validation AUC)", top["run_name"])
            k3.metric("Its validation AUC", f"{top['val_roc_auc']:.4f}")
            k4.metric("Its test AUC", f"{top['test_roc_auc']:.4f}",
                      help="Reported for the final result only. Never select a model on test metrics.")

            st.subheader("All runs")
            show_cols = ["run_name", "family_label", "run_type"] + [c for c in METRIC_COLUMNS if c in view.columns]
            st.dataframe(
                view.sort_values("val_roc_auc", ascending=False)[show_cols],
                hide_index=True,
                column_config={c: st.column_config.NumberColumn(format="%.4f") for c in METRIC_COLUMNS if c in view.columns},
            )
            st.download_button("Download run table (CSV)", view.to_csv(index=False).encode(),
                               "mlflow_runs.csv", "text/csv")

            st.subheader("Run comparison (validation set)")
            st.pyplot(comparison_figure(view))

            st.subheader("Hyperparameter explorer")
            num_params = numeric_param_columns(view)
            if not num_params:
                st.info("Need at least two runs with different numeric hyperparameters.")
            else:
                pc, mc = st.columns(2)
                param = pc.selectbox("Hyperparameter", num_params,
                                     format_func=lambda c: c.replace("param_", ""))
                metric = mc.selectbox("Metric", [m for m in METRIC_COLUMNS if m in view.columns])
                st.pyplot(param_scatter_figure(view, param, metric))

            st.subheader("Run inspector")
            chosen = st.selectbox("Run", view["run_name"].tolist())
            row = view[view["run_name"] == chosen].iloc[0]
            pcol, mcol = st.columns(2)
            with pcol:
                st.markdown("**Hyperparameters logged**")
                params_df = pd.DataFrame(
                    [(k[len("param_"):], v) for k, v in row.items() if k.startswith("param_") and pd.notna(v)],
                    columns=["parameter", "value"],
                )
                st.dataframe(params_df, hide_index=True)
            with mcol:
                st.markdown("**Metrics logged**")
                metrics_df = pd.DataFrame(
                    [(m, row[m]) for m in METRIC_COLUMNS if m in row.index and pd.notna(row[m])],
                    columns=["metric", "value"],
                )
                st.dataframe(metrics_df, hide_index=True,
                             column_config={"value": st.column_config.NumberColumn(format="%.4f")})
                st.caption(f"MLflow run id: `{row['run_id']}`")


# =========================================================================== #
# TAB 4: predict
# =========================================================================== #
with tab_predict:
    runs = fetch_runs(tracking_uri, experiment)
    if runs.empty or "val_roc_auc" not in runs.columns:
        st.info("Train at least one model first. Predictions use a model logged in MLflow.")
    else:
        top = best_run(runs, "val_roc_auc")
        names = runs["run_name"].tolist()
        chosen = st.selectbox("Model to use", names, index=names.index(top["run_name"]),
                              help="Defaults to the run with the best validation AUC.")
        threshold = st.slider("Decision threshold (flag as 'likely default' above this probability)",
                              0.05, 0.95, 0.50, 0.05)
        row = runs[runs["run_name"] == chosen].iloc[0]

        with st.form("applicant_form"):
            a, b, c = st.columns(3)
            age = a.number_input("Age", 18, 100, 30)
            income = a.number_input("Annual income", 1_000, 2_000_000, 60_000, 1_000)
            home = a.selectbox("Home ownership", ["RENT", "MORTGAGE", "OWN", "OTHER"])
            emp_known = b.checkbox("Employment length known", value=True)
            emp_len = b.slider("Employment length (years)", 0, 40, 5)
            intent = b.selectbox("Loan intent", ["EDUCATION", "MEDICAL", "VENTURE", "PERSONAL",
                                                 "DEBTCONSOLIDATION", "HOMEIMPROVEMENT"])
            grade = b.selectbox("Loan grade", list("ABCDEFG"), index=1)
            loan_amnt = c.number_input("Loan amount", 500, 35_000, 10_000, 500)
            rate_known = c.checkbox("Interest rate known", value=True)
            rate = c.slider("Interest rate (%)", 5.0, 25.0, 11.0, 0.1)
            prior_default = c.selectbox("Previous default on file", ["N", "Y"])
            cred_hist = c.slider("Credit history length (years)", 2, 30, 5)
            go = st.form_submit_button("Predict default risk", type="primary")

        if go:
            applicant = applicant_frame(
                person_age=age, person_income=income, person_home_ownership=home,
                person_emp_length=emp_len if emp_known else np.nan,
                loan_intent=intent, loan_grade=grade, loan_amnt=loan_amnt,
                loan_int_rate=rate if rate_known else np.nan,
                loan_percent_income=round(loan_amnt / income, 2),
                cb_person_default_on_file=prior_default,
                cb_person_cred_hist_length=cred_hist,
            )
            model, how = load_run_model(row["run_id"], tracking_uri, row, data)
            x = data["preprocessor"].transform(applicant)
            proba = float(model.predict_proba(x)[0, 1])

            m1, m2 = st.columns(2)
            m1.metric("Probability of default", f"{proba:.1%}")
            m2.metric("Decision", "⚠️ Likely default" if proba >= threshold else "✅ Likely repay")
            st.progress(min(max(proba, 0.0), 1.0))
            st.caption(f"Model `{chosen}` ({FAMILY_LABEL.get(row['model_family'], row['model_family'])}), {how}. "
                       f"Loan as % of income was computed as {loan_amnt / income:.2f}.")
            with st.expander("What the model actually sees (after the pipeline)"):
                st.dataframe(pd.DataFrame(x, columns=feature_names).round(3).T.rename(columns={0: "value"}))
