# Credit Default Prediction: Random Forest vs Gradient Boosting, tracked with MLflow

An end-to-end machine learning project that predicts whether a borrower will default on a loan. It combines an automated preprocessing pipeline, two model families trained methodically, full experiment tracking with **MLflow**, and an interactive **Streamlit** app deployed on **Render**.

**Live demo:** https://credit-default-mlflow.onrender.com/
> The app runs on Render's free tier, so it sleeps after 15 minutes without traffic. The first load can take about a minute while it wakes up and trains the two baseline models.

<!-- Add a screenshot: save it as docs/app.png and uncomment the next line -->
<!-- ![App screenshot](docs/app.png) -->

---

## Table of contents
- [What it does](#what-it-does)
- [Results](#results)
- [How it works](#how-it-works)
- [Project structure](#project-structure)
- [Run it locally](#run-it-locally)
- [Deploy on Render](#deploy-on-render)
- [MLflow on a hosted app: what to know](#mlflow-on-a-hosted-app-what-to-know)
- [Configuration](#configuration)
- [Limitations and next steps](#limitations-and-next-steps)

---

## What it does

| Stage | What happens |
|---|---|
| **Preprocessing** | A scikit-learn pipeline cleans the raw CSV, imputes missing values, scales numbers and encodes categories, with no train/test leakage. |
| **Training** | A Random Forest and a Gradient Boosting baseline, plus 10 tuned variants (12 runs in total). |
| **Tracking** | Every run logs its full hyperparameter set and Accuracy, F1 and AUC-ROC on train, validation and test to MLflow. |
| **App** | A four-tab Streamlit app to explore the data, train new runs, compare experiments and score new applicants. |

**Dataset:** the [Credit Risk Dataset](https://www.kaggle.com/) from Kaggle (about 32,500 loans, 11 features, target `loan_status`, with a default rate of about 22%).

## Results

Models are compared on the **validation** set. The test set is only used for the final report, never for choosing a model.

| Run | Model | Val AUC-ROC | Val F1 | Val Accuracy | Test AUC-ROC |
|---|---|---|---|---|---|
| `gb_depth5` | Gradient Boosting | **0.946** | 0.818 | 0.931 | 0.949 |
| `gb_subsample` | Gradient Boosting | 0.944 | 0.817 | 0.931 | 0.947 |
| `rf_large_depth20` | Random Forest | 0.932 | 0.807 | 0.928 | 0.933 |
| `gb_baseline` | Gradient Boosting | 0.930 | 0.802 | 0.925 | 0.933 |
| `rf_baseline` | Random Forest | 0.930 | 0.807 | 0.927 | 0.930 |

**Takeaways**
- Tuned Gradient Boosting beats every Random Forest by about 1.3 AUC points.
- Random Forest overfits more: its train AUC is 0.05 to 0.07 above validation, against 0.004 to 0.03 for Gradient Boosting.
- Full results for all 12 runs are in [`run_summary.csv`](run_summary.csv) and [`run_comparison.png`](run_comparison.png).

## How it works

```mermaid
flowchart LR
    A[Raw CSV] --> B[pipeline.py<br/>clean, impute, scale, encode]
    B --> C[Train / validation / test arrays]
    C --> D[train_models.py<br/>Random Forest and Gradient Boosting]
    D --> E[(MLflow<br/>params, metrics, models)]
    E --> F[app.py<br/>Streamlit app]
    C --> F
```

**Preprocessing (`pipeline.py`)**
- Removes duplicate rows and impossible values (for example age 144, or 123 years of employment).
- Median imputation for numeric columns, plus a 0/1 "was missing" flag, so the model can use missingness as a signal.
- `log1p` plus standardisation for the skewed income and loan amount columns.
- `loan_grade` is ordinal-encoded in order A to G, the default flag is encoded as 0/1, and other categories are one-hot encoded.
- A stratified split keeps the default rate identical across train, validation and test. All statistics are learned on the training data only.

**Experiment tracking (`train_models.py`)**
- `train_and_log()` fits a model and logs its complete parameter set, 10+ metrics, feature importances and the fitted model.
- The command line and the Streamlit app share this code, so runs are identical wherever they are started.

**The app (`app.py`)**
1. **Data and pipeline:** row counts, missing values, split sizes and a preview of the model-ready features.
2. **Train a model:** choose the model and hyperparameters, train, and log to MLflow. Shows the ROC curve, confusion matrix and feature importances.
3. **Experiment tracker:** a sortable run table, comparison charts, a hyperparameter explorer and a per-run inspector.
4. **Predict:** score a new applicant with any logged run and adjust the decision threshold.

## Project structure

```
.
├── app.py                  # Streamlit app
├── train_models.py         # Training + MLflow logging (CLI and importable)
├── pipeline.py             # Preprocessing pipeline: raw CSV to model-ready arrays
├── tracker_utils.py        # Helpers: run tables, plots, model rebuilding
├── credit_risk_dataset.csv # Raw data
├── requirements.txt
├── render.yaml             # Render blueprint
├── run_summary.csv         # Results of the 12 runs
└── run_comparison.png      # Run comparison chart
```

## Run it locally

**Requirements:** Python 3.10 or newer.

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPO.git
cd YOUR-REPO

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Start the app**
```bash
streamlit run app.py
```

**Or train all 12 runs from the command line**
```bash
python train_models.py --input credit_risk_dataset.csv
mlflow ui --backend-store-uri sqlite:///mlflow.db     # then open http://127.0.0.1:5000
```

**Use only the preprocessing pipeline**
```bash
python pipeline.py --input credit_risk_dataset.csv --output-dir processed
```

## Deploy on Render

1. Push this repository to GitHub.
2. In the Render dashboard choose **New, then Blueprint**, connect GitHub and select the repo. Render reads `render.yaml` and deploys.

Or create a **Web Service** manually:

| Setting | Value |
|---|---|
| Build command | `pip install -r requirements.txt` |
| Start command | `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true` |
| `PYTHON_VERSION` | `3.12.8` (or another version Render supports) |
| `AUTO_SEED_BASELINES` | `1` |

## MLflow on a hosted app: what to know

Render's filesystem is **ephemeral**: it is wiped on every restart and redeploy, and free instances also sleep after inactivity. A local SQLite file (`mlflow.db`) would therefore lose all run history. There are three ways to handle this:

| Option | Cost | Behaviour |
|---|---|---|
| **Free + auto-seed** (default) | Free | Runs created in the app disappear on restart. With `AUTO_SEED_BASELINES=1` the two baseline runs are re-created automatically, so the tracker is never empty. |
| **Persistent disk** | Paid plan | History survives. Attach a disk at `/var/data` and set `MLFLOW_TRACKING_URI=sqlite:////var/data/mlflow.db` and `MLFLOW_ARTIFACT_ROOT=/var/data/mlartifacts`. |
| **Render Postgres** | Check Render's current free-tier limits | Run history survives. Set `MLFLOW_TRACKING_URI` to the database URL and add `psycopg2-binary` to `requirements.txt`. |

If stored model files are lost but the run history survives, the **Predict** tab rebuilds the model from its logged hyperparameters and refits it on the same seeded split, giving identical predictions. This works because every run logs its complete parameter set.

> Never commit `mlflow.db`, `mlruns/` or database URLs. MLflow stores absolute file paths in its database, so a database committed from one machine breaks on another.

## Configuration

| Environment variable | Default | Purpose |
|---|---|---|
| `MLFLOW_TRACKING_URI` | `sqlite:///mlflow.db` | Where MLflow stores run metadata. When set, the app locks the sidebar field. |
| `MLFLOW_ARTIFACT_ROOT` | `./mlruns` | Where models and artifacts are stored. |
| `AUTO_SEED_BASELINES` | unset | Set to `1` to log the two baseline runs when the experiment is empty. |
| `PYTHON_VERSION` | Render default | Python version used by Render. |

## Limitations and next steps

- Class imbalance (about 22% defaults) is not corrected yet. Next: `class_weight`, SMOTE inside the training folds, or threshold tuning.
- Hyperparameters were chosen by hand. A randomised or Bayesian search (for example Optuna) logged to MLflow would be a natural upgrade.
- Add model explainability (SHAP) to the Predict tab.
- Move to an external MLflow server with a database and object storage for a production setup.
- Add unit tests and a GitHub Actions workflow.

## Tech stack

Python, scikit-learn, pandas, NumPy, MLflow, Streamlit, Matplotlib, Render.

## Author

**YOUR NAME**: [GitHub](https://github.com/YOUR-USERNAME) · [LinkedIn](https://www.linkedin.com/in/YOUR-PROFILE)
