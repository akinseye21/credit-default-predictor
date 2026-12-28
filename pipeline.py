#!/usr/bin/env python3
"""
pipeline.py - Automated preprocessing pipeline for the Credit Risk dataset.

Takes a raw CSV and produces model-ready, train/test arrays:
  * removes duplicate rows and impossible values (rule-based cleaning)
  * imputes missing values (median for numeric, with missing-indicator flags)
  * scales numerical features (log1p on skewed columns, then StandardScaler)
  * encodes categorical variables (ordinal for loan_grade, binary for the
    default flag, one-hot for the remaining nominal columns)

The scikit-learn transformers are fit on the TRAINING split only and then
applied to the test split, so no information leaks from test into train.

Usage
-----
    python pipeline.py --input credit_risk_dataset.csv --output-dir processed

    # or from Python
    from pipeline import run_pipeline
    X_train, X_test, y_train, y_test, feature_names = run_pipeline("credit_risk_dataset.csv")

Outputs (in --output-dir)
-------------------------
    X_train.npy, X_test.npy, y_train.npy, y_test.npy
    feature_names.json          column names for the processed arrays
    preprocessor.joblib         fitted transformer (reuse it on new raw data)
    pipeline_report.json        summary of cleaning steps and array shapes
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("pipeline")

TARGET = "loan_status"

LOG_NUMERIC = ["person_income", "loan_amnt"]
# Other numeric columns
PLAIN_NUMERIC = [
    "person_age",
    "person_emp_length",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]

# Ordered categorical: A (best) ... G (worst)
ORDINAL_COLS = {"loan_grade": ["A", "B", "C", "D", "E", "F", "G"]}
# Binary categorical
BINARY_COLS = {"cb_person_default_on_file": ["N", "Y"]}
# Unordered categorical
NOMINAL_COLS = ["person_home_ownership", "loan_intent"]

# Plausibility limits used to drop corrupted records
MAX_AGE = 100
MAX_EMP_LENGTH = 60  # years


# --------------------------------------------------------------------------- #
# Step 1: load + rule-based cleaning (row-level, no statistics learned)
# --------------------------------------------------------------------------- #
def load_and_clean(path: str | Path) -> tuple[pd.DataFrame, dict]:
    """Read the raw CSV and drop duplicates and impossible records."""
    df = pd.read_csv(path)
    report = {"rows_raw": int(len(df))}

    required = (
        [TARGET]
        + LOG_NUMERIC
        + PLAIN_NUMERIC
        + list(ORDINAL_COLS)
        + list(BINARY_COLS)
        + NOMINAL_COLS
    )
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Input CSV is missing expected columns: {missing_cols}")

    # Drop rows with no label (cannot be used for supervised training)
    before = len(df)
    df = df.dropna(subset=[TARGET])
    report["dropped_missing_target"] = int(before - len(df))

    # Exact duplicate rows
    before = len(df)
    df = df.drop_duplicates()
    report["dropped_duplicates"] = int(before - len(df))

    # Impossible values (e.g. age 144, 123 years of employment).
    # NaN employment length is kept here; it is imputed later.
    before = len(df)
    bad = (df["person_age"] > MAX_AGE) | (df["person_emp_length"] > MAX_EMP_LENGTH)
    df = df[~bad]
    report["dropped_implausible_values"] = int(before - len(df))

    report["rows_after_cleaning"] = int(len(df))
    return df.reset_index(drop=True), report


# --------------------------------------------------------------------------- #
# Step 2: the scikit-learn preprocessing pipeline
# --------------------------------------------------------------------------- #
def build_preprocessor() -> ColumnTransformer:
    """Imputation + scaling + encoding in a single ColumnTransformer."""
    # Skewed numeric: impute -> log1p -> scale
    log_numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]
    )

    # Regular numeric: impute (+ missing flag) -> scale
    plain_numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )

    # Ordered category: impute mode -> ordinal codes with explicit order
    ordinal = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "encode",
                OrdinalEncoder(
                    categories=list(ORDINAL_COLS.values()),
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
            ("scale", StandardScaler()),
        ]
    )

    # Binary category: impute mode -> 0/1
    binary = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "encode",
                OrdinalEncoder(
                    categories=list(BINARY_COLS.values()),
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    # Nominal category: impute mode -> one-hot
    nominal = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("log_num", log_numeric, LOG_NUMERIC),
            ("num", plain_numeric, PLAIN_NUMERIC),
            ("ord", ordinal, list(ORDINAL_COLS)),
            ("bin", binary, list(BINARY_COLS)),
            ("nom", nominal, NOMINAL_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


# --------------------------------------------------------------------------- #
# Step 3: end-to-end run
# --------------------------------------------------------------------------- #
def run_pipeline(
    input_csv: str | Path,
    output_dir: str | Path | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """Raw CSV in -> (X_train, X_test, y_train, y_test, feature_names) out.

    If output_dir is given, arrays and artifacts are also written to disk.
    """
    df, report = load_and_clean(input_csv)

    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int).to_numpy()

    # Stratify so the ~22% default rate is preserved in both splits
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(X_train_raw)  # fit on train only
    X_test = preprocessor.transform(X_test_raw)  # reuse train statistics
    feature_names = preprocessor.get_feature_names_out().tolist()

    # Sanity checks: the output must be fully numeric and free of NaN
    assert not np.isnan(X_train).any(), "NaN left in training features"
    assert not np.isnan(X_test).any(), "NaN left in test features"
    assert X_train.shape[1] == X_test.shape[1] == len(feature_names)

    report.update(
        {
            "train_shape": list(X_train.shape),
            "test_shape": list(X_test.shape),
            "n_features": len(feature_names),
            "positive_rate_train": round(float(y_train.mean()), 4),
            "positive_rate_test": round(float(y_test.mean()), 4),
            "test_size": test_size,
            "random_state": random_state,
        }
    )
    for k, v in report.items():
        log.info("%s: %s", k, v)

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "X_train.npy", X_train)
        np.save(out / "X_test.npy", X_test)
        np.save(out / "y_train.npy", y_train)
        np.save(out / "y_test.npy", y_test)
        (out / "feature_names.json").write_text(json.dumps(feature_names, indent=2))
        (out / "pipeline_report.json").write_text(json.dumps(report, indent=2))
        joblib.dump(preprocessor, out / "preprocessor.joblib")
        log.info("Saved processed arrays and artifacts to %s", out.resolve())

    return X_train, X_test, y_train, y_test, feature_names


def main() -> None:
    parser = argparse.ArgumentParser(description="Raw CSV -> model-ready train/test arrays")
    parser.add_argument("--input", required=True, help="Path to the raw CSV file")
    parser.add_argument("--output-dir", default="processed", help="Where to save outputs")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test fraction (default 0.2)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default 42)")
    args = parser.parse_args()

    run_pipeline(args.input, args.output_dir, args.test_size, args.seed)


if __name__ == "__main__":
    main()
