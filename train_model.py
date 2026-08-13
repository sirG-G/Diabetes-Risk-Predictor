"""Train an educational elevated-HbA1c risk model from diabetes.csv.

The source file does not contain a diagnosis field.  This script creates the
target from HbA1c (glyhb): 1 for values >= 6.5%, 0 otherwise.  HbA1c itself is
not used as an input feature, avoiding target leakage.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET_COLUMN = "glyhb"
TARGET_THRESHOLD = 6.5
NUMERIC_FEATURES = [
    "chol",
    "stab.glu",
    "hdl",
    "ratio",
    "age",
    "height",
    "weight",
    "bp.1s",
    "bp.1d",
    "waist",
    "hip",
    "time.ppn",
]
CATEGORICAL_FEATURES = ["gender", "frame"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_pipeline() -> Pipeline:
    """Return a model pipeline that also performs all preprocessing."""
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced", max_iter=2_000, random_state=42
                ),
            ),
        ]
    )


def train(data_path: Path, model_path: Path, metrics_path: Path) -> dict:
    """Train, evaluate, and save the model. Returns its evaluation summary."""
    df = pd.read_csv(data_path)
    missing = sorted(set(FEATURES + [TARGET_COLUMN]) - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")

    # A target cannot be derived for missing HbA1c values, so remove only them.
    training_data = df.dropna(subset=[TARGET_COLUMN]).copy()
    X = training_data[FEATURES]
    y = (training_data[TARGET_COLUMN] >= TARGET_THRESHOLD).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]
    metrics = {
        "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "positive_class_rows": int(y.sum()),
        "positive_class_rate": round(float(y.mean()), 4),
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        ),
        "target_definition": "glyhb >= 6.5%",
        "features": FEATURES,
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the diabetes risk model.")
    parser.add_argument("--data", type=Path, default=Path("diabetes.csv"))
    parser.add_argument("--model", type=Path, default=Path("model.joblib"))
    parser.add_argument("--metrics", type=Path, default=Path("metrics.json"))
    args = parser.parse_args()

    metrics = train(args.data, args.model, args.metrics)
    print(f"Saved model to: {args.model.resolve()}")
    print(f"Saved metrics to: {args.metrics.resolve()}")
    print(f"Test accuracy: {metrics['accuracy']:.1%}")
    print(f"Test ROC-AUC: {metrics['roc_auc']:.3f}")


if __name__ == "__main__":
    main()
