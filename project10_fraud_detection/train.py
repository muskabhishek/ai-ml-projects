"""
Project 10: Credit Card Fraud Detection - training.

Compares 3 approaches on highly imbalanced data (~1% fraud):
  1. XGBoost (no balancing)              - baseline
  2. SMOTE + XGBoost                     - oversample fraud in TRAINING data only
  3. Isolation Forest                    - unsupervised anomaly detection (no labels needed)

Why not accuracy? A model that says "never fraud" is 99% accurate and useless.
We use PR-AUC, precision, recall and F1 on the fraud class instead.
Run:  python train.py
"""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    PrecisionRecallDisplay,
    average_precision_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

BASE = Path(__file__).parent
DATA = BASE / "data" / "transactions.csv"
MODEL_DIR = BASE / "models"

NUMERIC = ["amount", "hour", "distance_from_home_km", "distance_from_last_txn_km",
           "ratio_to_median_purchase", "repeat_retailer", "used_chip", "used_pin", "online_order"]
CATEGORICAL = ["merchant_category"]
FEATURES = NUMERIC + CATEGORICAL


def preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])


def xgb() -> XGBClassifier:
    return XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.1,
                         eval_metric="aucpr", random_state=42, n_jobs=-1)


def metrics(y_true, proba, threshold=0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "pr_auc": round(average_precision_score(y_true, proba), 4),
        "precision": round(precision_score(y_true, pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, pred), 4),
        "f1": round(f1_score(y_true, pred), 4),
    }


def main() -> None:
    if not DATA.exists():
        import generate_data
        DATA.parent.mkdir(exist_ok=True)
        generate_data.generate().to_csv(DATA, index=False)

    df = pd.read_csv(DATA)
    print(f"Transactions: {len(df):,} | fraud: {df['is_fraud'].sum():,} ({df['is_fraud'].mean():.2%})\n")

    X, y = df[FEATURES], df["is_fraud"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    results, probas = {}, {}

    # 1. Baseline XGBoost
    base = Pipeline([("prep", preprocessor()), ("model", xgb())]).fit(X_train, y_train)
    probas["XGBoost"] = base.predict_proba(X_test)[:, 1]

    # 2. SMOTE + XGBoost (imblearn pipeline applies SMOTE only during fit, never to test data)
    smote = ImbPipeline([
        ("prep", preprocessor()),
        ("smote", SMOTE(sampling_strategy=0.3, random_state=42)),
        ("model", xgb()),
    ]).fit(X_train, y_train)
    probas["SMOTE + XGBoost"] = smote.predict_proba(X_test)[:, 1]

    # 3. Isolation Forest (unsupervised) - trained without labels
    iso = Pipeline([
        ("prep", preprocessor()),
        ("model", IsolationForest(n_estimators=200, contamination=0.01, random_state=42)),
    ]).fit(X_train)
    raw = -iso.decision_function(X_test)  # higher = more anomalous
    probas["Isolation Forest"] = (raw - raw.min()) / (raw.max() - raw.min())

    for name, p in probas.items():
        # Isolation Forest scores aren't probabilities: flag the top 1% as fraud
        thr = np.quantile(p, 0.99) if name == "Isolation Forest" else 0.5
        results[name] = metrics(y_test, p, thr)

    table = pd.DataFrame(results).T
    print(table.to_string(), "\n")

    best_name = table["pr_auc"].idxmax()
    best_model = {"XGBoost": base, "SMOTE + XGBoost": smote}.get(best_name, smote)
    print(f"Best by PR-AUC: {best_name}")
    print(classification_report(y_test, (probas[best_name] >= 0.5).astype(int),
                                target_names=["legit", "fraud"], digits=3))

    # Precision-Recall curves for all models
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, p in probas.items():
        PrecisionRecallDisplay.from_predictions(y_test, p, name=name, ax=ax)
    ax.set_title("Precision-Recall curves (fraud class)")
    fig.savefig(BASE / "pr_curves.png", dpi=110, bbox_inches="tight")

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(best_model, MODEL_DIR / "fraud_model.joblib")
    (MODEL_DIR / "model_info.json").write_text(json.dumps({
        "model": best_name, "threshold": 0.5, "features": FEATURES,
        "test_metrics": results[best_name], "all_results": results,
    }, indent=2))
    print(f"Saved model + model_info.json to {MODEL_DIR}")


if __name__ == "__main__":
    main()
