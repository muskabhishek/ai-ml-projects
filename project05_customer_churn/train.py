"""
Project 5: Customer Churn Prediction (IBM Telco dataset, 7,043 customers).

Steps: load + clean -> preprocessing pipeline (scale numbers, one-hot categories)
       -> Logistic Regression baseline vs XGBoost -> tune decision threshold
       -> SHAP explainability -> save model.
Run:   python train.py
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, roc_auc_score
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
BASE = Path(__file__).parent
DATA_PATH = BASE / "data" / "telco_churn.csv"
MODEL_PATH = BASE / "models" / "churn_model.joblib"
PLOTS = BASE / "plots"

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
]


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(exist_ok=True)
        print("Downloading dataset...")
        pd.read_csv(DATA_URL).to_csv(DATA_PATH, index=False)
    df = pd.read_csv(DATA_PATH)
    # TotalCharges has blank strings for brand-new customers -> treat as 0
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    return df.drop(columns="customerID")


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ]
    )


def best_threshold(y_true, proba) -> float:
    """Pick the probability cut-off that maximizes F1 (default 0.5 is rarely best for imbalanced data)."""
    thresholds = [t / 100 for t in range(20, 71, 2)]
    return max(thresholds, key=lambda t: f1_score(y_true, (proba >= t).astype(int)))


def main() -> None:
    df = load_data()
    print(f"Customers: {len(df)} | churn rate: {df['Churn'].mean():.1%}")

    X, y = df[NUMERIC + CATEGORICAL], df["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
            eval_metric="logloss", random_state=42,
        ),
    }

    results = {}
    for name, model in models.items():
        pipe = Pipeline([("prep", make_preprocessor()), ("model", model)]).fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        results[name] = (pipe, proba, roc_auc_score(y_test, proba))
        print(f"{name:<20} ROC-AUC = {results[name][2]:.3f}")

    best_name = max(results, key=lambda n: results[n][2])
    pipe, proba, auc = results[best_name]
    # Tune threshold on training data (cross-validated) so the test set stays untouched
    train_proba = cross_val_predict(pipe, X_train, y_train, cv=5, method="predict_proba")[:, 1]
    threshold = best_threshold(y_train, train_proba)
    preds = (proba >= threshold).astype(int)

    print(f"\nBest: {best_name} | threshold = {threshold}")
    print(classification_report(y_test, preds, target_names=["Stay", "Churn"]))

    # ---- SHAP: explain which features drive churn ----
    PLOTS.mkdir(exist_ok=True)
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    X_test_t = pd.DataFrame(prep.transform(X_test), columns=prep.get_feature_names_out())
    explainer = shap.Explainer(model, X_test_t) if best_name == "XGBoost" else shap.LinearExplainer(model, X_test_t)
    shap_values = explainer(X_test_t.iloc[:500])
    shap.plots.beeswarm(shap_values, max_display=12, show=False)
    plt.title("What drives churn? (SHAP)")
    plt.savefig(PLOTS / "shap_summary.png", dpi=110, bbox_inches="tight")
    plt.close()

    # Churn rate by contract type - a simple business insight
    df.groupby("Contract")["Churn"].mean().sort_values().plot.barh(
        figsize=(6, 3), title="Churn rate by contract type"
    )
    plt.savefig(PLOTS / "churn_by_contract.png", dpi=110, bbox_inches="tight")
    plt.close()

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"pipeline": pipe, "threshold": threshold, "name": best_name}, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH} | plots in {PLOTS}")


if __name__ == "__main__":
    main()
