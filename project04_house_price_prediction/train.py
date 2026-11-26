"""
Project 4: House Price Prediction (California Housing dataset, 20,640 districts).

Steps: load data -> EDA plots -> feature engineering -> compare 3 regression models
       with cross-validation -> evaluate best on test set -> feature importance -> save model.
Run:   python train.py
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).parent
PLOTS = BASE / "plots"
MODEL_PATH = BASE / "models" / "house_price_model.joblib"


def load_data() -> pd.DataFrame:
    data = fetch_california_housing(as_frame=True)
    df = data.frame.rename(columns={"MedHouseVal": "Price"})  # price in $100,000s
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["RoomsPerPerson"] = df["AveRooms"] / df["AveOccup"]
    df["BedroomRatio"] = df["AveBedrms"] / df["AveRooms"]
    return df


def eda(df: pd.DataFrame) -> None:
    PLOTS.mkdir(exist_ok=True)

    plt.figure(figsize=(9, 7))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Feature Correlation")
    plt.savefig(PLOTS / "correlation_heatmap.png", dpi=110, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(7, 4))
    sns.histplot(df["Price"], bins=50, kde=True)
    plt.title("House Price Distribution ($100k)")
    plt.savefig(PLOTS / "price_distribution.png", dpi=110, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(7, 6))
    plt.scatter(df["Longitude"], df["Latitude"], c=df["Price"], cmap="viridis", s=2)
    plt.colorbar(label="Price ($100k)")
    plt.title("Prices on the Map of California")
    plt.savefig(PLOTS / "price_map.png", dpi=110, bbox_inches="tight")
    plt.close()


def main() -> None:
    df = add_features(load_data())
    print(f"Dataset shape: {df.shape}")
    print(df.describe().T[["mean", "min", "max"]].round(2))
    eda(df)

    X, y = df.drop(columns="Price"), df["Price"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Random Forest": RandomForestRegressor(n_estimators=150, n_jobs=-1, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=300, max_depth=5, random_state=42),
    }

    print("\n5-fold cross-validation R²:")
    scores = {}
    for name, model in models.items():
        cv = cross_val_score(model, X_train, y_train, cv=5, scoring="r2", n_jobs=-1)
        scores[name] = cv.mean()
        print(f"  {name:<18} {cv.mean():.3f} ± {cv.std():.3f}")

    best_name = max(scores, key=scores.get)
    best = models[best_name].fit(X_train, y_train)
    pred = best.predict(X_test)

    print(f"\nBest model: {best_name} - test set results")
    print(f"  R²   : {r2_score(y_test, pred):.3f}")
    print(f"  MAE  : ${mean_absolute_error(y_test, pred) * 100_000:,.0f}")
    print(f"  RMSE : ${root_mean_squared_error(y_test, pred) * 100_000:,.0f}")

    # Actual vs predicted
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, pred, s=3, alpha=0.4)
    plt.plot([0, 5], [0, 5], "r--")
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title(f"Actual vs Predicted - {best_name}")
    plt.savefig(PLOTS / "actual_vs_predicted.png", dpi=110, bbox_inches="tight")
    plt.close()

    # Feature importance (tree models)
    if hasattr(best, "feature_importances_"):
        imp = pd.Series(best.feature_importances_, index=X.columns).sort_values()
        imp.plot.barh(figsize=(7, 5), title="Feature Importance")
        plt.savefig(PLOTS / "feature_importance.png", dpi=110, bbox_inches="tight")
        plt.close()
        print("\nTop 3 features:", ", ".join(imp.sort_values(ascending=False).index[:3]))

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": best, "features": list(X.columns), "name": best_name}, MODEL_PATH)
    print(f"\nSaved model to {MODEL_PATH} | plots in {PLOTS}")


if __name__ == "__main__":
    np.random.seed(42)
    main()
