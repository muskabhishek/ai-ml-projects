"""
Score customers for churn risk and list the highest-risk ones.
Run:  python predict.py                (scores a sample of customers from the dataset)
      python predict.py customers.csv  (scores your own CSV with the same columns)
"""

import sys
from pathlib import Path

import joblib
import pandas as pd

from train import CATEGORICAL, NUMERIC, load_data

MODEL_PATH = Path(__file__).parent / "models" / "churn_model.joblib"


def risk_level(p: float) -> str:
    return "HIGH" if p >= 0.7 else "MEDIUM" if p >= 0.4 else "LOW"


def main() -> None:
    bundle = joblib.load(MODEL_PATH)
    if len(sys.argv) > 1:
        df = pd.read_csv(sys.argv[1])
    else:
        df = load_data().sample(15, random_state=7)

    proba = bundle["pipeline"].predict_proba(df[NUMERIC + CATEGORICAL])[:, 1]
    out = df[["tenure", "Contract", "MonthlyCharges"]].copy()
    out["churn_probability"] = proba.round(3)
    out["will_churn"] = proba >= bundle["threshold"]
    out["risk"] = [risk_level(p) for p in proba]
    print(out.sort_values("churn_probability", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
