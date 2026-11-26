"""
Predict the price of a house from user input.
Run:  python predict.py   (run train.py first)
"""

from pathlib import Path

import joblib
import pandas as pd

from train import add_features

MODEL_PATH = Path(__file__).parent / "models" / "house_price_model.joblib"

QUESTIONS = {
    "MedInc": ("Median income of area (in $10k, e.g. 5.0)", 5.0),
    "HouseAge": ("Median house age (years)", 25),
    "AveRooms": ("Average rooms per house", 5.5),
    "AveBedrms": ("Average bedrooms per house", 1.1),
    "Population": ("Population of the block", 1200),
    "AveOccup": ("Average people per house", 3.0),
    "Latitude": ("Latitude (32-42)", 34.05),
    "Longitude": ("Longitude (-124 to -114)", -118.25),
}


def ask(prompt: str, default: float) -> float:
    try:
        raw = input(f"{prompt} [{default}]: ").strip()
    except EOFError:
        raw = ""
    try:
        return float(raw) if raw else float(default)
    except ValueError:
        print("  Not a number, using default.")
        return float(default)


def main() -> None:
    bundle = joblib.load(MODEL_PATH)
    print(f"Model: {bundle['name']}  (press Enter to accept defaults)\n")
    row = {col: ask(q, d) for col, (q, d) in QUESTIONS.items()}
    X = add_features(pd.DataFrame([row]))[bundle["features"]]
    price = bundle["model"].predict(X)[0] * 100_000
    print(f"\nEstimated house price: ${price:,.0f}")


if __name__ == "__main__":
    main()
