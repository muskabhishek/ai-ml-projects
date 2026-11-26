"""
Generate a realistic credit-card transaction dataset (200,000 rows, ~1% fraud).
Fraud follows real-world patterns: far from home, unusual amount vs the customer's normal spend,
night-time, online, no chip/PIN, new merchant. Patterns overlap with normal traffic so the task
is not trivially easy.
Run:  python generate_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).parent / "data" / "transactions.csv"
CATEGORIES = ["grocery", "fuel", "restaurant", "electronics", "travel", "online_retail", "jewelry"]


def generate(n: int = 200_000, fraud_rate: float = 0.01, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    is_fraud = rng.random(n) < fraud_rate

    def signal(strength: float) -> np.ndarray:
        """Fraud rows that SHOW this pattern. Each feature reveals fraud only part of the time,
        so many fraud transactions look normal on most features (like real fraud)."""
        return is_fraud & (rng.random(n) < strength)

    df = pd.DataFrame(
        {
            "amount": np.where(signal(0.8), rng.lognormal(5.2, 1.1, n), rng.lognormal(4.0, 1.0, n)),
            "hour": np.where(signal(0.8), rng.integers(0, 6, n), rng.integers(0, 24, n)),
            "distance_from_home_km": np.where(signal(0.8), rng.exponential(60, n), rng.exponential(15, n)),
            "distance_from_last_txn_km": np.where(signal(0.8), rng.exponential(25, n), rng.exponential(6, n)),
            "ratio_to_median_purchase": np.where(signal(0.8), rng.lognormal(0.9, 0.7, n), rng.lognormal(0, 0.6, n)),
            "repeat_retailer": np.where(signal(0.8), rng.random(n) < 0.6, rng.random(n) < 0.85).astype(int),
            "used_chip": np.where(signal(0.8), rng.random(n) < 0.2, rng.random(n) < 0.4).astype(int),
            "used_pin": np.where(signal(0.8), rng.random(n) < 0.03, rng.random(n) < 0.12).astype(int),
            "online_order": np.where(signal(0.8), rng.random(n) < 0.85, rng.random(n) < 0.6).astype(int),
            "merchant_category": np.where(
                signal(0.8),
                rng.choice(CATEGORIES, n, p=[0.05, 0.05, 0.05, 0.30, 0.15, 0.25, 0.15]),
                rng.choice(CATEGORIES, n, p=[0.30, 0.18, 0.20, 0.07, 0.05, 0.17, 0.03]),
            ),
            "is_fraud": is_fraud.astype(int),
        }
    )
    df["amount"] = df["amount"].round(2)
    return df.round(3)


if __name__ == "__main__":
    data = generate()
    OUT.parent.mkdir(exist_ok=True)
    data.to_csv(OUT, index=False)
    print(f"Saved {len(data):,} transactions ({data['is_fraud'].mean():.2%} fraud) to {OUT}")
