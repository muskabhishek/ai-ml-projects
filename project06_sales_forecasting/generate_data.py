"""
Generate a realistic daily sales dataset for 3 stores (3 years).
Patterns built in: growth trend, weekly cycle (weekend peaks), yearly seasonality,
festival spikes (Diwali / New Year / sale days) and random noise.
Run:  python generate_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).parent / "data" / "store_sales.csv"

FESTIVALS = {  # approximate dates of big sales days
    "Diwali": ["2023-11-12", "2024-11-01", "2025-10-21"],
    "New Year": ["2023-01-01", "2024-01-01", "2025-01-01"],
    "Big Sale": ["2023-10-08", "2024-09-27", "2025-09-23"],
}


def make_store(name: str, base: float, growth: float, rng: np.random.Generator) -> pd.DataFrame:
    dates = pd.date_range("2023-01-01", "2025-12-31", freq="D")
    t = np.arange(len(dates))
    trend = base + growth * t
    weekly = np.where(dates.day_of_week.to_numpy() >= 5, 0.25, 0.0)  # weekends +25%
    yearly = 0.15 * np.sin(2 * np.pi * (dates.day_of_year.to_numpy() - 80) / 365.25)
    sales = np.asarray(trend * (1 + weekly + yearly), dtype=float)

    for days in FESTIVALS.values():
        for d in pd.to_datetime(days):
            window = (dates >= d - pd.Timedelta(days=3)) & (dates <= d + pd.Timedelta(days=1))
            sales[window] *= 1.8

    sales *= rng.normal(1, 0.07, len(dates))
    return pd.DataFrame({"date": dates, "store": name, "sales": sales.round(0)})


def main() -> None:
    rng = np.random.default_rng(42)
    df = pd.concat(
        [
            make_store("Delhi", 50_000, 18, rng),
            make_store("Mumbai", 65_000, 12, rng),
            make_store("Bangalore", 40_000, 25, rng),
        ]
    )
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Saved {len(df)} rows to {OUT}")


if __name__ == "__main__":
    main()
