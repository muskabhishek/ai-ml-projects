"""
Forecasting logic with Prophet (used by the dashboard and runnable on its own).
Run:  python forecast.py   -> evaluates the model on the last 90 days and prints MAPE
"""

from pathlib import Path

import pandas as pd
from prophet import Prophet

DATA = Path(__file__).parent / "data" / "store_sales.csv"


def load_sales() -> pd.DataFrame:
    if not DATA.exists():
        import generate_data

        generate_data.main()
    return pd.read_csv(DATA, parse_dates=["date"])


def festival_holidays() -> pd.DataFrame:
    """Tell Prophet about festival days so it doesn't treat spikes as noise."""
    from generate_data import FESTIVALS

    rows = [
        {"holiday": name, "ds": pd.Timestamp(d), "lower_window": -3, "upper_window": 1}
        for name, days in FESTIVALS.items()
        for d in days
    ]
    return pd.DataFrame(rows)


def fit_prophet(series: pd.DataFrame) -> Prophet:
    """series must have columns ds (date) and y (value)."""
    model = Prophet(
        holidays=festival_holidays(),
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        seasonality_mode="multiplicative",
    )
    model.fit(series)
    return model


def store_series(df: pd.DataFrame, store: str) -> pd.DataFrame:
    s = df[df["store"] == store] if store != "All stores" else df.groupby("date", as_index=False)["sales"].sum()
    return s.rename(columns={"date": "ds", "sales": "y"})[["ds", "y"]]


def mape(actual, predicted) -> float:
    return float((abs(actual - predicted) / actual).mean() * 100)


def backtest(series: pd.DataFrame, holdout_days: int = 90) -> tuple[float, pd.DataFrame]:
    """Train on everything except the last N days, forecast those days, measure error."""
    train, test = series.iloc[:-holdout_days], series.iloc[-holdout_days:]
    model = fit_prophet(train)
    fc = model.predict(test[["ds"]])
    result = test.assign(yhat=fc["yhat"].values)
    return mape(result["y"], result["yhat"]), result


if __name__ == "__main__":
    df = load_sales()
    for store in ["Delhi", "Mumbai", "Bangalore"]:
        err, _ = backtest(store_series(df, store))
        print(f"{store:<10} 90-day backtest MAPE: {err:.2f}%")
