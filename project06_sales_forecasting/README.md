# Project 6: Sales Forecasting Dashboard

Forecasts daily sales for 3 retail stores and shows the results in an interactive Streamlit + Plotly dashboard.

## Features
- 3 years of daily sales for 3 stores, generated with trend, weekly and yearly seasonality, festival spikes and noise.
- **Prophet** model with festival days given as custom holidays and multiplicative seasonality.
- **Backtesting**: train on all data except the last 90 days, then measure the forecast error (MAPE).
- Dashboard: KPI cards, forecast with an uncertainty band, weekly pattern, accuracy check, CSV download.

## Run
```bash
python generate_data.py    # create the dataset
python forecast.py         # backtest accuracy for each store
streamlit run app.py
```
