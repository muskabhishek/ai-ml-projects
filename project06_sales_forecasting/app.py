"""
Streamlit dashboard for sales forecasting.
Run:  streamlit run app.py
"""

import plotly.graph_objects as go
import streamlit as st

from forecast import backtest, fit_prophet, load_sales, store_series

st.set_page_config(page_title="Sales Forecasting", page_icon="📈", layout="wide")
st.title("📈 Sales Forecasting Dashboard")

df = load_sales()

with st.sidebar:
    store = st.selectbox("Store", ["All stores", "Delhi", "Mumbai", "Bangalore"])
    horizon = st.slider("Forecast days ahead", 30, 180, 90, step=15)

series = store_series(df, store)

# KPI row
last30 = series.tail(30)["y"].sum()
prev30 = series.iloc[-60:-30]["y"].sum()
c1, c2, c3 = st.columns(3)
c1.metric("Sales (last 30 days)", f"₹{last30:,.0f}", f"{(last30 - prev30) / prev30:+.1%}")
c2.metric("Average daily sales", f"₹{series['y'].mean():,.0f}")
c3.metric("Days of history", len(series))


@st.cache_resource(show_spinner="Training Prophet model...")
def get_forecast(store_name: str, days: int):
    s = store_series(df, store_name)
    model = fit_prophet(s)
    future = model.make_future_dataframe(periods=days)
    return model, model.predict(future)


model, fc = get_forecast(store, horizon)
future_part = fc[fc["ds"] > series["ds"].max()]

fig = go.Figure()
fig.add_trace(go.Scatter(x=series["ds"], y=series["y"], name="Actual", line=dict(width=1)))
fig.add_trace(go.Scatter(x=future_part["ds"], y=future_part["yhat"], name="Forecast", line=dict(width=2)))
fig.add_trace(go.Scatter(
    x=list(future_part["ds"]) + list(future_part["ds"][::-1]),
    y=list(future_part["yhat_upper"]) + list(future_part["yhat_lower"][::-1]),
    fill="toself", opacity=0.2, line=dict(width=0), name="Uncertainty",
))
fig.update_layout(height=450, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="Sales (₹)")
st.plotly_chart(fig, use_container_width=True)

st.metric(f"Forecast total for next {horizon} days", f"₹{future_part['yhat'].sum():,.0f}")

col1, col2 = st.columns(2)
with col1:
    st.subheader("Weekly pattern")
    weekly = fc.assign(day=fc["ds"].dt.day_name()).groupby("day")["weekly"].mean()
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    st.bar_chart(weekly.reindex(order) * 100)
with col2:
    st.subheader("Model accuracy (90-day backtest)")
    if st.button("Run backtest"):
        with st.spinner("Backtesting..."):
            err, res = backtest(series)
        st.metric("MAPE", f"{err:.2f}%")
        st.line_chart(res.set_index("ds")[["y", "yhat"]])

with st.expander("Download forecast"):
    out = future_part[["ds", "yhat", "yhat_lower", "yhat_upper"]].round(0)
    st.download_button("Download CSV", out.to_csv(index=False), "forecast.csv")
