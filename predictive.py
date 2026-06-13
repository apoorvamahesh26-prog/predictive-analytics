import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---- PAGE CONFIG ----
st.set_page_config(
    page_title="Predictive Analytics",
    page_icon="🔮",
    layout="wide"
)

# ---- TITLE ----
st.title("🔮 Predictive Analytics Dashboard")
st.subheader("Forecasting Future Trends Using Historical Data")
st.markdown("---")

# ---- CREATE HISTORICAL DATA ----
@st.cache_data
def load_data():
    np.random.seed(42)
    dates = pd.date_range(
        start="2024-01-01",
        periods=24,
        freq="MS"
    )
    trend = np.linspace(100000, 500000, 24)
    seasonality = 50000 * np.sin(
        np.linspace(0, 4*np.pi, 24)
    )
    noise = np.random.normal(0, 20000, 24)
    sales = trend + seasonality + noise

    df = pd.DataFrame({
        "Date": dates,
        "Month": range(1, 25),
        "Sales": sales.astype(int),
        "Marketing_Spend": np.random.randint(10000, 80000, 24),
        "Discount_Percent": np.random.randint(5, 30, 24),
        "Num_Customers": np.random.randint(100, 1000, 24),
    })
    return df

df = load_data()

# ---- SIDEBAR ----
st.sidebar.header("⚙️ Model Settings")

forecast_months = st.sidebar.slider(
    "Forecast Months Ahead",
    min_value=1,
    max_value=12,
    value=6
)

features = st.sidebar.multiselect(
    "Select Features",
    options=["Month","Marketing_Spend",
             "Discount_Percent","Num_Customers"],
    default=["Month","Marketing_Spend","Num_Customers"]
)

test_size = st.sidebar.slider(
    "Test Data Size %",
    min_value=10,
    max_value=40,
    value=20
)

# ---- DATA PREVIEW ----
st.subheader("📋 Historical Data Preview")
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("📅 Total Months",
        f"{len(df)}")
with col2:
    st.metric("💰 Total Sales",
        f"₹{df['Sales'].sum():,.0f}")
with col3:
    st.metric("📈 Avg Monthly Sales",
        f"₹{df['Sales'].mean():,.0f}")
with col4:
    st.metric("🔝 Peak Sales",
        f"₹{df['Sales'].max():,.0f}")

st.markdown("---")

# ---- HISTORICAL TREND ----
st.subheader("📈 Historical Sales Trend")
fig1 = px.line(
    df,
    x="Date",
    y="Sales",
    markers=True,
    title="Monthly Sales (2024-2025)",
    color_discrete_sequence=["#4f8ef7"]
)
fig1.update_traces(line_width=2.5)
st.plotly_chart(fig1, use_container_width=True)

st.markdown("---")

# ---- MODEL TRAINING ----
if len(features) >= 1:
    st.subheader("🤖 Model Training & Evaluation")

    X = df[features]
    y = df["Sales"]

    # Train test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size/100,
        random_state=42
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train model
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    # Predictions
    y_pred = model.predict(X_test_scaled)

    # ---- ACCURACY METRICS ----
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    col5, col6, col7 = st.columns(3)

    with col5:
        st.metric(
            "📉 MAE (Mean Absolute Error)",
            f"₹{mae:,.0f}",
            help="Lower is better"
        )
    with col6:
        st.metric(
            "📉 RMSE",
            f"₹{rmse:,.0f}",
            help="Lower is better"
        )
    with col7:
        st.metric(
            "✅ R² Score",
            f"{r2:.3f}",
            help="Closer to 1 is better"
        )

    st.markdown("---")

    # ---- ACTUAL VS PREDICTED ----
    st.subheader("📊 Actual vs Predicted Sales")

    comparison = pd.DataFrame({
        "Actual": y_test.values,
        "Predicted": y_pred.astype(int)
    }).reset_index(drop=True)

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        y=comparison["Actual"],
        mode="lines+markers",
        name="Actual",
        line=dict(color="#4f8ef7", width=2.5)
    ))
    fig2.add_trace(go.Scatter(
        y=comparison["Predicted"],
        mode="lines+markers",
        name="Predicted",
        line=dict(color="#22c55e",
        width=2.5, dash="dash")
    ))
    fig2.update_layout(
        title="Actual vs Predicted Sales",
        xaxis_title="Data Points",
        yaxis_title="Sales (₹)"
    )
    st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")

    # ---- FUTURE FORECAST ----
    st.subheader(f"🔮 Future Sales Forecast ({forecast_months} Months)")

    last_month = df["Month"].max()
    future_months = range(
        last_month + 1,
        last_month + forecast_months + 1
    )

    future_df = pd.DataFrame({
        "Month": future_months,
        "Marketing_Spend": [df["Marketing_Spend"].mean()] * forecast_months,
        "Discount_Percent": [df["Discount_Percent"].mean()] * forecast_months,
        "Num_Customers": [df["Num_Customers"].mean()] * forecast_months,
    })

    future_X = future_df[features]
    future_scaled = scaler.transform(future_X)
    future_pred = model.predict(future_scaled)

    future_dates = pd.date_range(
        start="2026-01-01",
        periods=forecast_months,
        freq="MS"
    )

    forecast_df = pd.DataFrame({
        "Date": future_dates,
        "Forecasted_Sales": future_pred.astype(int)
    })

    # Combined chart
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(
        x=df["Date"],
        y=df["Sales"],
        mode="lines+markers",
        name="Historical Sales",
        line=dict(color="#4f8ef7", width=2.5)
    ))
    fig3.add_trace(go.Scatter(
        x=forecast_df["Date"],
        y=forecast_df["Forecasted_Sales"],
        mode="lines+markers",
        name="Forecasted Sales",
        line=dict(color="#f59e0b",
        width=2.5, dash="dash")
    ))
    fig3.update_layout(
        title="Historical + Forecasted Sales",
        xaxis_title="Date",
        yaxis_title="Sales (₹)"
    )
    st.plotly_chart(fig3, use_container_width=True)

    # Forecast table
    st.subheader("📋 Forecast Table")
    forecast_df["Forecasted_Sales"] = forecast_df[
        "Forecasted_Sales"
    ].apply(lambda x: f"₹{x:,}")
    st.dataframe(forecast_df, use_container_width=True)

else:
    st.warning("⚠️ Please select at least 1 feature!")

st.markdown("---")
st.caption(
    "Predictive Analytics Dashboard | "
    "Thiranex Data Analytics Internship"
)