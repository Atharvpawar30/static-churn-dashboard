import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📊", layout="centered")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "churn_pipeline.pkl")
DATA_PATH = os.path.join(BASE_DIR, "data", "telco_churn.csv")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


model = load_model()
df = load_data()

# ----------------- Header & Dataset Summary -----------------
st.title("📊 Telco Customer Churn Prediction")
st.caption("A simple machine learning app to estimate whether a telecom customer is likely to leave.")

churn_rate = (df["Churn"] == "Yes").mean() * 100
avg_charge = df["MonthlyCharges"].mean()

c1, c2, c3 = st.columns(3)
c1.metric("Total Customers", f"{len(df):,}")
c2.metric("Overall Churn Rate", f"{churn_rate:.1f}%")
c3.metric("Avg Monthly Bill", f"${avg_charge:.2f}")

st.divider()

# ----------------- Churn Predictor -----------------
st.subheader("🔮 Predict Customer Churn")

col_left, col_right = st.columns(2, gap="large")

with col_left:
    tenure = st.slider("Tenure (Months)", min_value=0, max_value=72, value=12)
    monthly_charges = st.slider("Monthly Charges ($)", min_value=18.0, max_value=120.0, value=70.0, step=1.0)
    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])

    if internet_service == "No":
        tech_support = "No internet service"
        st.caption("Tech Support: No internet service")
    else:
        tech_support = st.selectbox("Tech Support", ["No", "Yes"])

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
    )

input_df = pd.DataFrame(
    [
        {
            "tenure": tenure,
            "MonthlyCharges": monthly_charges,
            "Contract": contract,
            "InternetService": internet_service,
            "TechSupport": tech_support,
            "PaymentMethod": payment_method,
        }
    ]
)

prob = float(model.predict_proba(input_df)[0][1])

with col_right:
    st.markdown("**Prediction Result**")
    st.metric("Churn Probability", f"{prob * 100:.1f}%")
    st.progress(min(max(prob, 0.0), 1.0))

    if prob >= 0.60:
        st.error("High Churn Risk — customer is likely to cancel.")
    elif prob >= 0.35:
        st.warning("Medium Churn Risk — consider a retention offer.")
    else:
        st.success("Low Churn Risk — customer is likely to stay.")

    tips = []
    if contract == "Month-to-month":
        tips.append("Offer a discount for switching to a 1-year or 2-year contract.")
    if internet_service != "No" and tech_support == "No":
        tips.append("Bundle free or discounted Tech Support.")
    if payment_method == "Electronic check":
        tips.append("Encourage switching to automatic card or bank transfer.")
    if not tips:
        tips.append("Customer profile looks stable—maintain current service quality.")

    st.markdown("**Suggested Actions:**")
    for tip in tips:
        st.markdown(f"- {tip}")

st.divider()

# ----------------- Simple Data Insights -----------------
st.subheader("📈 Churn Rate by Contract Type")
contract_churn = (
    df.assign(Churned=(df["Churn"] == "Yes").astype(int))
    .groupby("Contract")["Churned"]
    .mean()
    .mul(100)
    .round(1)
)
st.bar_chart(contract_churn)

with st.expander("View Sample Dataset (First 10 Rows)"):
    preview_cols = ["customerID", "tenure", "MonthlyCharges", "Contract", "InternetService", "TechSupport", "PaymentMethod", "Churn"]
    st.dataframe(df[preview_cols].head(10), use_container_width=True, hide_index=True)
