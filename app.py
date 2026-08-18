import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load model and feature list
model = joblib.load("xgb_churn_model.pkl")
feature_columns = joblib.load("feature_columns.pkl")

st.title("Customer Churn Prediction")
st.write("Predict customer churn risk and suggested retention action")

st.divider()

# -------- User Inputs --------
tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=6)
monthly_charges = st.number_input("Monthly Charges", min_value=20.0, max_value=150.0, value=70.0)

contract = st.selectbox(
    "Contract Type",
    ["Month-to-month", "One year", "Two year"]
)

internet_service = st.selectbox(
    "Internet Service",
    ["DSL", "Fiber optic", "No"]
)

payment_method = st.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)

st.divider()

threshold = st.slider(
    "Churn Decision Threshold",
    min_value=0.1,
    max_value=0.9,
    value=0.3,
    step=0.05
)

st.caption(
    "Lower threshold increases churn detection (recall) but may target more non-churners."
)

# -------- Predict --------
if st.button("Predict Churn Risk"):

    # Base input with defaults
    input_dict = {col: 0 for col in feature_columns}

    # Numeric features
    input_dict["tenure"] = tenure
    input_dict["MonthlyCharges"] = monthly_charges
    input_dict["TotalCharges"] = tenure * monthly_charges

    # Engineered feature
    input_dict["HighMonthlyCharges"] = 1 if monthly_charges > 70 else 0

    # Contract
    if contract == "One year":
        input_dict["Contract_One year"] = 1
    elif contract == "Two year":
        input_dict["Contract_Two year"] = 1

    # Internet Service
    if internet_service == "Fiber optic":
        input_dict["InternetService_Fiber optic"] = 1
    elif internet_service == "No":
        input_dict["InternetService_No"] = 1

    # Payment Method
    if payment_method != "Electronic check":
        input_dict[f"PaymentMethod_{payment_method}"] = 1

    # Convert to DataFrame
    input_df = pd.DataFrame([input_dict])

    # Predict probability
    churn_prob = model.predict_proba(input_df)[0][1]

    # Risk level
    if churn_prob >= threshold:
        risk = "High"
        action = "Offer discount or long-term contract"
    elif churn_prob >= threshold - 0.1:
        risk = "Medium"
        action = "Send personalized retention offer"
    else:
        risk = "Low"
        action = "No immediate action needed"

    st.write(f"**Decision Threshold Used:** {threshold}")
    st.subheader("Prediction Result")
    st.write(f"**Churn Probability:** {churn_prob:.2%}")
    st.write(f"**Risk Level:** {risk}")
    st.write(f"**Suggested Action:** {action}")
    