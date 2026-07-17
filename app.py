import streamlit as st
import pandas as pd
import pickle

# ==========================
# Load Model
# ==========================
with open("loan_svm_model.pkl", "rb") as file:
    model = pickle.load(file)

st.set_page_config(page_title="Loan Prediction", page_icon="💰")

st.title("💰 Loan Prediction using SVM")

st.write("กรอกข้อมูลเพื่อทำนายผลการอนุมัติสินเชื่อ")

# ==========================
# Input
# ==========================

person_age = st.number_input("Age", 18, 100, 25)

person_gender = st.selectbox(
    "Gender",
    ["male", "female"]
)

person_education = st.selectbox(
    "Education",
    ["High School", "Associate", "Bachelor", "Master", "Doctorate"]
)

person_income = st.number_input(
    "Income",
    min_value=0,
    value=50000
)

person_emp_exp = st.number_input(
    "Employment Experience",
    min_value=0,
    value=2
)

person_home_ownership = st.selectbox(
    "Home Ownership",
    ["RENT", "OWN", "MORTGAGE", "OTHER"]
)

loan_amnt = st.number_input(
    "Loan Amount",
    min_value=0,
    value=10000
)

loan_intent = st.selectbox(
    "Loan Intent",
    [
        "EDUCATION",
        "MEDICAL",
        "VENTURE",
        "PERSONAL",
        "HOMEIMPROVEMENT",
        "DEBTCONSOLIDATION"
    ]
)

loan_int_rate = st.number_input(
    "Interest Rate",
    value=12.5
)

loan_percent_income = st.number_input(
    "Loan Percent Income",
    value=0.25
)

cb_person_cred_hist_length = st.number_input(
    "Credit History Length",
    min_value=0,
    value=3
)

credit_score = st.number_input(
    "Credit Score",
    min_value=300,
    max_value=900,
    value=700
)

previous_loan_defaults_on_file = st.selectbox(
    "Previous Loan Default",
    ["Yes", "No"]
)

# ==========================
# Predict
# ==========================

if st.button("Predict"):

    input_df = pd.DataFrame({

        "person_age":[person_age],
        "person_gender":[person_gender],
        "person_education":[person_education],
        "person_income":[person_income],
        "person_emp_exp":[person_emp_exp],
        "person_home_ownership":[person_home_ownership],
        "loan_amnt":[loan_amnt],
        "loan_intent":[loan_intent],
        "loan_int_rate":[loan_int_rate],
        "loan_percent_income":[loan_percent_income],
        "cb_person_cred_hist_length":[cb_person_cred_hist_length],
        "credit_score":[credit_score],
        "previous_loan_defaults_on_file":[previous_loan_defaults_on_file]

    })

    prediction = model.predict(input_df)

    probability = model.predict_proba(input_df)

    st.subheader("Prediction")

    st.success(f"Prediction : {prediction[0]}")

    st.subheader("Probability")

    st.write(probability)