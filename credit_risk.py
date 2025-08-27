import streamlit as st
import pandas as pd
import joblib

st.title("Credit Risk Modeling")
st.write("This is a web app for credit risk modeling. It predicts the risk based on user inputs")

# User input
st.markdown("## Input Features")
st.write("Please provide the data on the left in the sidebar.")
# Numerical input:
st.sidebar.header("Details on the applicant and the loan to be granted")
age = st.sidebar.number_input("Age", 18, 80, 33)
amount = st.sidebar.number_input("Credit amount", 100, 50000, 2000)
duration = st.sidebar.number_input("Duration (months)", 1, 72, 18)
# Categorical input:
sex = st.sidebar.selectbox("Sex", ["male", "female"])
job = st.sidebar.selectbox("Job (0=unemployed, 3=highly qualified)", [0, 1, 2, 3])
housing = st.sidebar.selectbox("Housing", ["free", "rent", "own"])
saving_accounts = st.sidebar.selectbox("Saving accounts", ["little", "moderate", "quite rich", "rich"])
checking_account = st.sidebar.selectbox("Checking account", ["little", "moderate", "rich"])
purpose = st.sidebar.selectbox("Purpose", ['radio/TV', 'furniture/equipment', 'car', 'business',
       'domestic appliances', 'repairs', 'vacation/others', 'education'])

# Load model
model = joblib.load("xgb_credit_model.pkl")

# Load encoders
target_encoder = joblib.load("target_encoder.pkl")
sex_encoder = joblib.load("Sex_encoder.pkl")
saving_accounts_encoder = joblib.load("Saving accounts_encoder.pkl")
checking_account_encoder = joblib.load("Checking account_encoder.pkl")
purpose_encoder = joblib.load("Purpose_encoder.pkl")
housing_encoder = joblib.load("Housing_encoder.pkl")

st.markdown("## Prediction")

if st.button("Predict Risk"):
    # Create a dataframe for the input
    input_data = pd.DataFrame({
        "Age": [age],
        "Sex": [sex],
        "Job": [job],
        "Housing": [housing],
        "Saving accounts": [saving_accounts],
        "Checking account": [checking_account],
        "Credit amount": [amount],
        "Duration": [duration],
        "Purpose": [purpose]
    })

    # Encode categorical variables
    input_data["Sex"] = sex_encoder.transform(input_data["Sex"])
    input_data["Housing"] = housing_encoder.transform(input_data["Housing"])
    input_data["Saving accounts"] = saving_accounts_encoder.transform(input_data["Saving accounts"])
    input_data["Checking account"] = checking_account_encoder.transform(input_data["Checking account"])
    input_data["Purpose"] = purpose_encoder.transform(input_data["Purpose"])

    # Make prediction
    prediction = model.predict(input_data)

    # Decode the prediction
    prediction = target_encoder.inverse_transform(prediction)

    if prediction[0] == "good":
        st.success("The credit risk is LOW.")
    elif prediction[0] == "bad":
        st.error("The credit risk is HIGH.")

st.markdown("### Notes")
st.write("Fixed random seeds were set in the training.")
st.write("The used model is `XGBoost`. It was evaluated using the accuracy metric.")
st.write("Version from 2025-08-27")