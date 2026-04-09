import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.preprocessing import LabelEncoder

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(BASE_DIR, "model", "emi_model.pkl")
data_path = os.path.join(BASE_DIR, "data", "raw", "emi_prediction_dataset.csv")

model = joblib.load(model_path)

df = pd.read_csv(data_path, low_memory=False)

if "emi_eligibility" in df.columns:
    df = df.drop(columns=["emi_eligibility"])

cat_cols = df.select_dtypes(include=["object"]).columns

encoders = {}

for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

st.title("EMI Eligibility Predictor")

st.write("Enter Customer Details")

input_data = {}

for col in df.columns:

    if col in cat_cols:

        options = list(encoders[col].classes_)
        value = st.selectbox(col, options)

        encoded_value = encoders[col].transform([value])[0]
        input_data[col] = encoded_value

    else:

        value = st.number_input(col, value=0.0)
        input_data[col] = value


if st.button("Predict EMI Eligibility"):

    input_df = pd.DataFrame([input_data])

    prediction = model.predict(input_df)

    if prediction[0] == 1:
        st.success("Customer is Eligible for EMI")
    else:
        st.error("Customer is NOT Eligible for EMI")