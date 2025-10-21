import streamlit as st
import joblib
import numpy as np

# Load saved model
model = joblib.load('salary_model.pkl')

st.title("💼 Salary Prediction App")

# Input fields
experience = st.number_input("Years of Experience:", min_value=0.0)


# Predict
if st.button("Predict Salary"):
    features = np.array([[experience]])
    prediction = model.predict(features)
    st.success(f"Predicted Salary: ${prediction[0]:,.2f}")
