import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Load the saved model and scaler
with open("kidney_model.pkl", "rb") as f:
    scaler, model = pickle.load(f)

# Title
st.title("Kidney Disease Prediction App")
st.write("Enter the medical parameters below:")

# Input fields
gravity = st.number_input("Gravity", value=1.01)
ph = st.number_input("pH", value=6.5)
osmo = st.number_input("Osmolarity", value=400.0)
cond = st.number_input("Conductivity", value=15.0)
urea = st.number_input("Urea", value=200.0)
calc = st.number_input("Calcium", value=2.5)

# Predict button
if st.button("Predict"):
    input_data = np.array([[gravity, ph, osmo, cond, urea, calc]])
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]
    
    if prediction == 1:
        st.error("Prediction: Kidney Disease Detected ❌")
    else:
        st.success("Prediction: No Kidney Disease ✅")
