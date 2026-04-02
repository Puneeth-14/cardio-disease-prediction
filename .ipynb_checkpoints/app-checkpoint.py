import streamlit as st
import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

st.title("Cardiovascular Disease Prediction")

# -------------------------------
# LOAD & TRAIN MODEL ONLY ONCE
# -------------------------------
@st.cache_resource
def load_model():
    df = pd.read_csv("cardio_train.csv", sep=';')
    df['age'] = (df['age']/365).astype(int)
    df = df[(df['ap_hi'] > 0) & (df['ap_lo'] > 0)]
    df = df[(df['ap_hi'] < 250) & (df['ap_lo'] < 200)]
    df.drop('id', axis=1, inplace=True)

    X = df.drop('cardio', axis=1)
    y = df['cardio']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = SVC()
    model.fit(X_scaled, y)

    return model, scaler

model, scaler = load_model()

# -------------------------------
# INPUT SECTION
# -------------------------------
age = st.number_input("Age", 1, 100)
gender = st.selectbox("Gender (1=Male, 2=Female)", [1,2])
height = st.number_input("Height (cm)", 100, 250)
weight = st.number_input("Weight (kg)", 30, 200)
ap_hi = st.number_input("Systolic BP", 80, 200)
ap_lo = st.number_input("Diastolic BP", 50, 150)
cholesterol = st.selectbox("Cholesterol (1-3)", [1,2,3])
gluc = st.selectbox("Glucose (1-3)", [1,2,3])
smoke = st.selectbox("Smoke (0/1)", [0,1])
alco = st.selectbox("Alcohol (0/1)", [0,1])
active = st.selectbox("Physical Activity (0/1)", [0,1])

# -------------------------------
# PREDICT BUTTON
# -------------------------------
if st.button("Predict"):
    input_data = np.array([[age, gender, height, weight, ap_hi, ap_lo,
                            cholesterol, gluc, smoke, alco, active]])
    
    input_scaled = scaler.transform(input_data)
    result = model.predict(input_scaled)

    if result[0] == 1:
        st.error("⚠️ High Risk of Cardiovascular Disease")
    else:
        st.success("✅ Low Risk")