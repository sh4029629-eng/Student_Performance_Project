import streamlit as st
import pandas as pd
import joblib

model = joblib.load("student_model.pkl")

st.set_page_config(page_title="Student Performance")

st.title("Student Performance Prediction")
st.write("Enter student information below.")

studytime = st.number_input("Study Time Level", 1, 4, 2)
absences = st.number_input("Absences", 0, 100, 4)
failures = st.number_input("Previous Failures", 0, 4, 0)
g1 = st.number_input("First Grade", 0, 20, 12)
g2 = st.number_input("Second Grade", 0, 20, 13)

if st.button("Predict"):

    input_data = pd.DataFrame([{
        "studytime": studytime,
        "absences": absences,
        "failures": failures,
        "G1": g1,
        "G2": g2
    }])

    prediction = model.predict(input_data)[0]

    st.success(f"Predicted Final Grade: {prediction:.2f}/20")
    st.subheader("Model Comparison (Test MAE)")

comparison = pd.read_csv("comparison.csv")

st.table(comparison.round(3))