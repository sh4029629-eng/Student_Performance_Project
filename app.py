
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

st.set_page_config(page_title="Student Performance", layout="wide")

model = joblib.load("student_model.pkl")
grades = pd.read_csv("grades.csv")
comparison = pd.read_csv("comparison.csv")

st.title("Student Performance Prediction")
st.write("Enter student information to predict the final grade.")

col1, col2 = st.columns(2)

with col1:
    studytime = st.number_input("Study Time Level", 1, 4, 2)
    absences = st.number_input("Absences", 0, 100, 4)
    failures = st.number_input("Previous Failures", 0, 4, 0)

with col2:
    g1 = st.number_input("First Grade (G1)", 0, 20, 12)
    g2 = st.number_input("Second Grade (G2)", 0, 20, 13)

if st.button("Predict"):

    input_data = pd.DataFrame([{
        "studytime": studytime,
        "absences": absences,
        "failures": failures,
        "G1": g1,
        "G2": g2
    }])

    prediction = model.predict(input_data)[0]

    st.metric("Predicted Final Grade", f"{prediction:.2f}/20")

    st.subheader("Grade Distribution")

    fig, ax = plt.subplots()

    ax.hist(grades["G3"], bins=15, edgecolor="black")

    ax.axvline(
        prediction,
        color="red",
        linestyle="--",
        label="Predicted Grade"
    )

    ax.set_xlabel("Final Grade")
    ax.set_ylabel("Number of Students")
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)

st.subheader("Model Comparison (Test MAE)")
st.dataframe(comparison.round(3), hide_index=True)
