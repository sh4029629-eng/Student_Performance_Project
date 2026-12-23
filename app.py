import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# 1. لازم يكون أول أمر Streamlit في الملف
st.set_page_config(page_title="Student Performance Prediction", layout="centered")

# 2. تحميل الموديل والبيانات مع التخزين المؤقت لتسريع التطبيق
@st.cache_resource
def load_model():
    return joblib.load("student_model.pkl")

@st.cache_data
def load_data():
    grades_df = pd.read_csv("grades.csv")
    comparison_df = pd.read_csv("comparison.csv")
    return grades_df, comparison_df

model = load_model()
grades, comparison = load_data()

# واجهة التطبيق
st.title("Student Performance Prediction")
st.write("Enter student information below to predict the final grade (G3).")

# تنظيم المدخلات في عمودين لشكل أفضل
col1, col2 = st.columns(2)

with col1:
    studytime = st.number_input("Study Time Level (1-4)", min_value=1, max_value=4, value=2)
    absences = st.number_input("Absences", min_value=0, max_value=100, value=4)
    failures = st.number_input("Previous Failures", min_value=0, max_value=4, value=0)

with col2:
    g1 = st.number_input("First Period Grade (G1: 0-20)", min_value=0, max_value=20, value=12)
    g2 = st.number_input("Second Period Grade (G2: 0-20)", min_value=0, max_value=20, value=13)

if st.button("Predict", use_container_width=True):
    input_data = pd.DataFrame([{
        "studytime": studytime,
        "absences": absences,
        "failures": failures,
        "G1": g1,
        "G2": g2
    }])

    prediction = model.predict(input_data)[0]
    # التأكد إن الدرجة المتوقعة في النطاق المنطقي (0 إلى 20)
    prediction = max(0.0, min(20.0, float(prediction)))

    st.success(f"Predicted Final Grade (G3): **{prediction:.2f} / 20**")

    st.subheader("Grade Distribution")
    fig, ax = plt.subplots()
    ax.hist(grades["G3"], bins=15, edgecolor="black", alpha=0.7)
    ax.axvline(
        prediction,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Your Prediction ({prediction:.2f})"
    )
    ax.set_xlabel("Final Grade (G3)")
    ax.set_ylabel("Number of Students")
    ax.set_title("Distribution of Final Grades vs. Prediction")
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)

st.subheader("Model Comparison (Test MAE)")
st.dataframe(comparison.round(3), use_container_width=True, hide_index=True)
