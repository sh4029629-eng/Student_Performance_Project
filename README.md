
# Student Performance Prediction

## Project Overview

This project uses Machine Learning to predict
students' final grades based on their academic
performance and study-related information.

The application is developed using Python and Streamlit.

## Project Objectives

- Predict students' final grades.
- Analyze student academic performance.
- Compare Machine Learning models.
- Visualize grade distribution.

## Dataset Features

The model uses the following features:

- Study Time
- Absences
- Previous Failures
- First Grade (G1)
- Second Grade (G2)

The target variable is the Final Grade (G3).

## Machine Learning Models

The project compares:

1. Linear Regression
2. Decision Tree Regressor

## Model Evaluation

The models are evaluated using Mean Absolute Error (MAE).

| Model | Test MAE |
|---|---:|
| Linear Regression | 1.339 |
| Decision Tree | 1.044 |

The Decision Tree model achieved a lower
test MAE in the recorded comparison.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Matplotlib
- Streamlit
- Joblib

## Project Files

- app.py: Streamlit application.
- grades.csv: Student final grades.
- comparison.csv: Model comparison results.
- student_model.pkl: Trained machine learning model.
- requirements.txt: Project dependencies.
- runtime.txt: Python runtime information.

## Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
streamlit run app.py
```

## Author

Student Performance Prediction Project
