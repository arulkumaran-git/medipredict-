
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(
    page_title="MediPredict AI",
    page_icon="❤️",
    layout="centered"
)

@st.cache_resource
def train_model():
    url = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
    data = pd.read_csv(url)

    columns = [
        "Pregnancies", "Glucose", "BloodPressure",
        "SkinThickness", "Insulin", "BMI",
        "DiabetesPedigreeFunction", "Age"
    ]

    medians = {}
    for col in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
        medians[col] = data[col].replace(0, np.nan).median()
        data[col] = data[col].replace(0, medians[col])

    X = data[columns]
    y = data["Outcome"]

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
    model.fit(X, y)

    return model, medians, columns

st.title("❤️ MediPredict AI")
st.subheader("AI-Powered Healthcare Risk Prediction")
st.write("Educational diabetes dataset prediction platform.")

try:
    model, medians, features = train_model()

    st.success("AI prediction model loaded successfully!")

    st.header("Enter Patient Dataset Values")

    with st.form("prediction_form"):
        pregnancies = st.number_input("Pregnancies", 0, 20, 1)
        glucose = st.number_input("Glucose", 0, 300, 120)
        bp = st.number_input("Blood Pressure", 0, 200, 70)
        skin = st.number_input("Skin Thickness", 0, 100, 20)
        insulin = st.number_input("Insulin", 0, 900, 80)
        bmi = st.number_input("BMI", 0.0, 80.0, 25.0)
        dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
        age = st.number_input("Age", 1, 120, 30)

        submitted = st.form_submit_button("Predict")

    if submitted:
        values = [
            pregnancies,
            glucose if glucose != 0 else medians["Glucose"],
            bp if bp != 0 else medians["BloodPressure"],
            skin if skin != 0 else medians["SkinThickness"],
            insulin if insulin != 0 else medians["Insulin"],
            bmi if bmi != 0 else medians["BMI"],
            dpf,
            age
        ]

        prediction = model.predict([values])[0]
        probability = model.predict_proba([values])[0][1] * 100

        if prediction == 1:
            st.warning("Positive prediction in the dataset model")
        else:
            st.success("Negative prediction in the dataset model")

        st.metric("Model-estimated positive class probability", f"{probability:.2f}%")

    st.caption("Educational prototype only. Not a medical diagnosis.")

except Exception as e:
    st.error("Model loading failed. Please check the dataset connection.")
    st.write(str(e))
