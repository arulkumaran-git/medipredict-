
from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier

app = Flask(__name__)

FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age"
]

ZERO_MISSING = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

def train_model():
    url = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
    data = pd.read_csv(url)

    medians = {}
    for column in ZERO_MISSING:
        medians[column] = data[column].replace(0, np.nan).median()
        data[column] = data[column].replace(0, medians[column])

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
    model.fit(data[FEATURES], data["Outcome"])

    return model, medians

model, medians = train_model()

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    values = {}
    for feature in FEATURES:
        values[feature] = float(request.form[feature])

    for column, median in medians.items():
        if values[column] == 0:
            values[column] = float(median)

    input_data = pd.DataFrame(
        [[values[feature] for feature in FEATURES]],
        columns=FEATURES
    )

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1] * 100

    result = (
        "Positive dataset prediction"
        if prediction == 1
        else "Negative dataset prediction"
    )

    return render_template(
        "index.html",
        result=result,
        probability=round(probability, 2)
    )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)


   
