from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

package = joblib.load("MediPredict_AI_Model.pkl")
model = package["model"]
features = package["features"]

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    values = [float(request.form[f]) for f in features]

    prediction = model.predict([values])[0]
    probability = model.predict_proba([values])[0][1]

    result = "Positive dataset prediction" if prediction == 1 else "Negative dataset prediction"

    return render_template(
        "index.html",
        result=result,
        probability=round(probability * 100, 2)
    )

if __name__ == "__main__":
    app.run(debug=True)

