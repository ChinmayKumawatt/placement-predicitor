from flask import Flask, request, render_template
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("placement_model.pkl")
mean = np.array(joblib.load("mean.pkl"))
std = np.array(joblib.load("std.pkl"))

@app.route("/")

def home():
    return render_template("index.html")

@app.route("/predict", methods = ["POST"])
def predict():
    ssc_p = float(request.form["ssc_p"])
    hsc_p = float(request.form["hsc_p"])
    degree_p = float(request.form["degree_p"])
    mba_p = float(request.form["mba_p"])

    features = np.array([[ssc_p,hsc_p,degree_p,mba_p]])

    features = (features - mean)/std

    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0][1]

    if prediction == 1:
        result = f"Placed ✅ (Probability: {probability:.2f})"
    else:
        result = f"Not Placed ❌ (Probability: {probability:.2f})"

    return render_template("index.html",prediction_text = result)

if __name__ == "__main__":
    app.run(debug = True)