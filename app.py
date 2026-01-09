from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load trained Naive Bayes model
model = pickle.load(open("diabetes_model.pkl", "rb"))

# ---------------- HOME PAGE ----------------
@app.route("/")
def home():
    return render_template("index.html")

# ---------------- PREDICTION ROUTE ----------------
@app.route("/predict", methods=["POST"])
def predict():
    # Collect input data from form
    age = int(request.form["age"])
    gender = int(request.form["gender"])
    glucose = float(request.form["glucose"])
    hba1c = float(request.form["hba1c"])
    bp = float(request.form["bp"])
    bmi = float(request.form["bmi"])
    cholesterol = float(request.form["cholesterol"])
    duration = int(request.form["duration"])

    features = np.array([[age, gender, glucose, hba1c, bp, bmi, cholesterol, duration]])

    # Predict probability of complication
    prob = model.predict_proba(features)[0][1]
    risk_percent = round(prob * 100, 2)

    # Risk classification + colors
    if risk_percent >= 70:
        result = "High Risk of Diabetic Complications"
        color = "#d90429"
        gauge_color = "red"
    elif risk_percent >= 40:
        result = "Moderate Risk of Diabetic Complications"
        color = "#f48c06"
        gauge_color = "orange"
    else:
        result = "Low Risk of Diabetic Complications"
        color = "#2b9348"
        gauge_color = "green"

    # Explainable AI (rule-based reasons)
    reasons = []
    if glucose > 140:
        reasons.append("High blood glucose level")
    if hba1c >= 6.5:
        reasons.append("Elevated HbA1c level")
    if bmi >= 30:
        reasons.append("High BMI (Obesity)")
    if duration >= 8:
        reasons.append("Long duration of diabetes")

    if not reasons:
        reasons.append("All clinical parameters are within normal range")

    return render_template(
        "result.html",
        result=result,
        color=color,
        risk=risk_percent,
        reasons=reasons,
        gauge_color=gauge_color
    )

# ---------------- DASHBOARD (PHASE 7) ----------------
@app.route("/dashboard")
def dashboard():
    # Dummy statistics for analytics (conference/demo ready)
    stats = {
        "total_patients": 120,
        "high_risk": 35,
        "moderate_risk": 40,
        "low_risk": 45
    }
    return render_template("dashboard.html", stats=stats)

# ---------------- RUN APP ----------------
if __name__ == "__main__":
    app.run(debug=True)
