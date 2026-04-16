from flask import Flask, render_template, request
import numpy as np
import joblib
import pandas as pd

app = Flask(__name__)

# Load model and scaler
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

# IMPORTANT: define column order (same as training)
feature_columns = [
    "Age",
    "FrequentFlyer",
    "AnnualIncomeClass",
    "ServicesOpted",
    "AccountSyncedToSocialMedia",
    "BookedHotelOrNot",
]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get values from form
        data = {
            "Age": int(request.form["Age"]),
            "FrequentFlyer": int(request.form["FrequentFlyer"]),
            "AnnualIncomeClass": int(request.form["AnnualIncomeClass"]),
            "ServicesOpted": int(request.form["ServicesOpted"]),
            "AccountSyncedToSocialMedia": int(
                request.form["AccountSyncedToSocialMedia"]
            ),
            "BookedHotelOrNot": int(request.form["BookedHotelOrNot"]),
        }

        # Convert to DataFrame (ensures correct column order)
        input_df = pd.DataFrame([data], columns=feature_columns)

        # Scale input
        scaled_input = scaler.transform(input_df)

        # Prediction
        prediction = model.predict(scaled_input)[0]

        # Output
        if prediction == 1:
            result = "Customer is likely to LEAVE ❌"
        else:
            result = "Customer is likely to STAY ✅"

        return render_template("index.html", prediction_text=result)

    except Exception as e:
        return f"Error: {str(e)}"


if __name__ == "__main__":
    app.run(debug=True)
