


import joblib
import numpy as np
from flask import Flask, request, render_template, jsonify

app = Flask(__name__)

# Load the saved Random Forest model
model = joblib.load("random_forest_model.pkl")

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get input values from form
        data = request.get_json()
        
        pm25 = float(data["PM2.5"])
        pm10 = float(data["PM10"])
        no = float(data["NO"])
        no2 = float(data["NO2"])
        nh3 = float(data["NH3"])
        co = float(data["CO"])
        so2 = float(data["SO2"])
        o3 = float(data["O3"])

        # Prepare data for prediction
        features = np.array([[pm25, pm10, no, no2, nh3, co, so2, o3]])
        prediction = model.predict(features)[0]

        # Categorize AQI
        if prediction <= 50:
            category, category_class = "Good ✅", "good"
        elif prediction <= 100:
            category, category_class = "Moderate 🌤", "moderate"
        elif prediction <= 200:
            category, category_class = "Poor 😷", "poor"
        else:
            category, category_class = "Hazardous ☠️", "hazardous"

        return jsonify({
            "success": True,
            "prediction": round(prediction, 2),
            "category": category,
            "category_class": category_class
        })

    except Exception as e:
        return jsonify({
            "success": False,
            "error": f"Error processing your request: {str(e)}"
        }), 400

if __name__ == "__main__":
    app.run(debug=True)