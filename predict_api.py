from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import os

app = Flask(__name__)
CORS(app)  # ✅ allow requests from Vercel

# ✅ Load model safely
BASE_DIR = os.path.dirname(__file__)
model_path = os.path.join(BASE_DIR, "final_model.pkl")

model = joblib.load(model_path)

# ✅ Health check route
@app.route("/")
def home():
    return "ML API Running ✅"

# ✅ Prediction route
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        # ✅ Safe extraction
        attempts = float(data.get("attempts", 0))
        time_spent = float(data.get("time_spent", 0))

        # ✅ Prediction
        predicted = model.predict([[attempts, time_spent]])[0]

        return jsonify({
            "predicted_accuracy": float(predicted)
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500

