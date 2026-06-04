from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np

# Initialize the Flask application
app = Flask(__name__)
CORS(app)

# --- Load the Saved Model, Scaler, and Columns ---
try:
    model = joblib.load('random_forest_model.joblib')
    scaler = joblib.load('scaler.joblib')
    model_columns = joblib.load('model_columns.pkl')
    print("Model, scaler, and columns loaded successfully.")
except FileNotFoundError:
    print("Error: Model files not found. Please run 'save_model.py' first.")
    exit()


# --- Define the Prediction API Endpoint (UPDATED) ---
@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    input_df = pd.DataFrame([data])

    # --- NEW CRITICAL STEP: Convert all numerical inputs to float/numeric ---
    # This prevents the scaler from failing due to string data
    for col in input_df.columns:
        # We use pd.to_numeric with errors='ignore' to only convert columns that can be numeric
        input_df[col] = pd.to_numeric(input_df[col], errors='ignore')

    processed_df = pd.get_dummies(input_df)

    # Reindex to ensure all columns from training are present
    processed_df = processed_df.reindex(columns=model_columns, fill_value=0)

    # Transform numerical features using the saved scaler
    scaled_features = scaler.transform(processed_df)

    # Get the prediction
    prediction = model.predict(scaled_features)

    return jsonify({'prediction': int(prediction[0])})


# --- Run the Flask App ---
if __name__ == '__main__':
    # The host='0.0.0.0' makes the app accessible from your local network
    app.run(debug=True, host='0.0.0.0', port=5000)
