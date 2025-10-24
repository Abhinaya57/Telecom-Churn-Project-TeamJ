
import joblib
import pandas as pd
import os
from flask import Flask, request, jsonify
import warnings

warnings.filterwarnings('ignore')

app = Flask(__name__)

MODEL_PATH = os.path.join('..', 'models', 'churn_prediction_pipeline.pkl')
try:
    pipeline = joblib.load(MODEL_PATH)
    print("✅ Model for API loaded successfully.")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    pipeline = None

@app.route('/predict', methods=['POST'])
def predict():
    if pipeline is None:
        return jsonify({'error': 'Model not loaded'}), 500
    try:
        json_data = request.get_json()
        input_data = pd.DataFrame(json_data, index=[0])
        probability = pipeline.predict_proba(input_data)[:, 1][0]
        prediction = (probability > 0.5).astype(int)
        response = {
            'churn_prediction': int(prediction),
            'churn_probability': float(probability)
        }
        return jsonify(response)
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'API is up and running!'})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
