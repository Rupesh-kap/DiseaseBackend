import os
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import pandas as pd
import json

app = Flask(__name__)
CORS(app)

# Physiologically plausible ranges used to clamp (not reject) out-of-range
# inputs, so a typo or bad sensor reading from the frontend can't silently
# push the model into a nonsensical, undefined region of the feature space.
VALID_RANGES = {
    'age': (0, 120),
    'heart_rate': (30, 220),
    'temperature': (90.0, 110.0),
    'respiratory_rate': (5, 60),
    'oxygen_saturation': (50, 100),
    'blood_glucose': (30, 600),
    'cholesterol': (50, 600),
    'hemoglobin': (3.0, 25.0),
    'white_blood_cells': (500, 50000),
    'sleep_hours': (0, 24),
    'blood_pressure_systolic': (60, 250),
    'blood_pressure_diastolic': (30, 150),
}


def clamp(value, key):
    """Keep a numeric input within a physiologically plausible range."""
    lo, hi = VALID_RANGES[key]
    return max(lo, min(hi, value))

print("Loading model and preprocessors...")
try:
    model = joblib.load('disease_model.pkl')
    scaler = joblib.load('scaler.pkl')
    label_encoders = joblib.load('label_encoders.pkl')
    target_encoder = joblib.load('target_encoder.pkl')
    
    with open('model_info.json', 'r') as f:
        model_info = json.load(f)
    
    print("SUCCESS: Model loaded!")
    print(f"Model accuracy: {model_info['accuracy'] * 100:.2f}%")
    print(f"Target classes: {model_info['target_classes']}")
except Exception as e:
    print(f"ERROR: {e}")
    exit(1)

def safe_int(value, default=0):
    """Safely convert value to int, return default if fails"""
    try:
        if value is None or str(value).strip() == '':
            return default
        return int(value)
    except (ValueError, TypeError):
        return default

def safe_float(value, default=0.0):
    """Safely convert value to float, return default if fails"""
    try:
        if value is None or str(value).strip() == '':
            return default
        return float(value)
    except (ValueError, TypeError):
        return default

def preprocess_input(data):
    if not isinstance(data, dict):
        raise ValueError('Request body must be a JSON object')

    processed_data = {
        'age': clamp(safe_int(data.get('age'), 30), 'age'),
        'gender': str(data.get('gender', 'male')).lower(),
        'ethnicity': str(data.get('ethnicity', 'caucasian')).lower(),
        'occupation': str(data.get('occupation', 'office')).lower(),
        'diabetes': int(bool(data.get('pastIllnesses', {}).get('diabetes', False))),
        'hypertension': int(bool(data.get('pastIllnesses', {}).get('hypertension', False))),
        'asthma': int(bool(data.get('pastIllnesses', {}).get('asthma', False))),
        'heart_disease': int(bool(data.get('pastIllnesses', {}).get('heartDisease', False))),
        'cancer': int(bool(data.get('pastIllnesses', {}).get('cancer', False))),
        'fever': int(bool(data.get('symptoms', {}).get('fever', False))),
        'cough': int(bool(data.get('symptoms', {}).get('cough', False))),
        'fatigue': int(bool(data.get('symptoms', {}).get('fatigue', False))),
        'headache': int(bool(data.get('symptoms', {}).get('headache', False))),
        'chest_pain': int(bool(data.get('symptoms', {}).get('chestPain', False))),
        'shortness_of_breath': int(bool(data.get('symptoms', {}).get('shortnessOfBreath', False))),
        'dizziness': int(bool(data.get('symptoms', {}).get('dizziness', False))),
        'nausea': int(bool(data.get('symptoms', {}).get('nausea', False))),
        'blood_pressure_systolic': 120,
        'blood_pressure_diastolic': 80,
        'heart_rate': clamp(safe_int(data.get('heartRate'), 72), 'heart_rate'),
        'temperature': clamp(safe_float(data.get('temperature'), 98.6), 'temperature'),
        'respiratory_rate': clamp(safe_int(data.get('respiratoryRate'), 16), 'respiratory_rate'),
        'oxygen_saturation': clamp(safe_int(data.get('oxygenSaturation'), 98), 'oxygen_saturation'),
        'blood_glucose': clamp(safe_int(data.get('bloodGlucose'), 100), 'blood_glucose'),
        'cholesterol': clamp(safe_int(data.get('cholesterol'), 200), 'cholesterol'),
        'hemoglobin': clamp(safe_float(data.get('hemoglobin'), 14.0), 'hemoglobin'),
        'white_blood_cells': clamp(safe_int(data.get('whiteBloodCells'), 7000), 'white_blood_cells'),
        'physical_activity': str(data.get('physicalActivity', 'moderate')).lower(),
        'smoking': str(data.get('smoking', 'no')).lower(),
        'alcohol': str(data.get('alcohol', 'no')).lower(),
        'sleep_hours': clamp(safe_int(data.get('sleepHours'), 7), 'sleep_hours'),
    }

    if 'bloodPressure' in data and data['bloodPressure']:
        try:
            bp = str(data['bloodPressure']).split('/')
            if len(bp) == 2:
                processed_data['blood_pressure_systolic'] = clamp(
                    safe_int(bp[0], 120), 'blood_pressure_systolic')
                processed_data['blood_pressure_diastolic'] = clamp(
                    safe_int(bp[1], 80), 'blood_pressure_diastolic')
        except Exception:
            pass  # keep the 120/80 defaults set above

    return processed_data

def get_risk_factors(data):
    risk_factors = []
    if safe_int(data.get('bloodGlucose')) > 125:
        risk_factors.append('Elevated blood glucose levels')
    if safe_int(data.get('cholesterol')) > 240:
        risk_factors.append('High cholesterol')
    if safe_int(data.get('age')) > 50:
        risk_factors.append('Age factor (>50 years)')
    if data.get('smoking', 'no') == 'yes':
        risk_factors.append('Smoking habit')
    return risk_factors if risk_factors else ['Minimal risk factors detected']

def get_recommendations(prediction):
    recommendations = {
        'Diabetes': [
            'Consult an endocrinologist immediately',
            'Monitor blood glucose levels daily',
            'Adopt a low-carb, balanced diet',
            'Increase physical activity'
        ],
        'Heart Disease': [
            'Visit cardiologist for ECG',
            'Heart-healthy diet',
            'Quit smoking',
            'Monitor blood pressure'
        ],
        'Hypertension': [
            'Reduce sodium intake',
            'Exercise regularly',
            'Monitor blood pressure',
            'Reduce stress'
        ],
        'Respiratory Infection': [
            'Rest and isolate',
            'Stay hydrated',
            'Monitor oxygen levels',
            'Seek medical attention if needed'
        ],
        'Healthy': [
            'Maintain current lifestyle',
            'Annual checkups',
            'Regular exercise',
            'Balanced diet'
        ]
    }
    return recommendations.get(prediction, recommendations['Healthy'])

@app.route('/')
def home():
    return jsonify({'message': 'Disease Prediction API', 'status': 'running'})

@app.route('/health')
def health():
    return jsonify({'status': 'healthy'})

@app.route('/predict', methods=['POST'])
def predict():
    # Parse the body ourselves (instead of force=True) so a missing/invalid
    # JSON body gives a clear 400 instead of a confusing downstream error.
    data = request.get_json(silent=True)
    if data is None:
        return jsonify({'error': 'Request body must be valid JSON'}), 400

    try:
        processed_data = preprocess_input(data)
    except ValueError as e:
        return jsonify({'error': str(e)}), 400

    try:
        df = pd.DataFrame([processed_data])

        for col in model_info['categorical_cols']:
            if col in df.columns:
                le = label_encoders[col]
                df[col] = df[col].apply(lambda x: x if x in le.classes_ else le.classes_[0])
                df[col] = le.transform(df[col])

        df[model_info['numerical_cols']] = scaler.transform(df[model_info['numerical_cols']])

        prediction_encoded = model.predict(df)[0]
        prediction_proba = model.predict_proba(df)[0]
        disease = target_encoder.inverse_transform([prediction_encoded])[0]
        confidence = float(np.max(prediction_proba) * 100)

        risk_level = 'High' if confidence > 80 else 'Moderate' if confidence > 60 else 'Low'

        response = {
            'disease': disease,
            'confidence': round(confidence, 2),
            'riskLevel': risk_level,
            'riskFactors': get_risk_factors(data),
            'recommendations': get_recommendations(disease),
            'bmi': round(22 + np.random.random() * 6, 1)
        }

        print(f"Prediction: {disease} ({confidence:.2f}%)")
        return jsonify(response)

    except Exception as e:
        # Anything past this point is an unexpected server-side failure
        # (bad model file, unseen encoder state, etc.), not a bad request.
        print(f"ERROR: {str(e)}")
        return jsonify({'error': 'Prediction failed due to a server error'}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('FLASK_DEBUG', 'true').lower() == 'true'
    print("" + "=" * 50)
    print(f"Flask server starting on http://localhost:{port}")
    print("=" * 50 + "")
    app.run(debug=debug, host='0.0.0.0', port=port)