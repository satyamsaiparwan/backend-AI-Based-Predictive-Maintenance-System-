"""
AI-Based Predictive Maintenance System — Backend API
Standalone Flask API server for deployment on Render.
"""

from flask import Flask, jsonify, request
from flask_cors import CORS
import joblib
import numpy as np
import pandas as pd
import os
import random
from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

app = Flask(__name__)
CORS(app)  # Allow all origins so the frontend can call from any domain

# --- Globals ---
MODEL_DIR = 'models'
DATA_DIR = 'data'
model = None
scaler = None
FEATURE_NAMES = ['temperature', 'vibration', 'pressure', 'rpm',
                 'humidity', 'power_consumption', 'operating_hours']

# ===================== DATA & MODEL SETUP =====================

def generate_dataset(num_samples=5000):
    """Generate synthetic sensor data for predictive maintenance."""
    np.random.seed(42)
    temperature = np.clip(np.random.normal(72, 12, num_samples), 30, 130)
    vibration = np.clip(np.random.exponential(2.5, num_samples), 0.1, 15.0)
    pressure = np.clip(np.random.normal(30, 6, num_samples), 5, 60)
    rpm = np.clip(np.random.normal(1500, 300, num_samples), 400, 3000).astype(int)
    humidity = np.clip(np.random.normal(45, 12, num_samples), 10, 95)
    power_consumption = np.clip(np.random.normal(22, 6, num_samples), 5, 55)
    operating_hours = np.random.uniform(100, 20000, num_samples).astype(int)

    failure = np.zeros(num_samples, dtype=int)
    failure[(temperature > 95) & (vibration > 5.0)] = 1
    failure[(pressure < 18) | (pressure > 45)] = 1
    failure[((rpm > 2200) | (rpm < 800)) & (operating_hours > 10000)] = 1
    failure[(temperature > 90) & (power_consumption > 35)] = 1
    failure[vibration > 8.0] = 1
    failure[(temperature > 88) & (vibration > 4.5) & (operating_hours > 12000)] = 1
    failure[(humidity > 75) & (temperature > 90)] = 1
    noise_mask = np.random.random(num_samples) < 0.03
    failure[noise_mask] = 1 - failure[noise_mask]

    df = pd.DataFrame({
        'temperature': np.round(temperature, 2), 'vibration': np.round(vibration, 3),
        'pressure': np.round(pressure, 2), 'rpm': rpm,
        'humidity': np.round(humidity, 2), 'power_consumption': np.round(power_consumption, 2),
        'operating_hours': operating_hours, 'failure': failure
    })
    os.makedirs(DATA_DIR, exist_ok=True)
    df.to_csv(os.path.join(DATA_DIR, 'sensor_data.csv'), index=False)
    print(f"  [OK] Dataset: {num_samples} samples ({failure.sum()} failures)")
    return df

def train_model():
    """Train a Random Forest classifier and save the model."""
    global model, scaler
    df = pd.read_csv(os.path.join(DATA_DIR, 'sensor_data.csv'))
    X = df[FEATURE_NAMES]
    y = df['failure']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = RandomForestClassifier(n_estimators=200, max_depth=15, min_samples_split=5,
                                   min_samples_leaf=2, random_state=42, n_jobs=-1)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    print(f"  [OK] Model trained: {acc*100:.1f}% accuracy | "
          f"P={precision_score(y_test, y_pred):.2f} R={recall_score(y_test, y_pred):.2f} "
          f"F1={f1_score(y_test, y_pred):.2f}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, os.path.join(MODEL_DIR, 'predictive_model.pkl'))
    joblib.dump(scaler, os.path.join(MODEL_DIR, 'scaler.pkl'))

def load_or_train():
    """Load existing model or generate data + train from scratch."""
    global model, scaler
    try:
        model = joblib.load(os.path.join(MODEL_DIR, 'predictive_model.pkl'))
        scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
        print("  [OK] ML Model loaded from disk")
    except Exception:
        print("  [..] No saved model found -- generating dataset & training...")
        generate_dataset()
        train_model()
        print("  [OK] Ready!")

# ===================== SIMULATED LIVE DATA =====================

machines = {
    'M-001': {'name': 'CNC Milling Machine', 'type': 'CNC', 'status': 'running', 'uptime': 2847},
    'M-002': {'name': 'Hydraulic Press A', 'type': 'Press', 'status': 'running', 'uptime': 1523},
    'M-003': {'name': 'Robotic Arm #3', 'type': 'Robot', 'status': 'warning', 'uptime': 4201},
    'M-004': {'name': 'Conveyor Belt B', 'type': 'Conveyor', 'status': 'running', 'uptime': 967},
    'M-005': {'name': 'Welding Station 2', 'type': 'Welder', 'status': 'running', 'uptime': 3150},
    'M-006': {'name': 'Assembly Robot #1', 'type': 'Robot', 'status': 'critical', 'uptime': 5800},
    'M-007': {'name': 'Lathe Machine D', 'type': 'Lathe', 'status': 'running', 'uptime': 1100},
    'M-008': {'name': 'Paint Sprayer C', 'type': 'Sprayer', 'status': 'offline', 'uptime': 0},
}

def generate_live_sensor_data():
    """Generate realistic live sensor readings."""
    base = {
        'temperature': round(max(30, min(130, random.gauss(72, 8))), 1),
        'vibration': round(max(0.1, min(15, abs(random.gauss(2.5, 1.5)))), 2),
        'pressure': round(max(5, min(60, random.gauss(30, 4))), 1),
        'rpm': max(400, min(3000, int(random.gauss(1500, 200)))),
        'humidity': round(max(10, min(95, random.gauss(45, 8))), 1),
        'power_consumption': round(max(5, min(55, abs(random.gauss(22, 5)))), 1),
        'operating_hours': random.randint(500, 15000),
    }
    return base

def generate_alerts():
    """Generate recent alert notifications."""
    templates = [
        {'type': 'critical', 'machine': 'M-006', 'message': 'Assembly Robot #1: High vibration detected (8.2 mm/s)'},
        {'type': 'warning', 'machine': 'M-003', 'message': 'Robotic Arm #3: Temperature rising above normal (94 C)'},
        {'type': 'info', 'machine': 'M-001', 'message': 'CNC Milling Machine: Scheduled maintenance in 48 hours'},
        {'type': 'warning', 'machine': 'M-005', 'message': 'Welding Station 2: Power consumption spike detected'},
        {'type': 'critical', 'machine': 'M-006', 'message': 'Assembly Robot #1: Failure probability at 87%'},
        {'type': 'info', 'machine': 'M-004', 'message': 'Conveyor Belt B: Operating normally -- all sensors green'},
        {'type': 'warning', 'machine': 'M-003', 'message': 'Robotic Arm #3: Pressure below optimal (19 PSI)'},
        {'type': 'info', 'machine': 'M-007', 'message': 'Lathe Machine D: Calibration completed successfully'},
    ]
    now = datetime.now()
    return [{**t, 'timestamp': (now - timedelta(minutes=i * 12 + random.randint(0, 5))).strftime('%Y-%m-%d %H:%M:%S')}
            for i, t in enumerate(templates)]

# ===================== API ROUTES =====================

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'healthy', 'model_loaded': model is not None,
                    'timestamp': datetime.now().isoformat()})

@app.route('/api/predict', methods=['POST'])
def predict():
    """Predict machine failure from sensor data."""
    if model is None or scaler is None:
        return jsonify({'error': 'Model not loaded.'}), 500
    try:
        data = request.get_json()
        features = [float(data[f]) for f in FEATURE_NAMES]
        features_scaled = scaler.transform(np.array(features).reshape(1, -1))
        prediction = model.predict(features_scaled)[0]
        prob = model.predict_proba(features_scaled)[0]
        failure_prob = prob[1]
        risk_level = 'low' if failure_prob < 0.3 else 'medium' if failure_prob < 0.6 else 'high' if failure_prob < 0.8 else 'critical'
        return jsonify({
            'prediction': int(prediction),
            'prediction_label': 'FAILURE PREDICTED' if prediction == 1 else 'NORMAL OPERATION',
            'failure_probability': round(float(failure_prob), 4),
            'normal_probability': round(float(prob[0]), 4),
            'risk_level': risk_level, 'input_data': data,
            'timestamp': datetime.now().isoformat(),
            'recommendation': get_recommendation(risk_level, data)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/dashboard', methods=['GET'])
def dashboard():
    """Return live dashboard data."""
    sensor_data = generate_live_sensor_data()
    prediction_info = None
    if model is not None and scaler is not None:
        features = [sensor_data[f] for f in FEATURE_NAMES]
        features_scaled = scaler.transform(np.array(features).reshape(1, -1))
        pred = model.predict(features_scaled)[0]
        prob = model.predict_proba(features_scaled)[0]
        fp = prob[1]
        risk = 'low' if fp < 0.3 else 'medium' if fp < 0.6 else 'high' if fp < 0.8 else 'critical'
        prediction_info = {'prediction': int(pred), 'failure_probability': round(float(fp), 4), 'risk_level': risk}

    status_counts = {'running': 0, 'warning': 0, 'critical': 0, 'offline': 0}
    for m in machines.values():
        status_counts[m['status']] += 1

    return jsonify({'sensors': sensor_data, 'machines': machines, 'status_summary': status_counts,
                    'prediction': prediction_info, 'alerts': generate_alerts(),
                    'timestamp': datetime.now().isoformat()})

@app.route('/api/history', methods=['GET'])
def history():
    """Return simulated historical data for the live chart initialization."""
    now = datetime.now()
    pts = 30
    return jsonify({
        'timestamps': [(now - timedelta(seconds=(pts - i) * 3)).strftime('%H:%M:%S') for i in range(pts)],
        'temperature': [round(max(30, min(130, random.gauss(72, 8))), 1) for _ in range(pts)],
        'vibration': [round(max(0.1, min(15, abs(random.gauss(2.5, 1.5)))), 2) for _ in range(pts)],
        'pressure': [round(max(5, min(60, random.gauss(30, 4))), 1) for _ in range(pts)],
        'rpm': [max(400, min(3000, int(random.gauss(1500, 200)))) for _ in range(pts)],
        'failure_probability': [round(random.uniform(0.01, 0.20), 3) for _ in range(pts)],
    })

def get_recommendation(risk_level, data):
    """Generate maintenance recommendations based on risk level."""
    recs = {
        'low': 'All parameters within normal range. Continue regular monitoring schedule.',
        'medium': 'Some parameters showing slight deviation. Schedule inspection within the next 72 hours.',
        'high': 'Multiple parameters showing concerning values. Immediate inspection recommended. Reduce load if possible.',
        'critical': 'URGENT: High failure probability detected! Shut down machine immediately for emergency maintenance.'
    }
    details = []
    if float(data.get('temperature', 0)) > 90: details.append('Temperature exceeds safe threshold.')
    if float(data.get('vibration', 0)) > 5: details.append('Vibration levels are dangerously high.')
    if float(data.get('pressure', 0)) > 45 or float(data.get('pressure', 50)) < 18: details.append('Pressure is outside normal operating range.')
    if int(data.get('rpm', 1500)) > 2200: details.append('RPM exceeds maximum safe speed.')
    base = recs.get(risk_level, recs['low'])
    if details:
        base += '\n\nSpecific concerns:\n- ' + '\n- '.join(details)
    return base

# ===================== MAIN =====================

# Load model at startup (runs when gunicorn imports this module)
load_or_train()

if __name__ == '__main__':
    print("\n" + "=" * 55)
    print("  AI-BASED PREDICTIVE MAINTENANCE SYSTEM — API")
    print("=" * 55)
    port = int(os.environ.get('PORT', 5000))
    print(f"\n  Server: http://localhost:{port}")
    print("  Press Ctrl+C to stop\n" + "=" * 55 + "\n")
    app.run(debug=True, host='0.0.0.0', port=port)
