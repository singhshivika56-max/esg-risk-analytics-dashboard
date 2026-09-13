import os
import numpy as np
import pandas as pd
import joblib
from src.train import load_model
from src.preprocessing import ENCODERS_PATH

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MODEL_PATH = os.path.join(ROOT_DIR, 'models', 'esg_model.pkl')


def load_label_encoders(path: str = None) -> dict:
    path = path or ENCODERS_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(f'Label encoder file not found: {path}')
    return joblib.load(path)


def _safe_encode(value: str, encoder) -> int:
    value = str(value).strip()
    if value in encoder.classes_:
        return int(encoder.transform([value])[0])
    # Fallback: use most frequent observed class if the value is unseen
    if len(encoder.classes_) > 0:
        return int(encoder.transform([encoder.classes_[0]])[0])
    return 0


def prepare_input(features: dict, encoders: dict) -> pd.DataFrame:
    record = {
        'Environment Risk Score': float(features.get('Environment Risk Score', 0.0)),
        'Governance Risk Score': float(features.get('Governance Risk Score', 0.0)),
        'Social Risk Score': float(features.get('Social Risk Score', 0.0)),
        'Controversy Score': float(features.get('Controversy Score', 0.0)),
        'ESG Risk Percentile': float(features.get('ESG Risk Percentile', 0.0)),
        'Full Time Employees': float(features.get('Full Time Employees', 0.0)),
    }
    for key in ['Sector', 'Industry', 'Controversy Level', 'ESG Risk Level']:
        encoder = encoders.get(key)
        if encoder is not None:
            raw_value = features.get(key, '')
            encoded_value = _safe_encode(raw_value, encoder)
            record[key + '_encoded'] = encoded_value
    return pd.DataFrame([record])


def predict_esg_risk(input_data: dict, model_path: str = None, encoders_path: str = None) -> float:
    model = load_model(model_path or MODEL_PATH)
    encoders = load_label_encoders(encoders_path or ENCODERS_PATH)
    feature_df = prepare_input(input_data, encoders)
    prediction = model.predict(feature_df)[0]
    return float(prediction)


if __name__ == '__main__':
    sample = {
        'Environment Risk Score': 10.0,
        'Governance Risk Score': 6.0,
        'Social Risk Score': 8.0,
        'Controversy Score': 1.0,
        'ESG Risk Percentile': 50.0,
        'Full Time Employees': 10000,
        'Sector': 'Technology',
        'Industry': 'Software',
        'Controversy Level': 'Low Controversy Level',
        'ESG Risk Level': 'Medium',
    }
    print('Predicted ESG Risk Score:', predict_esg_risk(sample))
