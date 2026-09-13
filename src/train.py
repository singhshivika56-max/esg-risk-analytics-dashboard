import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
from xgboost import XGBRegressor
from src.preprocessing import load_cleaned_data, CLEANED_DATA_PATH

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MODELS_DIR = os.path.join(ROOT_DIR, 'models')
BEST_MODEL_PATH = os.path.join(MODELS_DIR, 'esg_model.pkl')
RFR_MODEL_PATH = os.path.join(MODELS_DIR, 'esg_model_random_forest.pkl')
XGB_MODEL_PATH = os.path.join(MODELS_DIR, 'esg_model_xgboost.pkl')


def load_training_data(cleaned_path: str = None) -> tuple[pd.DataFrame, pd.Series]:
    df = load_cleaned_data(cleaned_path or CLEANED_DATA_PATH)
    target = 'Total ESG Risk score'
    feature_cols = [
        'Environment Risk Score',
        'Governance Risk Score',
        'Social Risk Score',
        'Controversy Score',
        'ESG Risk Percentile',
        'Full Time Employees',
        'Sector_encoded',
        'Industry_encoded',
        'Controversy Level_encoded',
        'ESG Risk Level_encoded',
    ]
    feature_cols = [col for col in feature_cols if col in df.columns]
    X = df[feature_cols].copy()
    y = df[target].copy()
    return X, y


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)
    return {
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
    }


def train_models(cleaned_path: str = None) -> dict:
    X, y = load_training_data(cleaned_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        'RandomForest': RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        'XGBoost': XGBRegressor(n_estimators=200, random_state=42, verbosity=0),
    }

    results = {}
    os.makedirs(MODELS_DIR, exist_ok=True)

    for name, model in models.items():
        model.fit(X_train, y_train)
        metrics = evaluate_model(model, X_test, y_test)
        results[name] = {
            'model': model,
            'metrics': metrics,
        }
        save_path = RFR_MODEL_PATH if name == 'RandomForest' else XGB_MODEL_PATH
        joblib.dump(model, save_path)

    best_name = min(results, key=lambda key: results[key]['metrics']['rmse'])
    best_model = results[best_name]['model']
    joblib.dump(best_model, BEST_MODEL_PATH)

    summary = {
        'best_model': best_name,
        'best_metrics': results[best_name]['metrics'],
        'all_metrics': {name: data['metrics'] for name, data in results.items()},
        'best_model_path': BEST_MODEL_PATH,
    }
    return summary


def load_model(model_path: str = None):
    model_path = model_path or BEST_MODEL_PATH
    if not os.path.exists(model_path):
        raise FileNotFoundError(f'Model file not found: {model_path}')
    return joblib.load(model_path)


if __name__ == '__main__':
    training_summary = train_models()
    print('Training complete. Best model:', training_summary['best_model'])
    print('Metrics:', training_summary['best_metrics'])
