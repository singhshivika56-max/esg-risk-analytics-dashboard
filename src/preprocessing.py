import os
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from joblib import dump

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
RAW_DATA_PATH = os.path.join(ROOT_DIR, 'data', 'raw', 'SP 500 ESG Risk Ratings.csv')
CLEANED_DATA_PATH = os.path.join(ROOT_DIR, 'data', 'processed', 'cleaned_esg.csv')
ENCODERS_PATH = os.path.join(ROOT_DIR, 'models', 'label_encoders.pkl')


def load_raw_data(filepath: str = None) -> pd.DataFrame:
    """Load the raw ESG dataset from disk."""
    filepath = filepath or RAW_DATA_PATH
    if not os.path.exists(filepath):
        raise FileNotFoundError(f'Raw data file not found at {filepath}')
    df = pd.read_csv(filepath)
    return df


def _parse_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Cast numeric columns and normalize numeric strings."""
    df = df.copy()
    if 'Full Time Employees' in df.columns:
        df['Full Time Employees'] = (
            df['Full Time Employees']
            .astype(str)
            .str.replace('[^0-9]', '', regex=True)
            .replace('', pd.NA)
        )
        df['Full Time Employees'] = pd.to_numeric(df['Full Time Employees'], errors='coerce')

    if 'ESG Risk Percentile' in df.columns:
        df['ESG Risk Percentile'] = (
            df['ESG Risk Percentile']
            .astype(str)
            .str.extract(r'(\d+)', expand=False)
        )
        df['ESG Risk Percentile'] = pd.to_numeric(df['ESG Risk Percentile'], errors='coerce')

    numeric_candidates = [
        'Total ESG Risk score',
        'Environment Risk Score',
        'Governance Risk Score',
        'Social Risk Score',
        'Controversy Score',
        'Full Time Employees',
        'ESG Risk Percentile',
    ]
    for col in numeric_candidates:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    return df


def _fill_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values using median for numeric and mode for categorical columns."""
    df = df.copy()
    if 'Address' in df.columns:
        df = df.drop(columns=['Address'])
    if 'Description' in df.columns:
        df = df.drop(columns=['Description'])

    df = _parse_numeric_columns(df)

    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    for col in numeric_cols:
        median_value = df[col].median()
        df[col] = df[col].fillna(median_value)

    categorical_cols = [
        col for col in df.select_dtypes(include=['object']).columns if col != 'Symbol'
    ]
    for col in categorical_cols:
        if df[col].isna().any():
            mode_value = df[col].mode()
            if mode_value.empty:
                df[col] = df[col].fillna('Unknown')
            else:
                df[col] = df[col].fillna(mode_value.iloc[0])

    return df


def encode_categorical_columns(df: pd.DataFrame, save_encoders: bool = True):
    """Encode categorical columns with LabelEncoder and save the encoders."""
    df = df.copy()
    encoders = {}
    categorical_columns = [
        'Sector',
        'Industry',
        'Controversy Level',
        'ESG Risk Level',
    ]
    for col in categorical_columns:
        if col in df.columns:
            encoder = LabelEncoder()
            df[col + '_encoded'] = encoder.fit_transform(df[col].astype(str))
            encoders[col] = encoder

    if save_encoders and encoders:
        os.makedirs(os.path.dirname(ENCODERS_PATH), exist_ok=True)
        dump(encoders, ENCODERS_PATH)
    return df, encoders


def prepare_cleaned_dataset(raw_path: str = None, cleaned_path: str = None) -> pd.DataFrame:
    """Load raw data, clean it, encode categorical columns, and save the cleaned dataset."""
    raw_path = raw_path or RAW_DATA_PATH
    cleaned_path = cleaned_path or CLEANED_DATA_PATH

    df = load_raw_data(raw_path)
    df = df.rename(columns=lambda col: col.strip())
    df = _fill_missing_values(df)
    df, _ = encode_categorical_columns(df, save_encoders=True)

    os.makedirs(os.path.dirname(cleaned_path), exist_ok=True)
    df.to_csv(cleaned_path, index=False)
    return df


def load_cleaned_data(cleaned_path: str = None) -> pd.DataFrame:
    """Load the processed cleaned dataset."""
    cleaned_path = cleaned_path or CLEANED_DATA_PATH
    if not os.path.exists(cleaned_path):
        raise FileNotFoundError(f'Cleaned data file not found at {cleaned_path}')
    return pd.read_csv(cleaned_path)


if __name__ == '__main__':
    cleaned_df = prepare_cleaned_dataset()
    print('Cleaned dataset saved to', CLEANED_DATA_PATH)
    print('Shape:', cleaned_df.shape)
