# ESG Risk Analytics Dashboard

A complete end-to-end ESG intelligence dashboard project built with Python, Streamlit, Scikit-learn, XGBoost, Plotly, and SHAP.

## Project Overview

This repository delivers a professional ESG risk analytics solution for S&P 500 companies using the `SP 500 ESG Risk Ratings.csv` dataset. It includes:
- Data cleaning and preprocessing
- Exploratory data analysis (EDA)
- Regression modeling with Random Forest and XGBoost
- Feature importance and SHAP explainability
- An interactive Streamlit dashboard for ESG prediction and analytics

## Architecture

Project structure:

```
esg_dashboard/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── models/
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   ├── predict.py
│   ├── visualization.py
├── assets/
```

## Installation

1. Navigate to the project folder:
   ```bash
   cd "c:\Users\shivi\OneDrive\Desktop\esg_dashboard"
   ```
2. Create a virtual environment:
   ```bash
   python -m venv .venv
   .\.venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Preprocess data

Run the preprocessing module to clean the raw CSV and save the cleaned dataset:
```bash
python -c "from src.preprocessing import prepare_cleaned_dataset; prepare_cleaned_dataset()"
```

### Train the model

Train the regression models and save the best model:
```bash
python -c "from src.train import train_models; print(train_models())"
```

### Launch the dashboard

Start the Streamlit app:
```bash
streamlit run app.py
```

## Machine Learning Methodology

- Data is cleaned by filling numeric missing values with the median and categorical missing values with the mode.
- Categorical variables are encoded with `LabelEncoder`.
- Two regression algorithms are trained:
  - `RandomForestRegressor`
  - `XGBRegressor`
- Model performance is evaluated using:
  - Mean Absolute Error (MAE)
  - Root Mean Squared Error (RMSE)
  - R² score
- SHAP is used for model explainability to identify the most impactful ESG predictors.

## Deployment
### Streamlit Cloud
- Push the repository to GitHub.
- Connect the GitHub repo to Streamlit Cloud.
- Set the main file to `app.py`.
- Install dependencies from `requirements.txt`.

### Render
- Push the repository to GitHub.
- Create a new Web Service on Render.
- Set the build command to:
  ```bash
  pip install -r requirements.txt
  ```
- Set the start command to:
  ```bash
  streamlit run app.py
  ```
## Notes
- The cleaned dataset is saved to `data/processed/cleaned_esg.csv`.
- The final production model is saved to `models/esg_model.pkl`.
- Use the `app.py` dashboard to explore ESG analytics, filter sectors, and predict ESG risk scores interactively.
