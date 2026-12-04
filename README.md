# realtime-aqi-forecaster# Real-Time Air Quality & 3-Hour PM2.5 Risk Forecaster

An end-to-end machine learning pipeline that ingests hourly air quality data from the **Open-Meteo API**, engineers time-lagged and rolling window features, and forecasts whether **PM2.5 will exceed 60 µg/m³ 3 hours ahead**.

## Architecture & Workflow
- `src/ingest.py` — Fetches historical and live hourly air quality metrics (`pm10`, `pm2_5`, `carbon_monoxide`, `nitrogen_dioxide`, `ozone`) from Open-Meteo and exports `data_aqi.csv`.
- `src/train.py` — Builds lag, first-difference, and 6-hour rolling features (`pm2_5_roll6_mean`, `pm2_5_roll6_std`), splits data chronologically (80/20) to prevent data leakage, trains a `RandomForestClassifier`, and saves the model artifact (`model_3h.joblib`).
- `src/predict.py` — Pulls recent hourly data, computes matching inference features, loads `model_3h.joblib`, and returns a 3-hour high-PM2.5 alert with probability.

## Model Comparison (3-Hour Ahead Forecast)
Evaluated on a chronological holdout split using engineered time & rolling features:

| Model | Accuracy | F1 (Class 1) | Precision (1) | Recall (1) |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression (Scaled) | 0.8108 | 0.8462 | 0.7938 | 0.9059 |
| Random Forest (Engineered Features) | 0.8311 | 0.8603 | 0.8191 | 0.9059 |

## Tech Stack
- **Language & ML:** Python, Pandas, Scikit-learn, Joblib
- **Data Source:** Open-Meteo Air Quality API
- **Workflow & Tooling:** Git, GitHub, VS Code, Google Colab