# Real-Time Air Quality & 3-Hour PM2.5 Risk Forecaster

[![ML Pipeline CI](https://github.com/pragyaDas01/realtime-aqi-forecaster/actions/workflows/ci.yml/badge.svg)](https://github.com/pragyaDas01/realtime-aqi-forecaster/actions/workflows/ci.yml)

An end-to-end machine learning pipeline that ingests hourly air quality data from the Open-Meteo API, constructs leak-free time-series features (lags, differences, and 6-hour rolling windows), and forecasts whether PM2.5 will exceed **60 µg/m³** 3 hours ahead.

## Project Structure

```text
realtime-aqi-forecaster/
├── .github/
│   └── workflows/
│       └── ci.yml            # Automated pytest CI workflow on push & PR to main
├── app/
│   └── main.py               # FastAPI inference endpoint with Pydantic schemas
├── src/
│   ├── __init__.py
│   ├── ingest.py             # Hourly air quality & weather data ingestion (Open-Meteo)
│   ├── train.py              # Feature engineering, chronological split, model training & evaluation
│   └── predict.py            # Live 3-hour PM2.5 risk inference pipeline
├── tests/
│   └── test_pipeline.py      # Unit tests for feature shapes, leakage prevention, and pipeline integrity
├── requirements.txt
└── README.md