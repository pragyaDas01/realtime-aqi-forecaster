import joblib
import pandas as pd
import requests


def fetch_recent_aqi(
    latitude: float = 21.25, longitude: float = 81.63, past_days: int = 2
) -> pd.DataFrame:
  url = (
      "https://air-quality-api.open-meteo.com/v1/air-quality"
      f"?latitude={latitude}&longitude={longitude}"
      "&hourly=pm10,pm2_5,carbon_monoxide,nitrogen_dioxide,ozone"
      f"&past_days={past_days}&forecast_days=1"
  )
  response = requests.get(url, timeout=30)
  response.raise_for_status()
  payload = response.json()
  df = pd.DataFrame(payload.get("hourly", {}))
  if df.empty:
    raise ValueError("No hourly data returned from Open-Meteo.")
  return df


def prepare_latest_features(df: pd.DataFrame, feature_cols: list[str]) -> tuple[pd.DataFrame, str]:
  work = df.copy()
  work["time"] = pd.to_datetime(work["time"])
  work = work.sort_values("time").dropna().reset_index(drop=True)

  work["hour"] = work["time"].dt.hour
  work["pm2_5_lag1"] = work["pm2_5"].shift(1)
  work["pm2_5_lag3"] = work["pm2_5"].shift(3)
  work["pm10_lag1"] = work["pm10"].shift(1)
  work["pm2_5_diff1"] = work["pm2_5"] - work["pm2_5_lag1"]
  work["pm2_5_roll6_mean"] = work["pm2_5"].rolling(window=6).mean()
  work["pm2_5_roll6_std"] = work["pm2_5"].rolling(window=6).std()

  valid = work.dropna(subset=feature_cols)
  if valid.empty:
    raise ValueError("Not enough valid rows to compute lag/rolling features.")

  latest_row = valid.iloc[[-1]]
  latest_timestamp = str(latest_row["time"].iloc[0])
  return latest_row[feature_cols], latest_timestamp


def predict_3h_alert(model_path: str = "model_3h.joblib") -> dict:
  artifact = joblib.load(model_path)
  model = artifact["model"]
  features = artifact["features"]
  threshold = artifact.get("threshold", 60.0)

  raw_df = fetch_recent_aqi()
  X_latest, ts = prepare_latest_features(raw_df, features)

  prob_high = float(model.predict_proba(X_latest)[0][1])
  alert = int(prob_high >= 0.5)

  return {
      "timestamp": ts,
      "pm2_5_threshold": threshold,
      "high_pm25_3h_alert": alert,
      "probability_high_pm25_3h": round(prob_high, 4),
  }


if __name__ == "__main__":
  result = predict_3h_alert()
  print("Live 3-Hour Forecast Result:", result)