from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

FEATURES = [
    "pm2_5",
    "pm10",
    "ozone",
    "nitrogen_dioxide",
    "hour",
    "pm2_5_lag1",
    "pm2_5_lag3",
    "pm10_lag1",
    "pm2_5_diff1",
    "pm2_5_roll6_mean",
    "pm2_5_roll6_std",
]


def build_features(df: pd.DataFrame, threshold: float = 60.0) -> pd.DataFrame:
  out = df.copy()
  out["time"] = pd.to_datetime(out["time"])
  out = out.sort_values("time").reset_index(drop=True)
  out["hour"] = out["time"].dt.hour
  out["pm2_5_lag1"] = out["pm2_5"].shift(1)
  out["pm2_5_lag3"] = out["pm2_5"].shift(3)
  out["pm10_lag1"] = out["pm10"].shift(1)
  out["pm2_5_diff1"] = out["pm2_5"] - out["pm2_5_lag1"]
  out["pm2_5_roll6_mean"] = out["pm2_5"].rolling(window=6).mean()
  out["pm2_5_roll6_std"] = out["pm2_5"].rolling(window=6).std()
  out["target_3h"] = (out["pm2_5"].shift(-3) > threshold).astype(int)
  return out[FEATURES + ["target_3h"]].dropna().copy()


def main(
    data_path: str = "data_aqi.csv", model_out: str = "model_3h.joblib"
) -> None:
  raw_df = pd.read_csv(data_path)
  dataset = build_features(raw_df)

  X = dataset[FEATURES]
  y = dataset["target_3h"]
  split_idx = int(len(dataset) * 0.8)

  X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
  y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

  model = RandomForestClassifier(
      n_estimators=150, max_depth=8, random_state=42
  )
  model.fit(X_train, y_train)

  preds = model.predict(X_test)
  print("Accuracy:", round(accuracy_score(y_test, preds), 4))
  print("F1 (Class 1):", round(f1_score(y_test, preds, zero_division=0), 4))
  print(
      "Precision (1):", round(precision_score(y_test, preds, zero_division=0), 4)
  )
  print("Recall (1):", round(recall_score(y_test, preds, zero_division=0), 4))

  Path(model_out).parent.mkdir(parents=True, exist_ok=True)
  joblib.dump(
      {"model": model, "features": FEATURES, "threshold": 60.0}, model_out
  )
  print(f"Saved model to {model_out}")


if __name__ == "__main__":
  main()