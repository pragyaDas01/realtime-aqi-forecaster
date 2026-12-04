import pandas as pd
from src.predict import prepare_latest_features
from src.train import FEATURES, build_features


def _sample_hourly_df(rows: int = 15) -> pd.DataFrame:
  timestamps = pd.date_range("2026-11-01 00:00:00", periods=rows, freq="h")
  return pd.DataFrame({
      "time": timestamps,
      "pm2_5": [35.0 + (i % 6) * 8.0 for i in range(rows)],
      "pm10": [60.0 + (i % 6) * 10.0 for i in range(rows)],
      "carbon_monoxide": [400.0 + i * 5.0 for i in range(rows)],
      "nitrogen_dioxide": [20.0 + (i % 4) * 3.0 for i in range(rows)],
      "ozone": [45.0 + (i % 5) * 2.0 for i in range(rows)],
  })


def test_build_features_columns_and_no_nan():
  df = _sample_hourly_df(rows=15)
  dataset = build_features(df, threshold=60.0)

  assert not dataset.empty
  assert set(FEATURES + ["target_3h"]).issubset(dataset.columns)
  assert not dataset[FEATURES + ["target_3h"]].isna().any().any()
  assert set(dataset["target_3h"].unique()).issubset({0, 1})


def test_prepare_latest_features_returns_single_row():
  df = _sample_hourly_df(rows=15)
  latest_X, ts = prepare_latest_features(df, FEATURES)

  assert latest_X.shape == (1, len(FEATURES))
  assert list(latest_X.columns) == FEATURES
  assert not latest_X.isna().any().any()
  assert isinstance(ts, str) and len(ts) > 0