from pathlib import Path
import pandas as pd
import requests


def fetch_aqi_data(
    latitude: float = 21.25,
    longitude: float = 81.63,
    past_days: int = 30,
    forecast_days: int = 1,
    output_csv: str = "data_aqi.csv",
) -> pd.DataFrame:
  url = (
      "https://air-quality-api.open-meteo.com/v1/air-quality"
      f"?latitude={latitude}&longitude={longitude}"
      "&hourly=pm10,pm2_5,carbon_monoxide,nitrogen_dioxide,ozone"
      f"&past_days={past_days}&forecast_days={forecast_days}"
  )

  response = requests.get(url, timeout=30)
  response.raise_for_status()
  payload = response.json()

  hourly = payload.get("hourly", {})
  df = pd.DataFrame(hourly)
  if df.empty:
    raise ValueError("No hourly air quality rows returned by the API.")

  Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
  df.to_csv(output_csv, index=False)
  return df


def main() -> None:
  df = fetch_aqi_data()
  print("Saved rows:", len(df))
  print(df.head())


if __name__ == "__main__":
  main()