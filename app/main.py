from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.predict import predict_3h_alert

app = FastAPI(
    title="Real-Time AQI & 3-Hour PM2.5 Risk Forecaster API",
    description=(
        "Forecasts whether PM2.5 will exceed 60 µg/m³ 3 hours ahead using live"
        " Open-Meteo data."
    ),
    version="1.0.0",
)


class ForecastResponse(BaseModel):
  timestamp: str
  pm2_5_threshold: float
  high_pm25_3h_alert: int
  probability_high_pm25_3h: float


@app.get("/health")
def health_check() -> dict[str, str]:
  return {"status": "ok"}


@app.get("/predict", response_model=ForecastResponse)
def get_3h_forecast(model_path: str = "model_3h.joblib") -> ForecastResponse:
  try:
    result = predict_3h_alert(model_path=model_path)
    return ForecastResponse(**result)
  except FileNotFoundError as exc:
    raise HTTPException(
        status_code=404, detail=f"Model artifact not found: {exc}"
    ) from exc
  except Exception as exc:
    raise HTTPException(status_code=500, detail=str(exc)) from exc