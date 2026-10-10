"""FastAPI application: data interface for the camera system and the dashboard.

Run:   uvicorn deploy.app:app --port 8000      then open http://localhost:8000

Endpoints
  GET  /                      dashboard
  GET  /api/health            service status, models, latest reading
  GET  /api/corridors         master list of corridors
  POST /api/readings          hourly corridor readings from the camera system
  POST /api/weather           rainfall (observed or forecast) per reading hour
  GET  /api/forecast          next-hour, peak-period and next-day forecasts with actions
Set the environment variable HTF_API_KEY to require an X-API-Key header on POST.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from htf import config as C

from .service import ForecastService

app = FastAPI(title="Harare corridor congestion forecasts", version="1.0")
STATIC = Path(__file__).parent / "static"
_service: Optional[ForecastService] = None


def service() -> ForecastService:
    global _service
    if _service is None:
        _service = ForecastService(db_path=Path(os.environ.get("HTF_DB", C.ROOT / "deploy" / "store.sqlite")))
    return _service


def check_key(x_api_key: Optional[str] = Header(default=None)):
    expected = os.environ.get("HTF_API_KEY")
    if expected and x_api_key != expected:
        raise HTTPException(status_code=401, detail="invalid API key")


class Reading(BaseModel):
    timestamp: str = Field(..., examples=["2025-07-01 07:00:00"])
    corridor_id: Optional[str] = Field(None, examples=["C01"])
    corridor: Optional[str] = Field(None, examples=["Borrowdale Road"])
    avg_speed_kmh: Optional[float] = Field(None, examples=[28.4])
    vehicle_count: Optional[float] = Field(None, examples=[3120])


class ReadingBatch(BaseModel):
    readings: List[Reading]
    source: str = "camera"


class Weather(BaseModel):
    timestamp: str
    rain_mm: float


class WeatherBatch(BaseModel):
    rows: List[Weather]
    source: str = "forecast"


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


@app.get("/")
def dashboard():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    s = service()
    return {"status": "ok", "models": s.best, "trained_until": s.bundle["trained_until"],
            "rain_source_at_training": s.bundle["rain_source"], **s.latest()}


@app.get("/api/corridors")
def corridors():
    return C.CORRIDORS


@app.post("/api/readings", dependencies=[Depends(check_key)])
def post_readings(batch: ReadingBatch):
    return service().ingest_readings([r.model_dump() for r in batch.readings], batch.source)


@app.post("/api/weather", dependencies=[Depends(check_key)])
def post_weather(batch: WeatherBatch):
    return service().ingest_weather([r.model_dump() for r in batch.rows], batch.source)


@app.get("/api/forecast")
def forecast():
    return JSONResponse(_clean(service().payload()))
