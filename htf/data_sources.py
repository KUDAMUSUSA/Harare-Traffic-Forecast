"""Acquisition of the real inputs: calendar, public holidays and rainfall.

Real inputs (Chapter 1, section 1.8):
  * the 2025 calendar (day of week)
  * Zimbabwe public holidays, from the maintained `holidays` package, which
    applies the Public Holidays and Prohibition of Business Act rules,
    including Sunday holidays observed on the Monday
  * hourly rainfall for the Harare grid cell from the Open-Meteo historical
    weather API (ERA5 reanalysis), which is free for non-commercial use under
    a CC BY 4.0 licence

Raw downloads are cached in data/raw so that the study can be rerun offline
and every run uses identical inputs.
"""
from __future__ import annotations

import json
import logging
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

log = logging.getLogger(__name__)

OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
RAIN_CACHE = C.RAW_DIR / "rainfall_open_meteo_hourly.csv"
STANDIN_RAIN = C.RAW_DIR / "rainfall_standin_hourly.csv"
HOLIDAY_FILE = C.RAW_DIR / "holidays_zimbabwe.csv"


# --------------------------------------------------------------------------
# Calendar and holidays
# --------------------------------------------------------------------------
def load_holidays(start: str = C.START_DATE, end: str = C.END_DATE) -> pd.DataFrame:
    """Return the Zimbabwe public holidays between start and end."""
    import holidays

    years = range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1)
    zw = holidays.country_holidays("ZW", years=years)
    rows = [{"date": pd.Timestamp(d), "holiday_name": n} for d, n in sorted(zw.items())]
    df = pd.DataFrame(rows)
    df = df[(df["date"] >= start) & (df["date"] <= end)].reset_index(drop=True)
    if (start, end) == (C.START_DATE, C.END_DATE):     # keep the raw file for the study period
        df.to_csv(HOLIDAY_FILE, index=False)
    return df


def build_calendar(start: str = C.START_DATE, end: str = C.END_DATE) -> pd.DataFrame:
    """One row per day with day-of-week, holiday flag and day type."""
    days = pd.DataFrame({"date": pd.date_range(start, end, freq="D")})
    hol = load_holidays(start, end)
    days = days.merge(hol, on="date", how="left")
    days["is_holiday"] = days["holiday_name"].notna().astype(int)
    days["dow"] = days["date"].dt.dayofweek               # Monday = 0
    days["day_type"] = np.select(
        [days["is_holiday"] == 1, days["dow"] == 6, days["dow"] == 5, days["dow"] == 4],
        ["holiday", "sunday", "saturday", "friday"],
        default="weekday",
    )
    return days


# --------------------------------------------------------------------------
# Rainfall
# --------------------------------------------------------------------------
def fetch_open_meteo(start: str = C.START_DATE, end: str = C.END_DATE,
                     lat: float = C.HARARE_LAT, lon: float = C.HARARE_LON,
                     timeout: int = 60) -> pd.DataFrame:
    """Download hourly precipitation (mm, preceding hour) in local time."""
    params = {
        "latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
        "hourly": "precipitation", "timezone": C.TIMEZONE,
    }
    url = f"{OPEN_METEO_URL}?{urllib.parse.urlencode(params)}"
    log.info("Downloading rainfall from %s", url)
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    df = pd.DataFrame({
        "timestamp": pd.to_datetime(payload["hourly"]["time"]),
        "rain_mm": payload["hourly"]["precipitation"],
    })
    df["source"] = "open-meteo-era5"
    return df


def standin_rainfall(start: str = C.START_DATE, end: str = C.END_DATE,
                     seed: int = 7) -> pd.DataFrame:
    """Stand-in hourly rainfall used ONLY when Open-Meteo cannot be reached.

    It reproduces the Harare seasonal cycle (wet January-March, dry May-June)
    and the afternoon timing of convective storms, but it is not observed
    data. Results produced with it must not be reported as final.
    """
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start, pd.Timestamp(end) + pd.Timedelta(hours=23), freq="h")
    # probability that a day is wet, and mean wet-day total (mm), by month
    p_wet = {1: 0.55, 2: 0.50, 3: 0.38, 4: 0.15, 5: 0.05, 6: 0.02,
             7: 0.02, 8: 0.02, 9: 0.05, 10: 0.15, 11: 0.40, 12: 0.55}
    wet_total = {1: 11.0, 2: 11.0, 3: 9.0, 4: 7.0, 5: 4.0, 6: 3.0,
                 7: 3.0, 8: 3.0, 9: 4.0, 10: 7.0, 11: 10.0, 12: 11.0}
    hour_w = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1.5, 2, 3, 5, 7, 8, 8, 7, 5, 3, 2, 1.5, 1, 1.0])
    hour_w = hour_w / hour_w.sum()
    rain = np.zeros(len(ts))
    days = pd.date_range(start, end, freq="D")
    wet_prev = False
    for i, d in enumerate(days):
        p = p_wet[d.month] * (1.3 if wet_prev else 0.85)
        wet = rng.random() < min(p, 0.95)
        wet_prev = wet
        if not wet:
            continue
        total = rng.gamma(0.8, wet_total[d.month] / 0.8)
        n_hours = int(rng.integers(1, 5))
        start_h = int(rng.choice(24, p=hour_w))
        weights = rng.dirichlet(np.ones(n_hours))
        for k in range(n_hours):
            h = (start_h + k) % 24
            rain[i * 24 + h] += total * weights[k]
    df = pd.DataFrame({"timestamp": ts, "rain_mm": np.round(rain, 1)})
    df["source"] = "stand-in"
    return df


def load_rainfall(offline: bool = False, refresh: bool = False) -> pd.DataFrame:
    """Return hourly rainfall, from cache, Open-Meteo, or the stand-in series."""
    if not offline:
        if RAIN_CACHE.exists() and not refresh:
            df = pd.read_csv(RAIN_CACHE, parse_dates=["timestamp"])
            log.info("Loaded cached Open-Meteo rainfall (%d rows)", len(df))
            return df
        try:
            df = fetch_open_meteo()
            df.to_csv(RAIN_CACHE, index=False)
            return df
        except Exception as exc:  # network blocked, API down
            log.warning("Open-Meteo unavailable (%s); falling back to stand-in rainfall", exc)
    df = standin_rainfall()
    df.to_csv(STANDIN_RAIN, index=False)
    log.warning("USING STAND-IN RAINFALL - results are for testing only")
    return df


def rainfall_climatology(rain: pd.DataFrame, upto: pd.Timestamp) -> pd.DataFrame:
    """Mean rain by month and hour from data before `upto` (for the
    'rain unknown' experiment). Months with no history use the overall mean."""
    hist = rain[rain["timestamp"] < upto].copy()
    hist["month"] = hist["timestamp"].dt.month
    hist["hour"] = hist["timestamp"].dt.hour
    clim = hist.groupby(["month", "hour"])["rain_mm"].mean().rename("rain_clim").reset_index()
    return clim


def write_source_manifest(path: Path, rain: pd.DataFrame) -> None:
    manifest = {
        "rainfall_source": str(rain["source"].iloc[0]),
        "rainfall_rows": int(len(rain)),
        "rainfall_url": OPEN_METEO_URL,
        "grid_cell": [C.HARARE_LAT, C.HARARE_LON],
        "holidays_source": "python-holidays package, country code ZW",
    }
    path.write_text(json.dumps(manifest, indent=2))
