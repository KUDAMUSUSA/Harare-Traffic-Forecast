"""Simulated camera feed for testing the data interface.

Generates corridor readings for the days after the training period with the
same calibrated generator, then posts them hour by hour to the running
service, together with the rainfall for the current and the next day (as a
weather forecast would provide it).

    python -m deploy.camera_simulator --days 2 --interval 2
    python -m deploy.camera_simulator --start 2025-07-01 --days 1 --until-hour 12

The readings are simulated; this script exists to test the interface that the
real camera system would use.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request

import joblib
import numpy as np
import pandas as pd

from htf import config as C
from htf import data_sources as DS
from htf import generator as G
from htf import integration as I


def simulate(start: str, days: int, seed: int = 7) -> tuple:
    bundle = joblib.load(C.DEPLOY_MODEL_DIR / "bundle.joblib")
    g = C.GeneratorConfig(**{k: tuple(v) if isinstance(v, list) else v
                             for k, v in bundle["generator_config"].items()})
    end = str((pd.Timestamp(start) + pd.Timedelta(days=days)).date())  # one extra day of rain
    cal = DS.build_calendar(start, end)
    rain = DS.standin_rainfall(start, end, seed=seed)
    rr = I.rain_for_readings(rain)
    fr = G.make_frame(cal, rr)
    truth = G.generate(fr, g, bundle["calibration"], seed=seed)
    truth = truth[truth["date"] < pd.Timestamp(start) + pd.Timedelta(days=days)]
    names = C.corridor_table().set_index("corridor_id")["name"]
    truth["corridor"] = truth["corridor_id"].map(names)
    rr["timestamp"] = rr["date"] + pd.to_timedelta(rr["hour"], "h")
    return truth, rr


def post(url: str, payload: dict, key: str = None) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json",
                                          **({"X-API-Key": key} if key else {})})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--start", default=None, help="first day (default: day after training)")
    ap.add_argument("--days", type=int, default=1)
    ap.add_argument("--interval", type=float, default=1.0, help="seconds between hourly batches")
    ap.add_argument("--until-hour", type=int, default=19)
    ap.add_argument("--api-key", default=None)
    a = ap.parse_args()
    bundle = joblib.load(C.DEPLOY_MODEL_DIR / "bundle.joblib")
    start = a.start or str((pd.Timestamp(bundle["trained_until"]) + pd.Timedelta(days=1)).date())
    truth, rain = simulate(start, a.days)
    for day, d in truth.groupby("date"):
        # weather forecast for today and tomorrow, posted at the start of the day
        w = rain[(rain["date"] >= day) & (rain["date"] <= day + pd.Timedelta(days=1))]
        post(f"{a.url}/api/weather", {"rows": [{"timestamp": str(t), "rain_mm": float(v)}
                                               for t, v in zip(w["timestamp"], w["rain_mm"])]}, a.api_key)
        for hour, h in d.groupby("hour"):
            if day == truth["date"].max() and hour > a.until_hour:
                break
            batch = [{"timestamp": str(t), "corridor": c, "avg_speed_kmh": round(float(s), 1),
                      "vehicle_count": float(n)}
                     for t, c, s, n in zip(h["timestamp"], h["corridor"], h["avg_speed_kmh"],
                                           h["vehicle_count"])]
            res = post(f"{a.url}/api/readings", {"readings": batch, "source": "camera-simulator"},
                       a.api_key)
            print(f"{day.date()} {hour:02d}:00  accepted {res['accepted']}, rejected {len(res['rejected'])}")
            time.sleep(a.interval)


if __name__ == "__main__":
    main()
