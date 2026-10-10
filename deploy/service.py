"""Forecast service: stores readings, rebuilds features and calls the deployed models.

Readings arrive through the data interface (one row per corridor and hour,
as the camera system would supply them). They are validated with the same
rules as the cleaning stage and stored in SQLite. Each forecast request:
  1. reads the last 70 days of readings and rainfall from the store
  2. builds the corridor x hour grid up to the end of tomorrow; past gaps are
     imputed exactly as in training, future cells stay empty
  3. engineers the same features as in training
  4. calls the deployed models: the intraday model from the latest complete
     hour, and the next-day model for tomorrow. If today's readings are not
     yet complete, the remaining hours are filled with the day-type profile
     for the purpose of the next-day forecast only.
"""
from __future__ import annotations

import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from htf import cleaning as CL
from htf import config as C
from htf import data_sources as DS
from htf import features as F
from htf.quality import SPEED_MAX, SPEED_MIN

from .actions import actions, band

HISTORY_DAYS = 70
SCHEMA = """
CREATE TABLE IF NOT EXISTS readings (
    corridor_id TEXT NOT NULL, timestamp TEXT NOT NULL, avg_speed_kmh REAL,
    vehicle_count REAL, source TEXT, received_at TEXT,
    PRIMARY KEY (corridor_id, timestamp));
CREATE TABLE IF NOT EXISTS weather (
    timestamp TEXT PRIMARY KEY, rain_mm REAL NOT NULL, source TEXT, received_at TEXT);
"""


class ForecastService:
    def __init__(self, bundle_path: Path = C.DEPLOY_MODEL_DIR / "bundle.joblib",
                 db_path: Path = C.ROOT / "deploy" / "store.sqlite", seed_history: bool = True):
        self.bundle = joblib.load(bundle_path)
        self.models = self.bundle["models"]
        self.best = self.bundle["best"]
        self.names = C.corridor_table().set_index("corridor_id")["name"].to_dict()
        self.lookup = {CL._norm(n): k for k, n in self.names.items()}
        self.db_path = Path(db_path)
        self.lock = threading.Lock()
        with self._conn() as con:
            con.executescript(SCHEMA)
        if seed_history and self._count() == 0:
            self._seed()

    # ------------------------------------------------------------ storage
    def _conn(self):
        return sqlite3.connect(self.db_path, check_same_thread=False)

    def _count(self) -> int:
        with self._conn() as con:
            return con.execute("SELECT COUNT(*) FROM readings").fetchone()[0]

    def _seed(self):
        """Load the cleaned training history so forecasts can start immediately."""
        panel = pd.read_csv(C.PROCESSED_DIR / "panel_clean.csv", parse_dates=["timestamp"])
        now = datetime.utcnow().isoformat(timespec="seconds")
        r = panel[["corridor_id", "timestamp", "avg_speed_kmh", "vehicle_count"]].copy()
        r["timestamp"] = r["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
        r["source"], r["received_at"] = "history", now
        w = panel.drop_duplicates("timestamp")[["timestamp", "rain_mm"]].copy()
        w["timestamp"] = w["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
        w["source"], w["received_at"] = "history", now
        with self._conn() as con:
            con.executemany("INSERT OR REPLACE INTO readings VALUES (?,?,?,?,?,?)",
                            r.itertuples(index=False, name=None))
            con.executemany("INSERT OR REPLACE INTO weather VALUES (?,?,?,?)",
                            w.itertuples(index=False, name=None))

    # ------------------------------------------------------------ data interface
    def ingest_readings(self, readings: List[Dict], source: str = "camera") -> Dict:
        accepted, rejected = [], []
        for i, r in enumerate(readings):
            cid = r.get("corridor_id") or self.lookup.get(CL._norm(r.get("corridor", "")))
            if cid not in self.names:
                rejected.append({"index": i, "reason": "unknown corridor"})
                continue
            ts = CL.parse_timestamps(pd.Series([str(r.get("timestamp", ""))])).iloc[0]
            if pd.isna(ts) or ts.hour not in C.HOURS:
                rejected.append({"index": i, "reason": "timestamp missing or outside 06:00-19:00"})
                continue
            sp = r.get("avg_speed_kmh")
            if sp is not None and not (SPEED_MIN <= float(sp) <= SPEED_MAX):
                rejected.append({"index": i, "reason": f"speed outside {SPEED_MIN}-{SPEED_MAX} km/h"})
                continue
            if sp is None:
                rejected.append({"index": i, "reason": "speed missing"})
                continue
            cnt = r.get("vehicle_count")
            cnt = float(cnt) if cnt is not None and float(cnt) >= 0 else None
            accepted.append((cid, ts.strftime("%Y-%m-%d %H:%M:%S"), float(sp), cnt, source,
                             datetime.utcnow().isoformat(timespec="seconds")))
        with self.lock, self._conn() as con:
            con.executemany("INSERT OR REPLACE INTO readings VALUES (?,?,?,?,?,?)", accepted)
        return {"accepted": len(accepted), "rejected": rejected}

    def ingest_weather(self, rows: List[Dict], source: str = "forecast") -> Dict:
        data = []
        for r in rows:
            ts = CL.parse_timestamps(pd.Series([str(r["timestamp"])])).iloc[0]
            if pd.isna(ts) or float(r["rain_mm"]) < 0:
                continue
            data.append((ts.strftime("%Y-%m-%d %H:%M:%S"), float(r["rain_mm"]), source,
                         datetime.utcnow().isoformat(timespec="seconds")))
        with self.lock, self._conn() as con:
            con.executemany("INSERT OR REPLACE INTO weather VALUES (?,?,?,?)", data)
        return {"accepted": len(data)}

    # ------------------------------------------------------------ state
    def latest(self) -> Dict:
        with self._conn() as con:
            df = pd.read_sql("SELECT corridor_id, MAX(timestamp) AS ts FROM readings GROUP BY corridor_id", con)
        df["ts"] = pd.to_datetime(df["ts"])
        complete = df["ts"].min()                 # latest hour reported by every corridor
        return {"latest_reading": str(df["ts"].max()), "latest_complete_hour": str(complete),
                "corridors_reporting": int(len(df))}

    def _frames(self):
        """Feature frames: observed (future empty) and filled (for the next-day model)."""
        st = self.latest()
        t = pd.Timestamp(st["latest_complete_hour"])
        today = t.normalize()
        start = today - pd.Timedelta(days=HISTORY_DAYS)
        end = today + pd.Timedelta(days=1)
        with self._conn() as con:
            rd = pd.read_sql("SELECT corridor_id, timestamp, avg_speed_kmh, vehicle_count FROM readings "
                             "WHERE timestamp >= ?", con, params=(start.strftime("%Y-%m-%d"),))
            wx = pd.read_sql("SELECT timestamp, rain_mm FROM weather WHERE timestamp >= ?", con,
                             params=(start.strftime("%Y-%m-%d"),))
        rd["timestamp"] = pd.to_datetime(rd["timestamp"])
        wx["timestamp"] = pd.to_datetime(wx["timestamp"])
        days = pd.date_range(start, end, freq="D")
        grid = pd.MultiIndex.from_product(
            [C.CORRIDOR_IDS, (days.repeat(C.STEPS_PER_DAY)
                              + pd.to_timedelta(np.tile(C.HOURS, len(days)), "h"))],
            names=["corridor_id", "timestamp"])
        panel = rd.set_index(["corridor_id", "timestamp"]).reindex(grid).reset_index()
        panel["date"] = panel["timestamp"].dt.normalize()
        panel["hour"] = panel["timestamp"].dt.hour
        cal = DS.build_calendar(str(start.date()), str(end.date()))
        panel = panel.merge(cal[["date", "dow", "is_holiday", "holiday_name", "day_type"]], on="date")
        future = panel["timestamp"] > t
        panel["is_imputed"] = (panel["avg_speed_kmh"].isna() & ~future).astype(int)
        past = CL._impute(panel[~future].copy(), "avg_speed_kmh", None)
        past = CL._impute(past, "vehicle_count", None)
        panel = pd.concat([past, panel[future]]).sort_values(["corridor_id", "timestamp"])
        panel["is_outlier"] = 0
        panel["ci"] = np.clip(100 * (1 - panel["avg_speed_kmh"] / C.FREE_FLOW_SPEED_KMH), 0, 100)
        wx = wx.set_index("timestamp")["rain_mm"]
        panel["rain_mm"] = panel["timestamp"].map(wx).fillna(0.0)          # no forecast -> dry
        prev = (panel["timestamp"] - pd.Timedelta(hours=1)).map(wx)
        panel["rain_prev_mm"] = prev.fillna(0.0)
        panel = panel.reset_index(drop=True)
        observed = F.build_features(panel)
        # filled copy: today's unreported hours take the day-type profile
        filled = observed.copy()
        gap = filled["ci"].isna() & (filled["date"] == today)
        filled.loc[gap, "ci"] = filled.loc[gap, "ci_daytype_profile"]
        filled = F.build_features(filled.drop(columns=[c for c in filled.columns
                                                       if c.startswith("ci_") or c in
                                                       ("hour_sin", "hour_cos", "rain_any", "rain_x_peak")]))
        return observed, filled, t, today

    # ------------------------------------------------------------ forecasts
    def forecast(self) -> Dict:
        observed, filled, t, today = self._frames()
        tomorrow = today + pd.Timedelta(days=1)
        # next day
        rows = filled[filled["date"] == tomorrow].copy()
        m_day = self.models[self.best["day_ahead"]]
        rows["forecast"] = m_day.predict_day_ahead(rows, filled)
        # intraday from the latest complete hour
        intra = F.intraday_frame(observed, 6)
        irows = intra[(intra["date"] == today) & (intra["issue_hour"] == t.hour)].copy()
        if len(irows):
            m_int = self.models[self.best["intraday"]]
            irows["forecast"] = m_int.predict_intraday(irows, observed)
        today_obs = observed[(observed["date"] == today) & (observed["timestamp"] <= t)]
        return {"issue_time": t, "today": today, "tomorrow": tomorrow, "next_day": rows,
                "intraday": irows, "today_observed": today_obs}

    def payload(self) -> Dict:
        f = self.forecast()
        nd, it, obs = f["next_day"], f["intraday"], f["today_observed"]
        corridors = []
        for cid in C.CORRIDOR_IDS:
            d = nd[nd["corridor_id"] == cid].sort_values("hour")
            i = it[it["corridor_id"] == cid].sort_values("hour") if len(it) else it
            o = obs[obs["corridor_id"] == cid].sort_values("hour")
            am = d[d["hour"].between(*C.AM_PEAK)]["forecast"]
            pm = d[d["hour"].between(*C.PM_PEAK)]["forecast"]
            if len(i):                       # intraday model: next hour today
                nh, nh_label, nh_source = float(i["forecast"].iloc[0]), f"{int(i['hour'].iloc[0]):02d}:00", "intraday"
            else:                            # end of the day: first reading tomorrow
                nh = float(d["forecast"].iloc[0]) if len(d) else None
                nh_label, nh_source = f"{int(d['hour'].iloc[0]):02d}:00 tomorrow" if len(d) else None, "next_day"
            corridors.append({
                "corridor_id": cid, "name": self.names[cid],
                "latest_ci": float(o["ci"].iloc[-1]) if len(o) else None,
                "next_hour_ci": nh, "next_hour_band": band(nh) if nh is not None else None,
                "next_hour_label": nh_label, "next_hour_source": nh_source,
                "next_hours": [{"hour": int(h), "ci": round(float(v), 1)}
                               for h, v in zip(i.get("hour", []), i.get("forecast", []))],
                "tomorrow": [{"hour": int(h), "ci": round(float(v), 1)}
                             for h, v in zip(d["hour"], d["forecast"])],
                "today_observed": [{"hour": int(h), "ci": round(float(v), 1)}
                                   for h, v in zip(o["hour"], o["ci"])],
                "am_peak_max": round(float(am.max()), 1), "pm_peak_max": round(float(pm.max()), 1),
                "am_peak_band": band(am.max()), "pm_peak_band": band(pm.max()),
            })
        nd2 = nd.assign(corridor=nd["corridor_id"].map(self.names), ci=nd["forecast"],
                        date=f["tomorrow"].strftime("%a %d %b %Y"))
        nh_df = pd.DataFrame([{"corridor": c["name"], "ci": c["next_hour_ci"],
                               "hour": f["issue_time"].hour + 1}
                              for c in corridors
                              if c["next_hour_ci"] is not None and c["next_hour_source"] == "intraday"])
        rain_tomorrow = float(nd.drop_duplicates("timestamp")["rain_mm"].sum())
        return {
            "issue_time": str(f["issue_time"]), "tomorrow": str(f["tomorrow"].date()),
            "models": {"next_day": self.best["day_ahead"], "intraday": self.best["intraday"]},
            "trained_until": self.bundle["trained_until"],
            "rain_tomorrow_mm": rain_tomorrow,
            "corridors": corridors,
            "actions": actions(nd2, nh_df if len(nh_df) else pd.DataFrame(columns=["corridor", "ci", "hour"]),
                               rain_tomorrow),
        }
