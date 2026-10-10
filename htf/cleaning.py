"""Cleaning and preprocessing of the raw corridor feed.

Steps, in order:
  1. standardise corridor names against the master list
  2. parse timestamps written in different formats; keep 06:00-19:00, Jan-Jun
  3. remove exact duplicates, then repeated keys (first transmission kept)
  4. set physically impossible speeds and negative counts to missing
  5. rebuild the complete corridor x hour grid so gaps become explicit
  6. impute gaps: linear interpolation for gaps of up to 2 hours within a
     day; longer gaps use the median of the same corridor, hour and day type
     over the previous 28 days (past data only, so no leakage)
  7. flag statistical outliers without removing them (they are often real
     incidents, which the forecasts must learn to live with)
  8. compute the congestion index CI = 100 * (1 - speed / 60), clipped 0-100
"""
from __future__ import annotations

import re
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from . import config as C
from .quality import SPEED_MAX, SPEED_MIN

MAX_INTERP_GAP = 2
PROFILE_WINDOW_DAYS = 28
OUTLIER_Z = 5.0


def _norm(s: str) -> str:
    s = re.sub(r"\s+", " ", str(s)).strip().lower()
    s = re.sub(r"\brd\b", "road", s)
    s = re.sub(r"\bave\b", "avenue", s)
    return s


def standardise_corridors(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    table = C.corridor_table()
    lookup = {_norm(n): cid for n, cid in zip(table["name"], table["corridor_id"])}
    ids = df["corridor"].map(lambda s: lookup.get(_norm(s)))
    unknown = int(ids.isna().sum())
    out = df.assign(corridor_id=ids).dropna(subset=["corridor_id"])
    return out, unknown


def parse_timestamps(s: pd.Series) -> pd.Series:
    clean = (s.astype(str).str.strip()
             .str.replace(r"\+\d{2}:\d{2}$", "", regex=True)     # local offset (+02:00)
             .str.replace("T", " ", regex=False)
             .str.replace("/", "-", regex=False))
    return pd.to_datetime(clean, format="mixed", errors="coerce").dt.floor("h")


def day_group(day_type: pd.Series) -> pd.Series:
    return day_type.replace({"holiday": "sunday"})


def clean(raw: pd.DataFrame, calendar: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    log: Dict[str, int] = {"rows_in": int(len(raw))}
    df, log["unknown_corridor_rows"] = standardise_corridors(raw)

    df = df.assign(timestamp=parse_timestamps(df["timestamp"]))
    log["unparseable_timestamps"] = int(df["timestamp"].isna().sum())
    df = df.dropna(subset=["timestamp"])
    in_window = (df["timestamp"] >= C.START_DATE) & \
                (df["timestamp"] < pd.Timestamp(C.END_DATE) + pd.Timedelta(days=1)) & \
                df["timestamp"].dt.hour.isin(C.HOURS)
    log["out_of_window_rows"] = int((~in_window).sum())
    df = df[in_window]

    before = len(df)
    df = df.drop_duplicates(subset=["timestamp", "corridor_id", "avg_speed_kmh",
                                    "vehicle_count", "camera_status"])
    log["exact_duplicates_removed"] = before - len(df)
    before = len(df)
    df = df.sort_values("ingest_id").drop_duplicates(["timestamp", "corridor_id"], keep="first")
    log["key_duplicates_removed"] = before - len(df)

    bad_speed = (df["avg_speed_kmh"] < SPEED_MIN) | (df["avg_speed_kmh"] > SPEED_MAX)
    log["impossible_speeds_set_missing"] = int(bad_speed.sum())
    df.loc[bad_speed, "avg_speed_kmh"] = np.nan
    bad_count = df["vehicle_count"] < 0
    df.loc[bad_count, "vehicle_count"] = np.nan

    # complete grid
    grid = pd.MultiIndex.from_product(
        [C.CORRIDOR_IDS, pd.date_range(C.START_DATE, C.END_DATE, freq="D")
         .repeat(C.STEPS_PER_DAY) + pd.to_timedelta(np.tile(C.HOURS, len(C.date_index())), "h")],
        names=["corridor_id", "timestamp"])
    panel = (df.set_index(["corridor_id", "timestamp"])[["avg_speed_kmh", "vehicle_count"]]
             .reindex(grid).reset_index())
    panel["date"] = panel["timestamp"].dt.normalize()
    panel["hour"] = panel["timestamp"].dt.hour
    panel = panel.merge(calendar[["date", "day_type"]], on="date", how="left")
    log["missing_speed_after_grid"] = int(panel["avg_speed_kmh"].isna().sum())
    panel["is_imputed"] = panel["avg_speed_kmh"].isna().astype(int)

    panel = _impute(panel, "avg_speed_kmh", log)
    panel = _impute(panel, "vehicle_count", None)
    panel["vehicle_count"] = panel["vehicle_count"].round()

    # outlier flag (robust z-score within corridor, hour and day group)
    grp = [panel["corridor_id"], panel["hour"], day_group(panel["day_type"])]
    med = panel.groupby(grp)["avg_speed_kmh"].transform("median")
    mad = panel.groupby(grp)["avg_speed_kmh"].transform(lambda x: (x - x.median()).abs().median())
    z = 0.6745 * (panel["avg_speed_kmh"] - med) / mad.replace(0, np.nan)
    panel["is_outlier"] = (z.abs() > OUTLIER_Z).fillna(False).astype(int)
    log["outliers_flagged"] = int(panel["is_outlier"].sum())

    panel["ci"] = np.clip(100 * (1 - panel["avg_speed_kmh"] / C.FREE_FLOW_SPEED_KMH), 0, 100)
    log["rows_out"] = int(len(panel))
    panel = panel.drop(columns=["day_type"])
    return panel.sort_values(["corridor_id", "timestamp"]).reset_index(drop=True), log


def _impute(panel: pd.DataFrame, col: str, log) -> pd.DataFrame:
    panel = panel.sort_values(["corridor_id", "timestamp"]).copy()
    miss = panel[col].isna()
    # length of each run of missing values within corridor-day
    run_id = (~miss).groupby([panel["corridor_id"], panel["date"]]).cumsum()
    run_len = miss.groupby([panel["corridor_id"], panel["date"], run_id]).transform("sum")
    # interior short gaps: linear interpolation within the day
    interp = panel.groupby(["corridor_id", "date"])[col].transform(
        lambda x: x.interpolate(limit_area="inside"))
    short = miss & (run_len <= MAX_INTERP_GAP) & interp.notna()
    panel.loc[short, col] = interp[short]

    # remaining gaps: past 28-day median for the same corridor, hour and day group
    remaining = panel[col].isna()
    if remaining.any():
        panel["_grp"] = day_group(panel["day_type"])
        for idx in panel.index[remaining]:
            r = panel.loc[idx]
            lo = r["date"] - pd.Timedelta(days=PROFILE_WINDOW_DAYS)
            hist = panel[(panel["corridor_id"] == r["corridor_id"]) & (panel["hour"] == r["hour"])
                         & (panel["date"] < r["date"])]
            same = hist[(hist["_grp"] == r["_grp"]) & (hist["date"] >= lo)][col].dropna()
            if len(same) == 0:
                same = hist[hist["_grp"] == r["_grp"]][col].dropna()
            if len(same) == 0:                            # first days of the series
                same = panel[(panel["corridor_id"] == r["corridor_id"])
                             & (panel["hour"] == r["hour"])][col].dropna()
            panel.at[idx, col] = float(same.median())
        panel = panel.drop(columns="_grp")
    if log is not None:
        log["imputed_by_interpolation"] = int(short.sum())
        log["imputed_by_profile"] = int(remaining.sum())
    return panel
