"""Data quality assessment of the raw camera-style feed.

Six dimensions are checked: completeness, validity, uniqueness, consistency,
conformity of formats, and coverage of the expected corridor-hour grid.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import config as C

ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")
SPEED_MIN, SPEED_MAX = 2.0, 120.0


def assess(raw: pd.DataFrame) -> pd.DataFrame:
    n = len(raw)
    master = set(C.corridor_table()["name"])
    ts_ok = raw["timestamp"].astype(str).str.match(ISO_RE)
    parsed = pd.to_datetime(raw["timestamp"].astype(str).str.strip()
                            .str.replace(r"\+\d{2}:\d{2}$", "", regex=True)
                            .str.replace("T", " ", regex=False).str.replace("/", "-", regex=False),
                            format="mixed", errors="coerce").dt.floor("h")
    name_ok = raw["corridor"].isin(master)
    speed = raw["avg_speed_kmh"]
    from .cleaning import _norm
    key = pd.DataFrame({"ts": parsed, "c": raw["corridor"].map(_norm)})
    expected = len(C.CORRIDOR_IDS) * len(C.date_index()) * C.STEPS_PER_DAY
    present = key.drop_duplicates().shape[0]
    rows = [
        ("Completeness", "Missing average speed", int(speed.isna().sum())),
        ("Completeness", "Missing vehicle count", int(raw["vehicle_count"].isna().sum())),
        ("Coverage", "Expected corridor-hour cells absent from feed", int(expected - present)),
        ("Validity", f"Speed outside {SPEED_MIN:.0f}-{SPEED_MAX:.0f} km/h",
         int(((speed < SPEED_MIN) | (speed > SPEED_MAX)).sum())),
        ("Validity", "Negative vehicle count", int((raw["vehicle_count"] < 0).sum())),
        ("Uniqueness", "Exact duplicate rows",
         int(raw.drop(columns="ingest_id").duplicated().sum())),
        ("Uniqueness", "Repeated corridor-hour keys",
         int(key.duplicated().sum())),
        ("Conformity", "Timestamp not in ISO format", int((~ts_ok).sum())),
        ("Conformity", "Timestamp cannot be parsed", int(parsed.isna().sum())),
        ("Consistency", "Corridor name not in master list", int((~name_ok).sum())),
    ]
    out = pd.DataFrame(rows, columns=["dimension", "check", "count"])
    out["percent_of_rows"] = (100 * out["count"] / n).round(3)
    return out
