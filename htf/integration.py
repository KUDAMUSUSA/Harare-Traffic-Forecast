"""Integration of the traffic panel with the calendar and rainfall sources.

Matching keys
  * calendar and holidays: local date
  * rainfall: local hour. Open-Meteo labels precipitation by the END of the
    hour it fell in (the value at 08:00 is rain between 07:00 and 08:00). A
    camera reading labelled 07:00 covers 07:00-08:00, so it is matched to the
    rainfall value labelled 08:00. The previous hour's rain is kept as a
    separate feature.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def rain_for_readings(rain: pd.DataFrame) -> pd.DataFrame:
    """Return date, hour, rain_mm, rain_prev_mm aligned to reading hours."""
    r = rain[["timestamp", "rain_mm"]].copy()
    r["timestamp"] = pd.to_datetime(r["timestamp"]).dt.tz_localize(None)
    r = r.drop_duplicates("timestamp").set_index("timestamp").sort_index()
    full = pd.date_range(r.index.min().normalize(), r.index.max().normalize()
                         + pd.Timedelta(hours=23), freq="h")
    r = r.reindex(full)
    # Gaps in the weather record are treated as dry: ERA5 has no gaps, the
    # stand-in has none either; this guards against partial downloads.
    r["rain_mm"] = r["rain_mm"].fillna(0.0)
    reading_start = r.index - pd.Timedelta(hours=1)
    out = pd.DataFrame({"reading_ts": reading_start, "rain_mm": r["rain_mm"].to_numpy()})
    out["rain_prev_mm"] = out["rain_mm"].shift(1).fillna(0.0)
    out["date"] = out["reading_ts"].dt.normalize()
    out["hour"] = out["reading_ts"].dt.hour
    out = out[out["hour"].isin(C.HOURS)]
    return out[["date", "hour", "rain_mm", "rain_prev_mm"]].reset_index(drop=True)


def integrate(panel: pd.DataFrame, calendar: pd.DataFrame, rain: pd.DataFrame) -> pd.DataFrame:
    """Left-join calendar and rainfall onto the cleaned corridor panel."""
    rr = rain_for_readings(rain)
    out = panel.merge(calendar[["date", "dow", "is_holiday", "holiday_name", "day_type"]],
                      on="date", how="left", validate="many_to_one")
    out = out.merge(rr, on=["date", "hour"], how="left", validate="many_to_one")
    missing_cal = out["day_type"].isna().sum()
    missing_rain = out["rain_mm"].isna().sum()
    if missing_cal or missing_rain:
        raise ValueError(f"Integration left {missing_cal} rows without calendar and "
                         f"{missing_rain} without rainfall")
    out["rain_mm"] = out["rain_mm"].astype(float)
    return out.sort_values(["corridor_id", "timestamp"]).reset_index(drop=True)


def integration_checks(panel: pd.DataFrame) -> dict:
    expected = len(C.CORRIDOR_IDS) * len(pd.date_range(C.START_DATE, C.END_DATE)) * C.STEPS_PER_DAY
    return {
        "rows": int(len(panel)),
        "expected_rows": int(expected),
        "unique_keys": int(panel[["corridor_id", "timestamp"]].drop_duplicates().shape[0]),
        "holiday_rows": int(panel["is_holiday"].sum()),
        "wet_reading_rows": int((panel["rain_mm"] >= 0.1).sum()),
        "total_rain_mm_on_grid": float(panel.drop_duplicates(["timestamp"])["rain_mm"].sum()),
    }
