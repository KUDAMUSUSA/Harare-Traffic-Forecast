"""Feature engineering.

All lag features respect the information available when a forecast is issued:
  * next-day forecast issued at 19:00 on day D-1: the whole of day D-1 is known
  * intraday forecast issued after the reading at hour t on day D: readings up
    to and including hour t on day D are known
Rainfall for the target hours is treated as known (a perfect weather
forecast) in the main experiment, and replaced by the monthly-hourly
climatology in the "rain unknown" experiment.
"""
from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from . import config as C

CALENDAR_FEATURES = ["hour", "hour_sin", "hour_cos", "is_friday", "is_saturday",
                     "is_sunday_or_holiday", "is_holiday", "is_am_peak", "is_pm_peak", "trend_day"]
RAIN_FEATURES = ["rain_mm", "rain_prev_mm", "rain_any", "rain_x_peak"]
LAG_FEATURES = ["ci_lag1d", "ci_lag7d", "ci_mean_lag1d", "ci_same_hour_mean7",
                "ci_same_dow_mean4w", "ci_daytype_profile"]
DAY_AHEAD_FEATURES = ["corridor_code"] + CALENDAR_FEATURES + RAIN_FEATURES + LAG_FEATURES
INTRADAY_EXTRA = ["horizon", "issue_hour", "ci_now", "ci_prev1", "anomaly_now", "anomaly_mean3"]
INTRADAY_FEATURES = DAY_AHEAD_FEATURES + INTRADAY_EXTRA


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["is_friday"] = (df["day_type"] == "friday").astype(int)
    df["is_saturday"] = (df["day_type"] == "saturday").astype(int)
    df["is_sunday_or_holiday"] = df["day_type"].isin(["sunday", "holiday"]).astype(int)
    df["is_am_peak"] = df["hour"].between(*C.AM_PEAK).astype(int)
    df["is_pm_peak"] = df["hour"].between(*C.PM_PEAK).astype(int)
    df["trend_day"] = (df["date"] - pd.Timestamp(C.START_DATE)).dt.days
    df["corridor_code"] = df["corridor_id"].str[1:].astype(int) - 1
    df["day_group"] = df["day_type"].replace({"holiday": "sunday"})
    return df


def add_rain(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["rain_any"] = (df["rain_mm"] >= 0.1).astype(float)
    df["rain_x_peak"] = df["rain_any"] * (df["is_am_peak"] | df["is_pm_peak"])
    return df


def apply_rain_climatology(df: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Replace target-hour rain with its climatological median (rain unknown).

    For each month and hour the forecaster assumes the most likely state seen
    in `history`: rain amounts are set to their median and the wet flag to 1
    only if it rained in at least half of past readings at that month-hour.
    The median, not the mean, is used because the MAE is minimised by the
    median, and because a mean of 0.3 mm in every hour describes weather that
    never occurs and pushes non-linear models into the wet regime all day.
    """
    h = history.drop_duplicates(["timestamp"]).copy()
    h["month"] = h["timestamp"].dt.month
    agg = dict(rc=("rain_mm", "median"), rp=("rain_prev_mm", "median"), ra=("rain_any", "mean"))
    clim = h.groupby(["month", "hour"]).agg(**agg).reset_index()
    fallback = h.groupby("hour").agg(**agg).reset_index()
    out = df.copy()
    out["month"] = out["timestamp"].dt.month
    out = out.merge(clim, on=["month", "hour"], how="left")
    miss = out["rc"].isna()
    if miss.any():              # month not yet seen in training: use all months
        fb = out.loc[miss, ["hour"]].merge(fallback, on="hour", how="left")
        out.loc[miss, ["rc", "rp", "ra"]] = fb[["rc", "rp", "ra"]].to_numpy()
    out["rain_mm"], out["rain_prev_mm"] = out["rc"], out["rp"]
    out["rain_any"] = (out["ra"] >= 0.5).astype(float)
    out["rain_x_peak"] = out["rain_any"] * (out["is_am_peak"] | out["is_pm_peak"])
    return out.drop(columns=["month", "rc", "rp", "ra"]).set_index(df.index)


def add_lags(df: pd.DataFrame) -> pd.DataFrame:
    """Lagged congestion features available at 19:00 on the previous day."""
    df = df.sort_values(["corridor_id", "timestamp"]).copy()
    wide = df.pivot_table(index=["corridor_id", "date"], columns="hour", values="ci")
    wide = wide.reindex(columns=C.HOURS)

    def per_corridor(shift_days: int) -> pd.DataFrame:
        return wide.groupby(level=0).shift(shift_days)

    lag1 = per_corridor(1)
    lag7 = per_corridor(7)
    mean7 = sum(per_corridor(i) for i in range(1, 8)) / 7
    dow4 = sum(per_corridor(7 * i) for i in range(1, 5)) / 4
    feats = {
        "ci_lag1d": lag1.stack(future_stack=True),
        "ci_lag7d": lag7.stack(future_stack=True),
        "ci_same_hour_mean7": mean7.stack(future_stack=True),
        "ci_same_dow_mean4w": dow4.stack(future_stack=True),
    }
    lagdf = pd.DataFrame(feats)
    lagdf.index.names = ["corridor_id", "date", "hour"]
    lagdf = lagdf.reset_index()
    daily_mean = wide.mean(axis=1).groupby(level=0).shift(1).rename("ci_mean_lag1d").reset_index()
    df = df.merge(lagdf, on=["corridor_id", "date", "hour"], how="left")
    df = df.merge(daily_mean, on=["corridor_id", "date"], how="left")
    # mean of the last 8 days of the same day group at this hour (holidays use Sundays)
    df = df.sort_values(["corridor_id", "hour", "timestamp"])
    df["ci_daytype_profile"] = (df.groupby(["corridor_id", "hour", "day_group"])["ci"]
                                .transform(lambda x: x.shift(1).rolling(8, min_periods=1).mean()))
    # fill early-period gaps with the less specific lags
    df["ci_same_dow_mean4w"] = df["ci_same_dow_mean4w"].fillna(df["ci_lag7d"])
    df["ci_daytype_profile"] = df["ci_daytype_profile"].fillna(df["ci_same_hour_mean7"])
    return df.sort_values(["corridor_id", "timestamp"]).reset_index(drop=True)


def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    return add_lags(add_rain(add_calendar(panel)))


def intraday_frame(feat: pd.DataFrame, max_h: int = 6) -> pd.DataFrame:
    """Expand to one row per (issue hour t, horizon k) with target hour t + k
    on the same day."""
    f = feat.sort_values(["corridor_id", "timestamp"]).copy()
    f["anomaly"] = (f["ci"] - f["ci_daytype_profile"]).fillna(0.0)
    key = ["corridor_id", "date", "hour"]
    obs = f[key + ["ci", "anomaly"]].rename(columns={"hour": "issue_hour", "ci": "ci_now",
                                                    "anomaly": "anomaly_now"})
    g = f.groupby(["corridor_id", "date"])
    obs["ci_prev1"] = g["ci"].shift(1).to_numpy()
    obs["anomaly_mean3"] = (g["anomaly"].transform(lambda x: x.rolling(3, min_periods=1).mean())
                            .to_numpy())
    obs["ci_prev1"] = obs["ci_prev1"].fillna(obs["ci_now"])
    parts = []
    for k in range(1, max_h + 1):
        t = f.copy()
        t["issue_hour"] = t["hour"] - k
        t["horizon"] = k
        t = t[t["issue_hour"] >= C.HOURS[0]]
        parts.append(t)
    out = pd.concat(parts, ignore_index=True)
    out = out.merge(obs, on=["corridor_id", "date", "issue_hour"], how="left")
    out["issue_ts"] = out["date"] + pd.to_timedelta(out["issue_hour"], "h")
    return out


def data_dictionary() -> pd.DataFrame:
    rows = [
        ("corridor_id", "string", "-", "Corridor code C01-C11", "master list"),
        ("timestamp", "datetime", "local time", "Start of the hourly reading (06:00-19:00)", "feed"),
        ("avg_speed_kmh", "float", "km/h", "Average corridor speed in the hour", "feed (simulated)"),
        ("vehicle_count", "float", "vehicles/h", "Vehicles counted on the corridor, both directions", "feed (simulated)"),
        ("ci", "float", "index 0-100", "Congestion index 100*(1-speed/60), clipped", "derived"),
        ("is_imputed", "int", "0/1", "Speed was missing or invalid and has been imputed", "derived"),
        ("is_outlier", "int", "0/1", "Robust z-score above 5 within corridor, hour and day group", "derived"),
        ("dow", "int", "0=Mon", "Day of week", "calendar"),
        ("is_holiday", "int", "0/1", "Zimbabwe public holiday", "holidays package"),
        ("day_type", "string", "-", "weekday, friday, saturday, sunday, holiday", "calendar"),
        ("rain_mm", "float", "mm", "Rain during the reading hour", "Open-Meteo ERA5"),
        ("rain_prev_mm", "float", "mm", "Rain during the previous hour", "Open-Meteo ERA5"),
        ("rain_any", "float", "0/1", "Rain of at least 0.1 mm in the reading hour", "derived"),
        ("rain_x_peak", "float", "0/1", "Rain during a peak period", "derived"),
        ("hour_sin, hour_cos", "float", "-", "Cyclical encoding of the hour", "derived"),
        ("is_am_peak, is_pm_peak", "int", "0/1", "07:00-09:00 and 16:00-18:00", "derived"),
        ("trend_day", "int", "days", "Days since 1 January 2025", "derived"),
        ("ci_lag1d", "float", "index", "CI at the same hour on the previous day", "derived"),
        ("ci_lag7d", "float", "index", "CI at the same hour one week earlier", "derived"),
        ("ci_mean_lag1d", "float", "index", "Mean CI over the previous day", "derived"),
        ("ci_same_hour_mean7", "float", "index", "Mean CI at the same hour over the previous 7 days", "derived"),
        ("ci_same_dow_mean4w", "float", "index", "Mean CI at the same hour and weekday over 4 weeks", "derived"),
        ("ci_daytype_profile", "float", "index", "Mean CI at the same hour over the last 8 days of the same day group", "derived"),
        ("ci_now, ci_prev1", "float", "index", "Latest and previous reading at issue time (intraday)", "derived"),
        ("anomaly_now, anomaly_mean3", "float", "index", "Latest reading and 3-hour mean minus the day-type profile", "derived"),
        ("horizon", "int", "hours", "Hours ahead of the issue time (1-6)", "derived"),
        ("incident_active", "int", "0/1", "Ground truth: an incident reduced capacity (analysis only, never a model input)", "generator"),
        ("ci_oracle", "float", "index", "Best achievable next-day forecast (analysis only)", "generator"),
    ]
    return pd.DataFrame(rows, columns=["variable", "type", "unit", "definition", "source"])
