"""Calibrated semi-synthetic generator of hourly corridor traffic for Harare.

Structure of the data-generating process for corridor k, day d and hour h:

    demand  V = B * share_k * f(day type) * profile(day type, h)
                * rain_demand(d, h) * trend(d) * shock_dk * shock_d
    capacity C = lanes_k * lane_capacity * kappa * rain_capacity(d, h) * incident(d, h, k)
    speed    v = v_ff * rain_freeflow(d, h) / (1 + alpha * (V / C) ** beta)       (BPR)
    reading  v_obs = v * exp(noise),  CI = 100 * (1 - v_obs / 60), clipped to [0, 100]

Inbound and outbound directions are simulated separately and combined into a
volume-weighted corridor speed. Two constants are calibrated:
  * B so that the expected weekday inbound cordon total is 170,000 vehicles
  * kappa so that the volume-weighted mean weekday speed is 32.3 km/h

Because the structure is known, the generator can also produce the
best achievable next-day forecast (the "oracle"): the median congestion index
for every cell given everything that is knowable a day ahead (calendar,
holidays, rainfall), integrating over incidents, day shocks and noise.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from . import config as C

log = logging.getLogger(__name__)


@dataclass
class Frame:
    """Fixed (non-random) inputs on a days x hours x corridors grid."""
    dates: pd.DatetimeIndex
    day_type: np.ndarray        # (D,)
    rain: np.ndarray            # (D, H) mm in the reading hour
    share: np.ndarray           # (K,)
    lanes: np.ndarray           # (K,)

    @property
    def shape(self) -> Tuple[int, int, int]:
        return len(self.dates), C.STEPS_PER_DAY, len(self.share)


def make_frame(calendar: pd.DataFrame, rain_by_reading: pd.DataFrame) -> Frame:
    """`rain_by_reading` has columns date, hour, rain_mm aligned to reading hours."""
    cal = calendar.sort_values("date").reset_index(drop=True)
    piv = (rain_by_reading.pivot_table(index="date", columns="hour", values="rain_mm")
           .reindex(index=cal["date"], columns=C.HOURS).fillna(0.0))
    corr = C.corridor_table()
    return Frame(dates=pd.DatetimeIndex(cal["date"]), day_type=cal["day_type"].to_numpy(),
                 rain=piv.to_numpy(float), share=corr["share"].to_numpy(float),
                 lanes=corr["lanes"].to_numpy(float))


# --------------------------------------------------------------------------
# Deterministic components
# --------------------------------------------------------------------------
def _profiles(fr: Frame, g: C.GeneratorConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Inbound and outbound demand shares (D, H) including day-type factors."""
    p_in = np.asarray(g.inbound_profile) / np.sum(g.inbound_profile)
    p_out = np.asarray(g.outbound_profile) / np.sum(g.outbound_profile)
    p_wk = np.asarray(g.weekend_profile) / np.sum(g.weekend_profile)
    D, H, _ = fr.shape
    pin = np.zeros((D, H))
    pout = np.zeros((D, H))
    pm = np.array(C.HOURS) >= 14
    for i, dt in enumerate(fr.day_type):
        if dt == "weekday":
            pin[i], pout[i] = p_in, p_out
        elif dt == "friday":
            pin[i] = p_in * g.friday_factor
            pout[i] = p_out * g.friday_factor * np.where(pm, g.friday_pm_extra, 1.0)
        elif dt == "saturday":
            pin[i] = pout[i] = p_wk * g.saturday_factor
        elif dt == "sunday":
            pin[i] = pout[i] = p_wk * g.sunday_factor
        else:  # holiday
            pin[i] = pout[i] = p_wk * g.holiday_factor
    return pin, pout


def _rain_effects(fr: Frame, g: C.GeneratorConfig):
    r = fr.rain
    loss = np.select(
        [r >= g.rain_heavy_mm, r >= g.rain_moderate_mm, r >= g.rain_light_mm],
        list(g.rain_capacity_loss), default=0.0)
    carried = np.zeros_like(loss)
    carried[:, 1:] = g.wet_road_carryover * loss[:, :-1]
    eff = np.maximum(loss, carried)
    cap = 1.0 - eff
    wet = r >= g.rain_light_mm
    ff = 1.0 - np.select(
        [r >= g.rain_heavy_mm, r >= g.rain_moderate_mm, wet],
        list(g.rain_freeflow_loss), default=0.0)
    dem = np.where(wet, g.rain_demand_factor, 1.0)
    return cap, ff, dem


def _trend(fr: Frame, g: C.GeneratorConfig) -> np.ndarray:
    months = (fr.dates - fr.dates[0]).days.to_numpy() / 30.44
    return 1.0 + g.trend_per_month * months


def demand_scale(fr: Frame, g: C.GeneratorConfig) -> float:
    """B such that the expected Mon-Fri (non-holiday) inbound total = target."""
    pin, _ = _profiles(fr, g)
    _, _, dem = _rain_effects(fr, g)
    tr = _trend(fr, g)
    wk = np.isin(fr.day_type, ["weekday", "friday"])
    per_day = (pin * dem).sum(axis=1) * tr
    return g.cordon_total_weekday / per_day[wk].mean()


# --------------------------------------------------------------------------
# Random components
# --------------------------------------------------------------------------
def _draw_random(fr: Frame, g: C.GeneratorConfig, rng: np.random.Generator, n: int = 1):
    """Day shocks, incidents and measurement noise for n independent draws."""
    D, H, K = fr.shape
    s_dk = np.exp(rng.normal(-0.5 * g.day_shock_sd ** 2, g.day_shock_sd, (n, D, 1, K)))
    s_d = np.exp(rng.normal(-0.5 * g.network_day_shock_sd ** 2, g.network_day_shock_sd, (n, D, 1, 1)))
    noise = np.exp(rng.normal(0.0, g.speed_noise_sd, (n, D, H, K)))
    # incidents
    weekend = np.isin(fr.day_type, ["saturday", "sunday", "holiday"])
    lam = np.where(weekend, g.incident_rate_weekend, g.incident_rate_weekday)
    counts = rng.poisson(lam[None, :, None], (n, D, K))
    inc = np.ones((n, D, H, K))
    hour_w = np.asarray(g.inbound_profile) + np.asarray(g.outbound_profile)
    hour_w = hour_w / hour_w.sum()
    idx = np.argwhere(counts > 0)
    for (j, d, k) in idx:
        for _ in range(counts[j, d, k]):
            h0 = rng.choice(H, p=hour_w)
            dur = rng.integers(g.incident_duration_hours[0], g.incident_duration_hours[1] + 1)
            factor = 1.0 - rng.uniform(*g.incident_capacity_loss)
            inc[j, d, h0:h0 + dur, k] *= factor
    return s_dk, s_d, noise, inc


def _speeds(fr, g, B, kappa, s_dk, s_d, noise, inc, pin, pout, cap_r, ff_r, dem_r, tr):
    base = B * fr.share[None, None, None, :] * tr[None, :, None, None]
    shock = s_dk * s_d * dem_r[None, :, :, None]
    v_in = base * pin[None, :, :, None] * shock
    v_out = base * pout[None, :, :, None] * shock
    capacity = (fr.lanes * g.lane_capacity_vph * kappa)[None, None, None, :] \
        * cap_r[None, :, :, None] * inc
    vff = C.FREE_FLOW_SPEED_KMH * ff_r[None, :, :, None]
    sp_in = vff / (1.0 + g.bpr_alpha * (v_in / capacity) ** g.bpr_beta)
    sp_out = vff / (1.0 + g.bpr_alpha * (v_out / capacity) ** g.bpr_beta)
    vol = v_in + v_out
    speed_true = (v_in * sp_in + v_out * sp_out) / vol
    speed_obs = np.clip(speed_true * noise, 2.0, C.FREE_FLOW_SPEED_KMH * 1.15)
    return v_in, vol, speed_true, speed_obs


def congestion_index(speed: np.ndarray) -> np.ndarray:
    return np.clip(100.0 * (1.0 - speed / C.FREE_FLOW_SPEED_KMH), 0.0, 100.0)


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------
def calibrate(fr: Frame, g: C.GeneratorConfig, n_draws: int = 20) -> Dict[str, float]:
    """Solve for B (volume) and kappa (capacity) against the published figures."""
    B = demand_scale(fr, g)
    pin, pout = _profiles(fr, g)
    cap_r, ff_r, dem_r = _rain_effects(fr, g)
    tr = _trend(fr, g)
    rng = np.random.default_rng(g.seed + 1)            # common random numbers
    s_dk, s_d, noise, inc = _draw_random(fr, g, rng, n_draws)
    wk = np.isin(fr.day_type, ["weekday", "friday"])

    def mean_speed(kappa: float) -> float:
        _, vol, _, sp = _speeds(fr, g, B, kappa, s_dk, s_d, noise, inc, pin, pout,
                                cap_r, ff_r, dem_r, tr)
        v, s = vol[:, wk], sp[:, wk]
        return float((v * s).sum() / v.sum())

    target = g.mean_weekday_speed_kmh
    kappa = brentq(lambda k: mean_speed(k) - target, 0.2, 10.0, xtol=1e-6)
    out = {"B": float(B), "kappa": float(kappa),
           "calibrated_speed": mean_speed(kappa),
           "effective_lane_capacity_vph": float(g.lane_capacity_vph * kappa)}
    log.info("Calibration: B=%.1f kappa=%.4f (lane capacity %.0f veh/h)",
             B, kappa, out["effective_lane_capacity_vph"])
    return out


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------
def generate(fr: Frame, g: C.GeneratorConfig, calib: Dict[str, float],
             seed: Optional[int] = None) -> pd.DataFrame:
    """One realisation of the corridor panel (ground truth, before artefacts)."""
    rng = np.random.default_rng(g.seed if seed is None else seed)
    pin, pout = _profiles(fr, g)
    cap_r, ff_r, dem_r = _rain_effects(fr, g)
    tr = _trend(fr, g)
    s_dk, s_d, noise, inc = _draw_random(fr, g, rng, 1)
    v_in, vol, sp_true, sp_obs = _speeds(fr, g, calib["B"], calib["kappa"], s_dk, s_d, noise,
                                         inc, pin, pout, cap_r, ff_r, dem_r, tr)
    D, H, K = fr.shape
    count = rng.poisson(vol[0])                          # camera vehicle count
    grid = pd.MultiIndex.from_product([fr.dates, C.HOURS, C.CORRIDOR_IDS],
                                      names=["date", "hour", "corridor_id"])
    df = pd.DataFrame(index=grid).reset_index()
    df["timestamp"] = df["date"] + pd.to_timedelta(df["hour"], unit="h")
    df["inbound_volume"] = v_in[0].reshape(-1)
    df["volume"] = vol[0].reshape(-1)
    df["vehicle_count"] = count.reshape(-1)
    df["speed_true_kmh"] = sp_true[0].reshape(-1)
    df["avg_speed_kmh"] = sp_obs[0].reshape(-1)
    df["ci"] = congestion_index(df["avg_speed_kmh"].to_numpy())
    df["incident_capacity_factor"] = inc[0].reshape(-1)
    df["incident_active"] = (df["incident_capacity_factor"] < 0.999).astype(int)
    return df


def oracle(fr: Frame, g: C.GeneratorConfig, calib: Dict[str, float],
           draws: Optional[int] = None, seed: int = 99) -> pd.DataFrame:
    """Best achievable next-day forecast: per-cell median CI over random draws."""
    n = draws or g.oracle_draws
    rng = np.random.default_rng(seed)
    pin, pout = _profiles(fr, g)
    cap_r, ff_r, dem_r = _rain_effects(fr, g)
    tr = _trend(fr, g)
    out = []
    batch = 25
    for start in range(0, n, batch):
        m = min(batch, n - start)
        s_dk, s_d, noise, inc = _draw_random(fr, g, rng, m)
        _, _, _, sp = _speeds(fr, g, calib["B"], calib["kappa"], s_dk, s_d, noise, inc,
                              pin, pout, cap_r, ff_r, dem_r, tr)
        out.append(congestion_index(sp))
    ci = np.concatenate(out, axis=0)
    med = np.median(ci, axis=0)
    grid = pd.MultiIndex.from_product([fr.dates, C.HOURS, C.CORRIDOR_IDS],
                                      names=["date", "hour", "corridor_id"])
    df = pd.DataFrame(index=grid).reset_index()
    df["timestamp"] = df["date"] + pd.to_timedelta(df["hour"], unit="h")
    df["ci_oracle"] = med.reshape(-1)
    return df[["timestamp", "corridor_id", "ci_oracle"]]


def inject_artefacts(truth: pd.DataFrame, g: C.GeneratorConfig,
                     seed: Optional[int] = None) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Turn the clean panel into a camera-like raw feed with typical faults."""
    rng = np.random.default_rng((g.seed if seed is None else seed) + 500)
    names = C.corridor_table().set_index("corridor_id")["name"]
    raw = pd.DataFrame({
        "timestamp": truth["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S"),
        "corridor": truth["corridor_id"].map(names),
        "avg_speed_kmh": truth["avg_speed_kmh"].round(1),
        "vehicle_count": truth["vehicle_count"].astype(float),
        "camera_status": "OK",
    })
    log_ = {"rows_generated": int(len(raw))}

    # 1. camera outages: whole blocks of hours missing for one corridor
    drop = np.zeros(len(raw), bool)
    keys = truth[["date", "hour", "corridor_id"]].reset_index(drop=True)
    dates = truth["date"].unique()
    outage_rows = 0
    for _ in range(g.n_outages):
        d = pd.Timestamp(rng.choice(dates))
        k = rng.choice(C.CORRIDOR_IDS)
        h0 = int(rng.integers(C.HOURS[0], C.HOURS[-1]))
        length = int(rng.integers(g.outage_hours[0], g.outage_hours[1] + 1))
        m = ((keys["date"] == d) & (keys["corridor_id"] == k)
             & (keys["hour"] >= h0) & (keys["hour"] < h0 + length)).to_numpy()
        outage_rows += int(m.sum() - (drop & m).sum())
        drop |= m
    log_["outage_rows_removed"] = outage_rows

    # 2. missing values within a reading
    ms = rng.random(len(raw)) < g.p_missing_speed
    mc = rng.random(len(raw)) < g.p_missing_count
    raw.loc[ms, "avg_speed_kmh"] = np.nan
    raw.loc[mc, "vehicle_count"] = np.nan
    log_["missing_speed"] = int((ms & ~drop).sum())
    log_["missing_count"] = int((mc & ~drop).sum())

    # 3. physically impossible speeds (sensor glitches)
    bad = (rng.random(len(raw)) < g.p_impossible_speed) & ~ms
    raw.loc[bad, "avg_speed_kmh"] = rng.choice([-1.0, 0.0, 185.0, 250.0], bad.sum())
    log_["impossible_speed"] = int((bad & ~drop).sum())

    # 4. inconsistent timestamp formats
    alt = rng.random(len(raw)) < g.p_alt_timestamp_format
    ts = truth["timestamp"]
    fmt_a = ts.dt.strftime("%Y/%m/%d %H:%M")
    fmt_b = ts.dt.strftime("%Y-%m-%dT%H:%M:%S+02:00")
    pick = rng.random(len(raw)) < 0.5
    raw.loc[alt & pick, "timestamp"] = fmt_a[alt & pick]
    raw.loc[alt & ~pick, "timestamp"] = fmt_b[alt & ~pick]
    log_["alternative_timestamp_format"] = int((alt & ~drop).sum())

    # 5. inconsistent corridor names
    messy = rng.random(len(raw)) < g.p_messy_corridor_name
    variants = [lambda s: s.lower(), lambda s: s.upper(), lambda s: f"  {s} ",
                lambda s: s.replace("Road", "Rd").replace("Avenue", "Ave")]
    raw.loc[messy, "corridor"] = [variants[i % 4](s) for i, s in
                                  enumerate(raw.loc[messy, "corridor"])]
    log_["messy_corridor_name"] = int((messy & ~drop).sum())

    raw = raw[~drop].reset_index(drop=True)

    # 6. duplicated transmissions: exact copies and late corrections
    n_dup = int(round(g.p_duplicate * len(raw)))
    dup_idx = rng.choice(len(raw), n_dup, replace=False)
    dups = raw.iloc[dup_idx].copy()
    half = n_dup // 2
    dups.iloc[half:, dups.columns.get_loc("avg_speed_kmh")] = (
        dups.iloc[half:]["avg_speed_kmh"] * rng.uniform(0.97, 1.03, n_dup - half)).round(1)
    raw = pd.concat([raw, dups], ignore_index=True)
    log_["duplicate_rows_added"] = n_dup
    raw.insert(0, "ingest_id", np.arange(len(raw)))
    log_["rows_in_raw_feed"] = int(len(raw))
    return raw, log_


def save_generation_report(path, calib: Dict, artefacts: Dict, truth: pd.DataFrame,
                           g: C.GeneratorConfig, rain_source: str) -> Dict:
    from .data_sources import build_calendar
    cal = build_calendar(str(truth["date"].min().date()), str(truth["date"].max().date()))
    weekdays = cal.loc[cal["day_type"].isin(["weekday", "friday"]), "date"]
    wk = truth["date"].isin(weekdays)
    daily_in = truth[wk].groupby("date")["inbound_volume"].sum()
    v = truth.loc[wk, "volume"]
    realised_speed = float((truth.loc[wk, "avg_speed_kmh"] * v).sum() / v.sum())
    rep = {
        "rain_source": rain_source,
        "calibration": calib,
        "target_cordon_total": g.cordon_total_weekday,
        "realised_mean_weekday_cordon_total": float(daily_in.mean()),
        "target_mean_weekday_speed": g.mean_weekday_speed_kmh,
        "realised_mean_weekday_speed": realised_speed,
        "records": int(len(truth)),
        "days": int(len(cal)),
        "incident_cells": int(truth["incident_active"].sum()),
        "artefacts": artefacts,
        "generator_config": g.to_dict(),
    }
    path.write_text(json.dumps(rep, indent=2, default=float))
    return rep
