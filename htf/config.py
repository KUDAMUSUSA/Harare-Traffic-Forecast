"""Central configuration for the Harare traffic forecasting project.

Every assumption used by the data generator, the models and the evaluation is
declared here so that it can be documented, reviewed and changed in one place.
Values marked ASSUMPTION are simulation assumptions (Chapter 1, section 1.9);
values marked CALIBRATION are published figures the generator is fitted to.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict, replace
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
# PERIOD selects the study frame. "main" is the approved study (Jan-Jun 2025);
# "extended" is the additional 18-month experiment (Jan 2025 - Jun 2026), whose
# data and outputs are kept separately under runs/extended so that the main
# study is never overwritten. Set with the HTF_PERIOD environment variable
# (run_extended.py does this).
PERIOD = os.environ.get("HTF_PERIOD", "main")
RUN_ROOT = ROOT if PERIOD == "main" else ROOT / "runs" / PERIOD
DATA_DIR = RUN_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUT_DIR = RUN_ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"
MODEL_DIR = RUN_ROOT / "models"
DEPLOY_MODEL_DIR = MODEL_DIR / "deployed"

for _d in (RAW_DIR, INTERIM_DIR, PROCESSED_DIR, FIG_DIR, TABLE_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Study frame (Chapter 1, section 1.8)
# --------------------------------------------------------------------------
TIMEZONE = "Africa/Harare"
START_DATE = "2025-01-01"
END_DATE = "2025-06-30" if PERIOD == "main" else "2026-06-30"
HOURS: List[int] = list(range(6, 20))          # 06:00 to 19:00 inclusive, 14 readings a day
STEPS_PER_DAY = len(HOURS)
FREE_FLOW_SPEED_KMH = 60.0                      # scope: congestion index relative to 60 km/h
HARARE_LAT, HARARE_LON = -17.8292, 31.0522      # grid cell used for rainfall

# Corridors entering the CBD. Names follow the main radial roads; the share of
# the cordon count and inbound lanes are ASSUMPTIONS to be checked against the
# Injecta Analytics (2024) cordon report.
CORRIDORS: List[Dict] = [
    {"corridor_id": "C01", "name": "Borrowdale Road",            "share": 0.13, "lanes": 2},
    {"corridor_id": "C02", "name": "Second Street Extension",    "share": 0.08, "lanes": 2},
    {"corridor_id": "C03", "name": "Enterprise Road",            "share": 0.10, "lanes": 2},
    {"corridor_id": "C04", "name": "Samora Machel Avenue East",  "share": 0.11, "lanes": 2},
    {"corridor_id": "C05", "name": "Mutare Road",                "share": 0.09, "lanes": 2},
    {"corridor_id": "C06", "name": "Seke Road",                  "share": 0.10, "lanes": 2},
    {"corridor_id": "C07", "name": "Chiremba Road",              "share": 0.06, "lanes": 1},
    {"corridor_id": "C08", "name": "Simon Mazorodze Road",       "share": 0.09, "lanes": 2},
    {"corridor_id": "C09", "name": "Bulawayo Road",              "share": 0.08, "lanes": 2},
    {"corridor_id": "C10", "name": "Lomagundi Road",             "share": 0.08, "lanes": 2},
    {"corridor_id": "C11", "name": "Lytton Road",                "share": 0.08, "lanes": 2},
]
CORRIDOR_IDS = [c["corridor_id"] for c in CORRIDORS]
PRIMARY_CORRIDOR = "C01"

# Peak periods used by the dashboard and the error analysis
AM_PEAK = (7, 9)     # 07:00-09:00 inclusive
PM_PEAK = (16, 18)   # 16:00-18:00 inclusive


@dataclass
class GeneratorConfig:
    """Parameters of the semi-synthetic data-generating process."""
    # CALIBRATION targets (Chapter 1, objective 1)
    cordon_total_weekday: float = 170_000.0     # Injecta Analytics (2024)
    mean_weekday_speed_kmh: float = 32.3        # Numbeo (2025): 16.4 km in 30.47 min

    # ASSUMPTION: share of each day's inbound / outbound volume by hour (06..19).
    inbound_profile: Tuple[float, ...] = (0.070, 0.120, 0.110, 0.080, 0.065, 0.060, 0.060,
                                          0.060, 0.055, 0.060, 0.060, 0.065, 0.050, 0.035)
    outbound_profile: Tuple[float, ...] = (0.030, 0.040, 0.050, 0.055, 0.060, 0.060, 0.065,
                                           0.065, 0.065, 0.075, 0.100, 0.130, 0.110, 0.070)
    # Saturday and Sunday/holiday traffic peaks around midday
    weekend_profile: Tuple[float, ...] = (0.030, 0.045, 0.065, 0.085, 0.095, 0.100, 0.100,
                                          0.095, 0.085, 0.075, 0.070, 0.065, 0.050, 0.040)

    # ASSUMPTION: day-type demand multipliers relative to Monday-Thursday
    friday_factor: float = 1.06
    friday_pm_extra: float = 1.10               # additional outbound uplift from 14:00 on Fridays
    saturday_factor: float = 0.62
    sunday_factor: float = 0.40
    holiday_factor: float = 0.45

    # ASSUMPTION: rainfall effects. Capacity reductions for light, medium and
    # heavy rain are the Highway Capacity Manual values (TRB, 2010, Exhibit 10-15:
    # 2.01 %, 7.24 %, 14.13 %, thresholds 0.10 and 0.25 in/h); free-flow speed
    # factors 0.98, 0.94, 0.93 are from FHWA (2013, Table 36).
    rain_light_mm: float = 0.1
    rain_moderate_mm: float = 2.54
    rain_heavy_mm: float = 6.35
    rain_capacity_loss: Tuple[float, float, float] = (0.0201, 0.0724, 0.1413)
    rain_freeflow_loss: Tuple[float, float, float] = (0.02, 0.06, 0.07)
    rain_demand_factor: float = 0.97
    wet_road_carryover: float = 0.5             # share of the effect that persists one hour

    # ASSUMPTION: incidents (breakdowns, crashes, signal failures)
    incident_rate_weekday: float = 0.12         # expected incidents per corridor per weekday
    incident_rate_weekend: float = 0.06
    incident_duration_hours: Tuple[int, int] = (1, 3)
    incident_capacity_loss: Tuple[float, float] = (0.25, 0.55)

    # ASSUMPTION: unexplained variation
    day_shock_sd: float = 0.06                  # corridor-day demand shock (log scale)
    network_day_shock_sd: float = 0.03          # city-wide day shock (log scale)
    speed_noise_sd: float = 0.05                # hourly measurement noise (log scale)
    trend_per_month: float = 0.0                # demand growth; 0 = stable conditions

    # Bureau of Public Roads volume-delay function for signalised urban arterials
    bpr_alpha: float = 1.0
    bpr_beta: float = 4.0
    lane_capacity_vph: float = 900.0            # starting value; rescaled by calibration

    # Data-quality artefacts injected into the raw feed (camera-like faults)
    p_missing_speed: float = 0.012
    p_missing_count: float = 0.010
    n_outages: int = 6
    outage_hours: Tuple[int, int] = (3, 8)
    p_duplicate: float = 0.003
    p_impossible_speed: float = 0.002
    p_alt_timestamp_format: float = 0.005
    p_messy_corridor_name: float = 0.005

    seed: int = 2025
    oracle_draws: int = 300

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class EvalConfig:
    """Rolling-origin evaluation design (Chapter 1, objective 3)."""
    # Validation block used only for model and hyperparameter selection
    validation_block: Tuple[str, str] = (("2025-02-17", "2025-03-02") if PERIOD == "main"
                                         else ("2026-02-16", "2026-03-01"))
    # Four unseen two-week test blocks; each model is refitted on all data
    # before the block starts (expanding window). The extended experiment uses
    # the matching weeks of 2026.
    test_blocks: Tuple[Tuple[str, str], ...] = ((
        ("2025-03-10", "2025-03-23"),
        ("2025-04-07", "2025-04-20"),   # contains Good Friday / Independence Day
        ("2025-05-12", "2025-05-25"),
        ("2025-06-16", "2025-06-29"),
    ) if PERIOD == "main" else (
        ("2026-03-09", "2026-03-22"),
        ("2026-04-06", "2026-04-19"),   # contains Easter Monday and Independence Day
        ("2026-05-18", "2026-05-31"),   # contains Africa Day (25 May)
        ("2026-06-15", "2026-06-28"),
    ))
    # None = expanding window (all earlier data); a number = only that many days
    train_window_days: Tuple = None
    intraday_max_horizon: int = 6
    seasonal_period_days: int = 7               # seasonal naive and MASE scaling
    rain_mode: str = "observed"                 # "observed" (main) or "climatology"
    dm_loss: str = "absolute"


@dataclass
class RunConfig:
    gen: GeneratorConfig = field(default_factory=GeneratorConfig)
    ev: EvalConfig = field(default_factory=EvalConfig)
    models: Tuple[str, ...] = ("seasonal_naive", "sarima", "additive", "gbm", "lstm")
    offline_rain: bool = False                  # use the stand-in rainfall series
    quick: bool = False                         # small run for testing
    n_jobs: int = 2


def date_index(start: str = START_DATE, end: str = END_DATE) -> pd.DatetimeIndex:
    return pd.date_range(start, end, freq="D")


def corridor_table() -> pd.DataFrame:
    return pd.DataFrame(CORRIDORS)


__all__ = [n for n in dir() if not n.startswith("_")] + ["replace"]
