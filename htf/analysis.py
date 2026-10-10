"""Objective 4: how rainfall, day type, incidents and the simulation
assumptions affect accuracy and the ranking of the models."""
from __future__ import annotations

import logging
from dataclasses import replace
from typing import Callable, Dict, List

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C
from .backtest import run_backtest

log = logging.getLogger(__name__)


def error_breakdown(pred: pd.DataFrame, feat: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """MAE by model for rain / dry hours, day types, incident hours and peaks."""
    ctx = feat[["timestamp", "corridor_id", "rain_any", "day_type", "is_am_peak", "is_pm_peak"]]
    if truth is not None:
        ctx = ctx.merge(truth[["timestamp", "corridor_id", "incident_active"]],
                        on=["timestamp", "corridor_id"], how="left")
    else:                                   # measured data: incidents are not known
        ctx = ctx.assign(incident_active=np.nan)
    p = pred[pred["is_imputed"] == 0].merge(ctx, on=["timestamp", "corridor_id"], how="left")
    p["ae"] = (p["y"] - p["yhat"]).abs()
    p["rain"] = np.where(p["rain_any"] > 0, "rain", "dry")
    p["incident"] = np.where(p["incident_active"] == 1, "incident", "no incident")
    p["period"] = np.select([p["is_am_peak"] == 1, p["is_pm_peak"] == 1], ["AM peak", "PM peak"],
                            default="off-peak")
    rows = []
    factors = ["rain", "day_type", "period"] + (["incident"] if truth is not None else [])
    for factor in factors:
        g = p.groupby(["task", "model", factor])["ae"].agg(["mean", "size"]).reset_index()
        g = g.rename(columns={factor: "level", "mean": "MAE", "size": "n"})
        g["factor"] = factor
        rows.append(g)
    return pd.concat(rows, ignore_index=True)


def horizon_curve(pred: pd.DataFrame) -> pd.DataFrame:
    p = pred[(pred["task"] == "intraday") & (pred["is_imputed"] == 0)].copy()
    p["ae"] = (p["y"] - p["yhat"]).abs()
    return p.groupby(["model", "horizon"])["ae"].mean().rename("MAE").reset_index()


def corridor_accuracy(pred: pd.DataFrame) -> pd.DataFrame:
    """MAE by corridor, model and task, so that accuracy can be compared across areas."""
    p = pred[pred["is_imputed"] == 0].copy()
    p["ae"] = (p["y"] - p["yhat"]).abs()
    out = p.pivot_table(index=["task", "corridor_id"], columns="model", values="ae", aggfunc="mean")
    names = C.corridor_table().set_index("corridor_id")["name"]
    out = out.reset_index()
    out.insert(2, "corridor", out["corridor_id"].map(names))
    return out


def oracle_gap(summary: pd.DataFrame) -> pd.DataFrame:
    """Share of the achievable improvement over the baseline captured by each model."""
    s = summary[summary["task"] == "day_ahead"].set_index("model")
    if "oracle" not in s.index:
        return pd.DataFrame()
    base, best = s.loc["seasonal_naive", "MAE"], s.loc["oracle", "MAE"]
    out = s[["MAE"]].copy()
    out["ratio_to_oracle"] = out["MAE"] / best
    out["gap_closed_pct"] = 100 * (base - out["MAE"]) / (base - best)
    return out.reset_index()


# --------------------------------------------------------------------------
# Sensitivity of the ranking to the simulation assumptions
# --------------------------------------------------------------------------
SCENARIOS: Dict[str, Callable[[C.GeneratorConfig], C.GeneratorConfig]] = {
    "base": lambda g: g,
    "no_rain_effect": lambda g: replace(g, rain_capacity_loss=(0.0, 0.0, 0.0), rain_freeflow_loss=(0.0, 0.0, 0.0),
                                        rain_demand_factor=1.0),
    "double_rain_effect": lambda g: replace(g, rain_capacity_loss=tuple(2 * x for x in g.rain_capacity_loss),
                                            rain_freeflow_loss=tuple(2 * x for x in g.rain_freeflow_loss)),
    "more_incidents": lambda g: replace(g, incident_rate_weekday=2.5 * g.incident_rate_weekday,
                                        incident_rate_weekend=2.5 * g.incident_rate_weekend),
    "more_noise": lambda g: replace(g, speed_noise_sd=2 * g.speed_noise_sd,
                                    day_shock_sd=2 * g.day_shock_sd),
    "no_friday_effect": lambda g: replace(g, friday_factor=1.0, friday_pm_extra=1.0),
}


def rank_table(summary: pd.DataFrame, task: str = "day_ahead") -> pd.Series:
    s = summary[(summary["task"] == task) & (summary["model"] != "oracle")]
    return s.set_index("model")["MASE"].rank()


def kendall_vs_base(ranks: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in ranks.columns:
        tau, p = stats.kendalltau(ranks["base"], ranks[col])
        rows.append({"scenario": col, "kendall_tau": tau, "p_value": p,
                     "best_model": ranks[col].idxmin()})
    return pd.DataFrame(rows)
