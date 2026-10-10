"""Accuracy measures and the Diebold-Mariano test.

MAE  = mean |e|
RMSE = sqrt(mean e^2)
MASE = MAE / scale, where scale is the in-sample MAE of the weekly seasonal
       naive forecast on the training data of the same corridor
       (Hyndman & Koehler, 2006). MASE < 1 means better than the benchmark's
       in-sample accuracy.
DM   = Diebold-Mariano (1995) test of equal accuracy with the Harvey,
       Leybourne and Newbold (1997) small-sample correction.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C


def mae(y, f) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(f))))


def rmse(y, f) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(f)) ** 2)))


def mase_scales(train: pd.DataFrame, season_days: int = 7) -> Dict[str, float]:
    """In-sample MAE of the seasonal naive forecast, per corridor."""
    lag = season_days * C.STEPS_PER_DAY
    out = {}
    for cid, d in train.sort_values("timestamp").groupby("corridor_id"):
        y = d["ci"].to_numpy()
        out[cid] = float(np.mean(np.abs(y[lag:] - y[:-lag])))
    return out


def dm_test(e1: np.ndarray, e2: np.ndarray, h: int = 1, loss: str = "absolute") -> Dict[str, float]:
    """Test H0: equal expected loss. Negative statistic -> model 1 more accurate."""
    e1, e2 = np.asarray(e1, float), np.asarray(e2, float)
    if loss == "absolute":
        d = np.abs(e1) - np.abs(e2)
    else:
        d = e1 ** 2 - e2 ** 2
    n = len(d)
    dbar = d.mean()
    # long-run variance with h-1 autocovariances (Newey-West style, rectangular)
    gamma = [np.mean((d[k:] - dbar) * (d[:n - k] - dbar)) for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:
        return {"dm": np.nan, "p_value": np.nan, "n": n, "mean_diff": float(dbar)}
    dm = dbar / np.sqrt(var)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * hln
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return {"dm": float(stat), "p_value": float(p), "n": int(n), "mean_diff": float(dbar)}


def summarise(pred: pd.DataFrame, scales: pd.DataFrame) -> pd.DataFrame:
    """Accuracy by model and task over all folds; imputed targets are excluded.

    pred columns: fold, model, task, corridor_id, timestamp, horizon, y, yhat, is_imputed
    scales: fold, corridor_id, scale
    """
    p = pred[pred["is_imputed"] == 0].merge(scales, on=["fold", "corridor_id"], how="left")
    p["ae"], p["se"] = (p["y"] - p["yhat"]).abs(), (p["y"] - p["yhat"]) ** 2
    p["sae"] = p["ae"] / p["scale"]
    g = p.groupby(["task", "model"])
    out = g.agg(MAE=("ae", "mean"), RMSE=("se", lambda s: np.sqrt(s.mean())),
                MASE=("sae", "mean"), n=("ae", "size")).reset_index()
    return out


def daily_loss(pred: pd.DataFrame, task: str) -> pd.DataFrame:
    """Mean absolute error per model and target day (pooled over corridors)."""
    p = pred[(pred["task"] == task) & (pred["is_imputed"] == 0)].copy()
    p["ae"] = (p["y"] - p["yhat"]).abs()
    p["e"] = p["y"] - p["yhat"]
    p["day"] = p["timestamp"].dt.normalize()
    return p.pivot_table(index="day", columns="model", values="ae", aggfunc="mean")


def dm_table(pred: pd.DataFrame, task: str, reference: str = "seasonal_naive") -> pd.DataFrame:
    """DM tests of each model against a reference on daily mean absolute errors."""
    L = daily_loss(pred, task)
    rows = []
    for m in L.columns:
        if m == reference:
            continue
        # daily losses are already absolute errors; pass them as 'errors' with
        # absolute loss so that d_t = L_m,t - L_ref,t
        r = dm_test(L[m].to_numpy(), L[reference].to_numpy(), h=1, loss="absolute")
        r.update(model=m, reference=reference, task=task)
        rows.append(r)
    return pd.DataFrame(rows)


def dm_corridor_counts(pred: pd.DataFrame, task: str, reference: str = "seasonal_naive",
                       alpha: float = 0.05) -> pd.DataFrame:
    """Number of corridors on which each model is significantly better / worse."""
    p = pred[(pred["task"] == task) & (pred["is_imputed"] == 0)].copy()
    p["ae"] = (p["y"] - p["yhat"]).abs()
    p["day"] = p["timestamp"].dt.normalize()
    rows = []
    for m in p["model"].unique():
        if m == reference:
            continue
        better = worse = 0
        for cid, d in p.groupby("corridor_id"):
            L = d.pivot_table(index="day", columns="model", values="ae", aggfunc="mean")
            r = dm_test(L[m].to_numpy(), L[reference].to_numpy())
            if r["p_value"] < alpha:
                better += r["dm"] < 0
                worse += r["dm"] > 0
        rows.append({"model": m, "task": task, "significantly_better": int(better),
                     "significantly_worse": int(worse), "corridors": p["corridor_id"].nunique()})
    return pd.DataFrame(rows)
