"""Rolling-origin evaluation on unseen two-week blocks.

For each test block the model is fitted on all data before the block starts
(expanding window). Inside the block a next-day forecast is issued every
evening at 19:00 and an intraday forecast after every hourly reading; the
model parameters stay fixed but each forecast uses the observations available
at its issue time (Tashman, 2000).
"""
from __future__ import annotations

import logging
import time
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import config as C
from .evaluation import mase_scales
from .features import apply_rain_climatology
from .models import build

log = logging.getLogger(__name__)


def split(feat: pd.DataFrame, intra: Optional[pd.DataFrame], start: str, end: str,
          window_days: Optional[int] = None):
    """Training data before the block (all of it, or only the last window_days days)."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    lo = s - pd.Timedelta(days=window_days) if window_days else pd.Timestamp.min
    train = feat[(feat["date"] < s) & (feat["date"] >= lo)]
    test = feat[(feat["date"] >= s) & (feat["date"] <= e)]
    full = feat[feat["date"] <= e]
    tr_i = te_i = None
    if intra is not None:
        tr_i = intra[(intra["date"] < s) & (intra["date"] >= lo)]
        te_i = intra[(intra["date"] >= s) & (intra["date"] <= e)]
    return train, test, full, tr_i, te_i


def _frame(rows, yhat, fold, model, task) -> pd.DataFrame:
    return pd.DataFrame({
        "fold": fold, "model": model, "task": task,
        "corridor_id": rows["corridor_id"].to_numpy(), "timestamp": rows["timestamp"].to_numpy(),
        "issue_ts": rows["issue_ts"].to_numpy() if "issue_ts" in rows else pd.NaT,
        "horizon": rows["horizon"].to_numpy() if "horizon" in rows else 0,
        "y": rows["ci"].to_numpy(), "yhat": yhat, "is_imputed": rows["is_imputed"].to_numpy(),
    })


def run_fold(name: str, params: Optional[Dict], feat: pd.DataFrame, intra: Optional[pd.DataFrame],
             block: Tuple[str, str], fold: str, rain_mode: str = "observed",
             intraday: bool = True, window_days: Optional[int] = None) -> Tuple[pd.DataFrame, Dict]:
    train, test, full, tr_i, te_i = split(feat, intra if intraday else None, *block,
                                          window_days=window_days)
    if rain_mode == "climatology":
        test = apply_rain_climatology(test, train)
    model = build(name, params)
    t0 = time.perf_counter()
    model.fit(train, tr_i)
    t_fit = time.perf_counter() - t0
    t0 = time.perf_counter()
    yd = model.predict_day_ahead(test, full)
    t_day = time.perf_counter() - t0
    parts = [_frame(test, yd, fold, name, "day_ahead")]
    t_int = np.nan
    if intraday and te_i is not None:
        t0 = time.perf_counter()
        yi = model.predict_intraday(te_i, full)
        t_int = time.perf_counter() - t0
        parts.append(_frame(te_i, yi, fold, name, "intraday"))
    timing = {"fold": fold, "model": name, "fit_seconds": t_fit,
              "predict_day_ahead_seconds": t_day, "predict_intraday_seconds": t_int}
    log.info("%s %s fit %.1fs", fold, name, t_fit)
    return pd.concat(parts, ignore_index=True), timing


def run_backtest(feat: pd.DataFrame, intra: pd.DataFrame, params: Dict[str, Dict],
                 blocks: Iterable[Tuple[str, str]], models: Iterable[str],
                 rain_mode: str = "observed", intraday: bool = True,
                 oracle: Optional[pd.DataFrame] = None, windows: Optional[Iterable[int]] = None):
    """windows: optional training-window length (days) for each block, in order."""
    blocks = list(blocks)
    windows = list(windows) if windows is not None else [None] * len(blocks)
    preds: List[pd.DataFrame] = []
    timings: List[Dict] = []
    scales: List[pd.DataFrame] = []
    for i, block in enumerate(blocks, start=1):
        fold = f"block{i}"
        win = windows[i - 1]
        train, _, _, _, _ = split(feat, None, *block, window_days=win)
        sc = mase_scales(train)
        scales.append(pd.DataFrame({"fold": fold, "corridor_id": list(sc), "scale": list(sc.values())}))
        for name in models:
            p, t = run_fold(name, params.get(name), feat, intra, block, fold, rain_mode, intraday,
                            window_days=win)
            preds.append(p)
            timings.append(t)
        if oracle is not None:
            _, test, _, _, _ = split(feat, None, *block)
            o = test.merge(oracle, on=["timestamp", "corridor_id"], how="left")
            preds.append(_frame(o, o["ci_oracle"].to_numpy(), fold, "oracle", "day_ahead"))
    return (pd.concat(preds, ignore_index=True), pd.DataFrame(timings),
            pd.concat(scales, ignore_index=True))
