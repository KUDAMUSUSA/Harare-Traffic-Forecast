"""Hyperparameter tuning and feature selection on the validation block.

Only the validation block (17 Feb - 2 Mar 2025, which contains the 21 February
public holiday) is used, with training data before it. The four test blocks
are never seen during tuning.

  SARIMA    grid of five (p, q)(P, Q) orders, chosen by validation MAE
  additive  full grid of Fourier order x changepoints x ridge penalty
  GBM       random search (16 next-day, 10 intraday configurations), then
            permutation-importance feature selection
  LSTM      grid of hidden size x learning rate x dropout
"""
from __future__ import annotations

import itertools
import json
import logging
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from . import config as C
from .backtest import run_fold, split
from .evaluation import mae
from .features import DAY_AHEAD_FEATURES, INTRADAY_FEATURES
from .models import build
from .models.gbm import DEFAULTS as GBM_DEFAULTS

log = logging.getLogger(__name__)

SARIMA_GRID = [((1, 0, 0), (0, 1, 1, 14)), ((1, 0, 1), (0, 1, 1, 14)), ((2, 0, 0), (0, 1, 1, 14)),
               ((2, 0, 1), (0, 1, 1, 14)), ((1, 0, 1), (1, 1, 1, 14))]
ADDITIVE_GRID = dict(fourier_order=[3, 5, 7], n_changepoints=[0, 2, 4], alpha=[0.1, 1.0, 10.0])
GBM_SPACE = dict(learning_rate=[0.03, 0.05, 0.1], max_iter=[200, 400, 800],
                 max_leaf_nodes=[15, 31, 63], min_samples_leaf=[20, 40, 80],
                 l2_regularization=[0.0, 1.0, 5.0], loss=["squared_error", "absolute_error"])
LSTM_GRID = dict(hidden=[32, 64], lr=[1e-3, 3e-3], dropout=[0.0, 0.2])


def _score(p: pd.DataFrame, task: str) -> float:
    q = p[(p["task"] == task) & (p["is_imputed"] == 0)]
    return mae(q["y"], q["yhat"])


def tune(feat: pd.DataFrame, intra: pd.DataFrame, ev: C.EvalConfig, quick: bool = False,
         seed: int = 0) -> Dict:
    block = ev.validation_block
    rng = np.random.default_rng(seed)
    records: List[Dict] = []
    best: Dict[str, Dict] = {"seasonal_naive": {}}

    # ---------------- SARIMA
    grid = SARIMA_GRID[:2] if quick else SARIMA_GRID
    scores = []
    for order, sorder in grid:
        params = {"order": order, "seasonal_order": sorder}
        p, _ = run_fold("sarima", params, feat, intra, block, "val", intraday=False)
        s = _score(p, "day_ahead")
        scores.append((s, params))
        records.append({"model": "sarima", "params": json.dumps(params), "val_mae_day_ahead": s})
    best["sarima"] = min(scores, key=lambda t: t[0])[1]

    # ---------------- additive
    keys = list(ADDITIVE_GRID)
    combos = list(itertools.product(*ADDITIVE_GRID.values()))
    if quick:
        combos = combos[::6]
    scores = []
    for vals in combos:
        params = dict(zip(keys, vals))
        p, _ = run_fold("additive", params, feat, intra, block, "val", intraday=False)
        s = _score(p, "day_ahead")
        scores.append((s, params))
        records.append({"model": "additive", "params": json.dumps(params), "val_mae_day_ahead": s})
    best["additive"] = min(scores, key=lambda t: t[0])[1]

    # ---------------- GBM (random search, then feature selection)
    def sample():
        return {k: (v[int(rng.integers(len(v)))]) for k, v in GBM_SPACE.items()}

    n_day, n_int = (4, 3) if quick else (16, 10)
    cands = [dict(GBM_DEFAULTS)] + [sample() for _ in range(n_day - 1)]
    train, test, full, tr_i, te_i = split(feat, intra, *block)
    scores = []
    for params in cands:
        m = build("gbm", {"day_ahead_params": params}).fit(train)
        s = mae(test["ci"], m.predict_day_ahead(test, full))
        scores.append((s, params))
        records.append({"model": "gbm_day_ahead", "params": json.dumps(params), "val_mae_day_ahead": s})
    gbm_day = min(scores, key=lambda t: t[0])[1]
    cands = [dict(GBM_DEFAULTS)] + [sample() for _ in range(n_int - 1)]
    scores = []
    for params in cands:
        m = build("gbm", {"day_ahead_params": gbm_day, "intraday_params": params}).fit(train, tr_i)
        s = mae(te_i["ci"], m.predict_intraday(te_i, full))
        scores.append((s, params))
        records.append({"model": "gbm_intraday", "params": json.dumps(params), "val_mae_intraday": s})
    gbm_int = min(scores, key=lambda t: t[0])[1]

    m = build("gbm", {"day_ahead_params": gbm_day, "intraday_params": gbm_int}).fit(train, tr_i)
    imp_day = permutation_importance(m.m_day, test[DAY_AHEAD_FEATURES], test["ci"], n_repeats=5,
                                     scoring="neg_mean_absolute_error", random_state=seed)
    te_s = te_i.sample(min(len(te_i), 20000), random_state=seed)
    imp_int = permutation_importance(m.m_intra, te_s[INTRADAY_FEATURES], te_s["ci"], n_repeats=3,
                                     scoring="neg_mean_absolute_error", random_state=seed)
    imp = pd.concat([
        pd.DataFrame({"task": "day_ahead", "feature": DAY_AHEAD_FEATURES,
                      "importance": imp_day.importances_mean, "sd": imp_day.importances_std}),
        pd.DataFrame({"task": "intraday", "feature": INTRADAY_FEATURES,
                      "importance": imp_int.importances_mean, "sd": imp_int.importances_std}),
    ])
    keep_day = [f for f, v in zip(DAY_AHEAD_FEATURES, imp_day.importances_mean)
                if v > 0 or f == "corridor_code"]
    keep_int = [f for f, v in zip(INTRADAY_FEATURES, imp_int.importances_mean)
                if v > 0 or f in ("corridor_code", "horizon")]
    # keep the selection only if it does not hurt validation accuracy
    m_sel = build("gbm", {"day_ahead_params": gbm_day, "intraday_params": gbm_int,
                          "features_day": keep_day, "features_intra": keep_int}).fit(train, tr_i)
    s_full = (mae(test["ci"], m.predict_day_ahead(test, full)),
              mae(te_i["ci"], m.predict_intraday(te_i, full)))
    s_sel = (mae(test["ci"], m_sel.predict_day_ahead(test, full)),
             mae(te_i["ci"], m_sel.predict_intraday(te_i, full)))
    best["gbm"] = {"day_ahead_params": gbm_day, "intraday_params": gbm_int,
                   "features_day": keep_day if s_sel[0] <= s_full[0] else DAY_AHEAD_FEATURES,
                   "features_intra": keep_int if s_sel[1] <= s_full[1] else INTRADAY_FEATURES}
    selection = {"all_features_val_mae": s_full, "selected_features_val_mae": s_sel,
                 "dropped_day_ahead": sorted(set(DAY_AHEAD_FEATURES) - set(best["gbm"]["features_day"])),
                 "dropped_intraday": sorted(set(INTRADAY_FEATURES) - set(best["gbm"]["features_intra"]))}

    # ---------------- LSTM
    keys = list(LSTM_GRID)
    combos = list(itertools.product(*LSTM_GRID.values()))
    if quick:
        combos = combos[:2]
    scores = []
    for vals in combos:
        params = dict(zip(keys, vals))
        if quick:
            params["max_epochs"] = 5
        p, _ = run_fold("lstm", params, feat, intra, block, "val", intraday=True)
        s_d, s_i = _score(p, "day_ahead"), _score(p, "intraday")
        scores.append(((s_d + s_i) / 2, params))
        records.append({"model": "lstm", "params": json.dumps(params), "val_mae_day_ahead": s_d,
                        "val_mae_intraday": s_i})
    best["lstm"] = min(scores, key=lambda t: t[0])[1]

    # seasonal naive validation score for reference
    p, _ = run_fold("seasonal_naive", None, feat, intra, block, "val")
    records.append({"model": "seasonal_naive", "params": "{}",
                    "val_mae_day_ahead": _score(p, "day_ahead"),
                    "val_mae_intraday": _score(p, "intraday")})
    return {"best": best, "trials": pd.DataFrame(records), "importance": imp,
            "feature_selection": selection}
