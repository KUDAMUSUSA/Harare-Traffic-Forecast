"""Unit tests:  python -m pytest -q"""
import warnings

import numpy as np
import pandas as pd
import pytest

from htf import cleaning as CL
from htf import config as C
from htf import data_sources as DS
from htf import evaluation as EV
from htf import features as F
from htf import generator as G
from htf import integration as I


@pytest.fixture(scope="module")
def data():
    cal = DS.build_calendar()
    rain = DS.standin_rainfall()
    fr = G.make_frame(cal, I.rain_for_readings(rain))
    g = C.GeneratorConfig()
    calib = G.calibrate(fr, g)
    truth = G.generate(fr, g, calib)
    raw, art = G.inject_artefacts(truth, g)
    panel, log = CL.clean(raw, cal)
    feat = F.build_features(I.integrate(panel, cal, rain))
    return dict(cal=cal, rain=rain, fr=fr, g=g, calib=calib, truth=truth, raw=raw, panel=panel,
                log=log, feat=feat)


def test_grid_size(data):
    assert len(data["truth"]) == 27_874
    assert len(data["panel"]) == 27_874
    assert data["panel"][["corridor_id", "timestamp"]].duplicated().sum() == 0


def test_calibration_targets(data):
    assert abs(data["calib"]["calibrated_speed"] - 32.3) < 0.01
    t = data["truth"]
    wk = t["date"].isin(data["cal"].loc[data["cal"]["day_type"].isin(["weekday", "friday"]), "date"])
    daily = t[wk].groupby("date")["inbound_volume"].sum().mean()
    assert abs(daily / 170_000 - 1) < 0.02


def test_holidays():
    cal = DS.build_calendar()
    hol = set(cal.loc[cal["is_holiday"] == 1, "date"].dt.strftime("%Y-%m-%d"))
    assert {"2025-01-01", "2025-04-18", "2025-04-21", "2025-05-01", "2025-05-26"} <= hol


def test_cleaning_removes_faults(data):
    p = data["panel"]
    assert p["avg_speed_kmh"].between(2, 120).all()
    assert p["ci"].between(0, 100).all()
    assert data["log"]["key_duplicates_removed"] + data["log"]["exact_duplicates_removed"] > 0
    assert p["is_imputed"].sum() == data["log"]["missing_speed_after_grid"]


def test_rain_alignment():
    rain = pd.DataFrame({"timestamp": pd.date_range("2025-01-01", periods=48, freq="h"),
                         "rain_mm": 0.0})
    rain.loc[rain["timestamp"] == "2025-01-01 08:00", "rain_mm"] = 5.0   # fell 07:00-08:00
    r = I.rain_for_readings(rain)
    assert r.loc[(r["hour"] == 7) & (r["date"] == "2025-01-01"), "rain_mm"].item() == 5.0
    assert r.loc[(r["hour"] == 8) & (r["date"] == "2025-01-01"), "rain_prev_mm"].item() == 5.0


def test_lags_use_only_past(data):
    f = data["feat"].sort_values(["corridor_id", "timestamp"])
    one = f[f["corridor_id"] == "C01"].set_index("timestamp")
    t = pd.Timestamp("2025-03-12 08:00")
    assert one.loc[t, "ci_lag1d"] == pytest.approx(one.loc[t - pd.Timedelta(days=1), "ci"])
    assert one.loc[t, "ci_lag7d"] == pytest.approx(one.loc[t - pd.Timedelta(days=7), "ci"])


def test_metrics_and_dm():
    y = np.array([10.0, 20, 30, 40])
    assert EV.mae(y, y + 2) == 2
    assert EV.rmse(y, y + np.array([1, -1, 1, -1])) == 1
    rng = np.random.default_rng(0)
    e = rng.normal(size=200)
    r = EV.dm_test(0.5 * e, e)
    assert r["dm"] < 0 and r["p_value"] < 0.01
    r2 = EV.dm_test(e, e + rng.normal(scale=1e-3, size=200))
    assert r2["p_value"] > 0.01


def test_sarima_state_space_forecast_matches_statsmodels(data):
    from htf.models.sarima import SarimaModel, sarima_exog
    f = data["feat"]
    one = f[f["corridor_id"] == "C01"].sort_values("timestamp")
    train = one[one["date"] < "2025-03-01"]
    m = SarimaModel(maxiter=50, n_jobs=1).fit(train)
    full = one[one["date"] <= "2025-03-05"]
    target = one[one["date"] == pd.Timestamp("2025-03-04")]
    mine = m.predict_day_ahead(target, full)
    hist = one[one["timestamp"] <= "2025-03-03 19:00"]
    u = hist["ci"].to_numpy() - sarima_exog(hist).to_numpy() @ m.beta["C01"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = m._model(u).filter(m.coef["C01"])
        ref = res.forecast(14) + sarima_exog(target).to_numpy() @ m.beta["C01"]
    assert np.allclose(np.clip(ref, 0, 100), mine, atol=1e-6)


def test_models_run_and_are_finite(data):
    from htf.backtest import run_fold
    feat = data["feat"]
    intra = F.intraday_frame(feat)
    for name, params in [("seasonal_naive", None), ("additive", None),
                         ("gbm", {"day_ahead_params": dict(max_iter=50), "intraday_params": dict(max_iter=50)}),
                         ("lstm", {"max_epochs": 2, "hidden": 16})]:
        p, _ = run_fold(name, params, feat, intra, ("2025-03-10", "2025-03-16"), "t")
        assert p["yhat"].notna().all() and p["yhat"].between(0, 100).all(), name
        assert set(p["task"]) == {"day_ahead", "intraday"}
