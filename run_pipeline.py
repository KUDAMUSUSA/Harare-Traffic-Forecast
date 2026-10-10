"""End-to-end machine learning pipeline (CRISP-DM phases 2-6).

    python run_pipeline.py                 # full run
    python run_pipeline.py --quick         # small run for testing (minutes)
    python run_pipeline.py --stages data eda
    python run_pipeline.py --offline-rain  # no internet: stand-in rainfall (testing only)

Stages: data, eda, tune, backtest, rain, analysis, sensitivity, deploy, figures, manifest
"""
from __future__ import annotations

import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 2))  # avoids a Windows 11 warning

import argparse
import json
import logging
import time
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from htf import analysis as A
from htf import backtest as B
from htf import cleaning as CL
from htf import config as C
from htf import data_sources as DS
from htf import eda as EDA
from htf import evaluation as EV
from htf import features as F
from htf import generator as G
from htf import integration as I
from htf import quality as Q
from htf import tuning as T
from htf import versioning as V
from htf.models import LABELS, build

log = logging.getLogger("pipeline")
ALL_STAGES = ["data", "eda", "tune", "backtest", "rain", "analysis", "sensitivity", "deploy",
              "figures", "manifest"]


# ------------------------------------------------------------------ data
def build_dataset(g: C.GeneratorConfig, offline_rain: bool, save: bool = True,
                  raw_feed: Path = None) -> dict:
    """Obtain -> generate -> inject faults -> assess -> clean -> integrate -> engineer.

    With `raw_feed` (a CSV with columns timestamp, corridor, avg_speed_kmh,
    vehicle_count[, camera_status]) measured readings replace the generator and
    every later stage runs unchanged; the oracle and incident analysis are then
    unavailable because the true data-generating process is unknown.
    """
    cal = DS.build_calendar()
    rain = DS.load_rainfall(offline=offline_rain)
    rain_src = str(rain["source"].iloc[0])
    if raw_feed is None:
        frame = G.make_frame(cal, I.rain_for_readings(rain))
        calib = G.calibrate(frame, g)
        truth = G.generate(frame, g, calib)
        oracle = G.oracle(frame, g, calib)
        raw, artefacts = G.inject_artefacts(truth, g)
    else:
        raw = pd.read_csv(raw_feed)
        raw.insert(0, "ingest_id", np.arange(len(raw)))
        if "camera_status" not in raw:
            raw["camera_status"] = "OK"
        calib, truth, oracle, artefacts = {}, None, None, {"rows_in_raw_feed": len(raw)}
    quality = Q.assess(raw)
    panel, clean_log = CL.clean(raw, cal)
    integrated = I.integrate(panel, cal, rain)
    feat = F.build_features(integrated)
    intra = F.intraday_frame(feat, max_h=6)
    out = dict(feat=feat, intra=intra, truth=truth, oracle=oracle, calib=calib, rain_source=rain_src)
    if save:
        raw.to_csv(C.RAW_DIR / "camera_feed_raw.csv", index=False)
        quality.to_csv(C.TABLE_DIR / "data_quality_assessment.csv", index=False)
        (C.INTERIM_DIR / "cleaning_log.json").write_text(json.dumps(clean_log, indent=2))
        if truth is not None:
            truth.to_csv(C.INTERIM_DIR / "ground_truth.csv", index=False)
            oracle.to_csv(C.INTERIM_DIR / "oracle_forecast.csv", index=False)
            G.save_generation_report(C.INTERIM_DIR / "generation_report.json", calib, artefacts,
                                     truth, g, rain_src)
        else:
            for f in ("ground_truth.csv", "oracle_forecast.csv"):
                (C.INTERIM_DIR / f).unlink(missing_ok=True)
            (C.INTERIM_DIR / "generation_report.json").write_text(json.dumps(
                {"rain_source": rain_src, "calibration": {}, "measured_feed": str(raw_feed),
                 "artefacts": artefacts}, indent=2))
        (C.INTERIM_DIR / "integration_checks.json").write_text(
            json.dumps(I.integration_checks(integrated), indent=2))
        integrated.to_csv(C.PROCESSED_DIR / "panel_clean.csv", index=False)
        feat.to_csv(C.PROCESSED_DIR / "features_day_ahead.csv", index=False)
        F.data_dictionary().to_csv(C.PROCESSED_DIR / "data_dictionary.csv", index=False)
        DS.write_source_manifest(C.RAW_DIR / "sources.json", rain)
        log.info("Data stage done: %d rows, rainfall source %s", len(feat), rain_src)
    return out


def load_dataset() -> dict:
    feat = pd.read_csv(C.PROCESSED_DIR / "features_day_ahead.csv",
                       parse_dates=["timestamp", "date"])
    tp, op = C.INTERIM_DIR / "ground_truth.csv", C.INTERIM_DIR / "oracle_forecast.csv"
    truth = pd.read_csv(tp, parse_dates=["timestamp", "date"]) if tp.exists() else None
    oracle = pd.read_csv(op, parse_dates=["timestamp"]) if op.exists() else None
    rep = json.loads((C.INTERIM_DIR / "generation_report.json").read_text())
    return dict(feat=feat, intra=F.intraday_frame(feat, 6), truth=truth, oracle=oracle,
                calib=rep["calibration"], rain_source=rep["rain_source"])


# ------------------------------------------------------------------ helpers
def selected_params() -> dict:
    p = C.TABLE_DIR / "selected_params.json"
    return json.loads(p.read_text()) if p.exists() else {}


def quick_params(params: dict, quick: bool) -> dict:
    if quick:
        params = json.loads(json.dumps(params))
        params.setdefault("lstm", {})["max_epochs"] = 5
    return params


def comparison_table(pred, timings, scales) -> pd.DataFrame:
    s = EV.summarise(pred, scales)
    t = timings.groupby("model")[["fit_seconds", "predict_day_ahead_seconds",
                                  "predict_intraday_seconds"]].mean().reset_index()
    s = s.merge(t, on="model", how="left")
    s["label"] = s["model"].map(LABELS)
    return s.sort_values(["task", "MASE"])


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--stages", nargs="+", default=ALL_STAGES, choices=ALL_STAGES)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--offline-rain", action="store_true")
    ap.add_argument("--raw-feed", type=Path, default=None,
                    help="CSV of measured corridor readings to use instead of the generator")
    ap.add_argument("--sensitivity-blocks", type=int, nargs="+", default=[2, 4],
                    help="test blocks (1-4) used for the sensitivity runs")
    args = ap.parse_args(argv)

    C.OUTPUT_DIR.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(C.OUTPUT_DIR / "pipeline.log", mode="a")])
    cfg = C.RunConfig(offline_rain=args.offline_rain, quick=args.quick)
    blocks = cfg.ev.test_blocks[:1] if args.quick else cfg.ev.test_blocks
    t_start = time.time()
    ds = None

    if "data" in args.stages:
        ds = build_dataset(cfg.gen, cfg.offline_rain, raw_feed=args.raw_feed)
    ds = ds or load_dataset()
    if ds["rain_source"] != "open-meteo-era5":
        log.warning("Rainfall source is '%s'. Results are NOT final; rerun with internet access.",
                    ds["rain_source"])
    feat, intra = ds["feat"], ds["intra"]

    if "eda" in args.stages:
        res = EDA.run(feat)
        log.info("EDA done (OLS R2 = %.3f)", res["ols_r2"])

    if "tune" in args.stages:
        tuned = T.tune(feat, intra, cfg.ev, quick=args.quick)
        (C.TABLE_DIR / "selected_params.json").write_text(json.dumps(tuned["best"], indent=2))
        tuned["trials"].to_csv(C.TABLE_DIR / "tuning_trials.csv", index=False)
        tuned["importance"].to_csv(C.TABLE_DIR / "permutation_importance.csv", index=False)
        (C.TABLE_DIR / "feature_selection.json").write_text(
            json.dumps(tuned["feature_selection"], indent=2, default=float))
        log.info("Tuning done: %s", json.dumps(tuned["best"], default=str)[:400])
    params = quick_params(selected_params(), args.quick)

    if "backtest" in args.stages:
        pred, timings, scales = B.run_backtest(feat, intra, params, blocks, cfg.models,
                                               oracle=ds["oracle"])
        pred.to_csv(C.OUTPUT_DIR / "predictions.csv.gz", index=False)
        timings.to_csv(C.TABLE_DIR / "timings.csv", index=False)
        scales.to_csv(C.TABLE_DIR / "mase_scales.csv", index=False)
        comp = comparison_table(pred, timings, scales)
        comp.to_csv(C.TABLE_DIR / "model_comparison.csv", index=False)
        log.info("Backtest done\n%s", comp[["task", "model", "MAE", "RMSE", "MASE"]].round(3))

    if "rain" in args.stages:
        pr, tr, sc = B.run_backtest(feat, intra, params, blocks,
                                    [m for m in cfg.models if m != "seasonal_naive"],
                                    rain_mode="climatology", intraday=False)
        base = pd.read_csv(C.TABLE_DIR / "model_comparison.csv")
        known = base[base["task"] == "day_ahead"][["model", "MAE", "MASE"]]
        unk = EV.summarise(pr, sc)[["model", "MAE", "MASE"]]
        r = known.merge(unk, on="model", suffixes=("_rain_known", "_rain_unknown"))
        r["MAE_increase_pct"] = 100 * (r["MAE_rain_unknown"] / r["MAE_rain_known"] - 1)
        r.to_csv(C.TABLE_DIR / "rain_unknown_comparison.csv", index=False)
        log.info("Rain-unknown experiment done\n%s", r.round(3))

    if "analysis" in args.stages:
        pred = pd.read_csv(C.OUTPUT_DIR / "predictions.csv.gz", parse_dates=["timestamp", "issue_ts"])
        scales = pd.read_csv(C.TABLE_DIR / "mase_scales.csv")
        summ = EV.summarise(pred, scales)
        A.error_breakdown(pred, feat, ds.get("truth")).to_csv(C.TABLE_DIR / "error_breakdown.csv", index=False)
        A.horizon_curve(pred).to_csv(C.TABLE_DIR / "intraday_horizon_curve.csv", index=False)
        A.oracle_gap(summ).to_csv(C.TABLE_DIR / "oracle_gap.csv", index=False)
        A.corridor_accuracy(pred).to_csv(C.TABLE_DIR / "corridor_accuracy.csv", index=False)
        models_only = pred[pred["model"] != "oracle"]
        best_day = summ[(summ.task == "day_ahead") & (summ.model != "oracle")].sort_values("MASE").iloc[0]["model"]
        dm = pd.concat([EV.dm_table(models_only, "day_ahead"), EV.dm_table(models_only, "intraday"),
                        EV.dm_table(models_only, "day_ahead", reference=best_day)])
        dm.to_csv(C.TABLE_DIR / "dm_tests.csv", index=False)
        pd.concat([EV.dm_corridor_counts(models_only, "day_ahead"),
                   EV.dm_corridor_counts(models_only, "intraday")]).to_csv(
            C.TABLE_DIR / "dm_corridor_counts.csv", index=False)
        log.info("Analysis done")

    if "sensitivity" in args.stages and ds.get("truth") is None:
        log.info("Sensitivity analysis skipped: it varies the simulation, which a measured feed lacks")
    elif "sensitivity" in args.stages:
        chosen = [cfg.ev.test_blocks[i - 1] for i in args.sensitivity_blocks]
        if args.quick:
            chosen = chosen[:1]
        scen = dict(list(A.SCENARIOS.items())[:2]) if args.quick else A.SCENARIOS
        ranks, rows = {}, []
        for name, fn in scen.items():
            g = fn(cfg.gen)
            d = build_dataset(g, cfg.offline_rain, save=False)
            p, t, s = B.run_backtest(d["feat"], d["intra"], params, chosen, cfg.models,
                                     intraday=False, oracle=d["oracle"])
            summ = EV.summarise(p, s)
            summ["scenario"] = name
            rows.append(summ)
            ranks[name] = A.rank_table(summ)
            log.info("Sensitivity scenario %s done", name)
        pd.concat(rows).to_csv(C.TABLE_DIR / "sensitivity_results.csv", index=False)
        rk = pd.DataFrame(ranks)
        rk.to_csv(C.TABLE_DIR / "sensitivity_ranks.csv")
        A.kendall_vs_base(rk).to_csv(C.TABLE_DIR / "sensitivity_kendall.csv", index=False)

    if "deploy" in args.stages:
        comp = pd.read_csv(C.TABLE_DIR / "model_comparison.csv")
        comp = comp[comp["model"] != "oracle"]
        best = {task: comp[comp["task"] == task].sort_values("MASE").iloc[0]["model"]
                for task in ["day_ahead", "intraday"]}
        C.DEPLOY_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        fitted = {}
        for name in set(best.values()):
            fitted[name] = build(name, params.get(name)).fit(feat, intra)
        bundle = {"best": best, "models": fitted, "params": params,
                  "trained_until": str(feat["date"].max().date()), "calibration": ds["calib"],
                  "generator_config": asdict(cfg.gen), "rain_source": ds["rain_source"],
                  "corridors": C.CORRIDORS}
        joblib.dump(bundle, C.DEPLOY_MODEL_DIR / "bundle.joblib")
        log.info("Deployed models: %s", best)

    if "figures" in args.stages:
        from htf import report_figures
        report_figures.make_all(feat)

    if "manifest" in args.stages:
        files = [C.RAW_DIR / "camera_feed_raw.csv", C.RAW_DIR / "holidays_zimbabwe.csv",
                 DS.RAIN_CACHE, DS.STANDIN_RAIN, C.PROCESSED_DIR / "panel_clean.csv",
                 C.PROCESSED_DIR / "features_day_ahead.csv", C.DEPLOY_MODEL_DIR / "bundle.joblib"]
        V.write_manifest(C.OUTPUT_DIR / "run_manifest.json", files,
                         {"generator": asdict(cfg.gen), "evaluation": asdict(cfg.ev),
                          "quick": args.quick, "rain_source": ds["rain_source"]}, C.ROOT)
    log.info("Pipeline finished in %.1f minutes", (time.time() - t_start) / 60)


if __name__ == "__main__":
    main()
