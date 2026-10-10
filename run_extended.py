"""Extended experiment: does a longer record (18 months) improve the forecasts?

    python run_extended.py            # full run (about 1.5-2.5 hours on a laptop)
    python run_extended.py --quick    # small test run (one block, short LSTM training)

The main study (January-June 2025) is not touched. This script:
  1. generates the same calibrated data for 1 January 2025 - 30 June 2026, with
     real Open-Meteo rainfall, into runs/extended/
  2. reuses the hyperparameters tuned in the main study, so that only the amount
     of training data changes
  3. tests every model on four 2026 blocks that mirror the 2025 test blocks:
       LONG  - trained on all earlier data (14-17 months)
       SHORT - trained on only as many days as the main study had before the
               matching 2025 block (68, 96, 131 and 166 days)
  4. compares LONG with SHORT on the same days (MAE, change, Diebold-Mariano test)
     and writes runs/extended/outputs/tables/extended_comparison.csv,
     runs/extended/outputs/figures/extended_history_length.png and
     runs/extended/outputs/extended_report.txt
Run the main study (python run_pipeline.py) first: its tuned hyperparameters are needed.
"""
from __future__ import annotations

import os
import sys

os.environ["HTF_PERIOD"] = "extended"          # must be set before htf is imported
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 2))

import argparse
import json
import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import run_pipeline as RP
from htf import backtest as B
from htf import config as C
from htf import evaluation as EV
from htf.models import LABELS
from htf.plotstyle import MODEL_COLORS, TEXT, plt

log = logging.getLogger("extended")
MAIN_TABLES = C.ROOT / "outputs" / "tables"
# start dates of the main study's 2025 test blocks; the SHORT history for each 2026
# block has the same length as the history the main study had before its block
MAIN_BLOCK_STARTS = ["2025-03-10", "2025-04-07", "2025-05-12", "2025-06-16"]
SHORT_WINDOWS = [(pd.Timestamp(s) - pd.Timestamp("2025-01-01")).days for s in MAIN_BLOCK_STARTS]
ORDER = ["seasonal_naive", "sarima", "additive", "gbm", "lstm"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--offline-rain", action="store_true")
    ap.add_argument("--skip-long", action="store_true",
                    help="reuse an existing LONG run and only redo the SHORT comparison")
    args = ap.parse_args()

    # 1. hyperparameters from the main study
    src = MAIN_TABLES / "selected_params.json"
    if not src.exists():
        sys.exit("Run the main study first (python run_pipeline.py): "
                 f"{src} with the tuned hyperparameters was not found.")
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, C.TABLE_DIR / "selected_params.json")

    # 2. LONG run with the normal pipeline (no tuning, no sensitivity, no deployment)
    flags = (["--quick"] if args.quick else []) + (["--offline-rain"] if args.offline_rain else [])
    if not args.skip_long:
        RP.main(["--stages", "data", "eda", "backtest", "analysis", "figures", "manifest"] + flags)
    else:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    # 3. SHORT run on the same blocks
    ds = RP.load_dataset()
    cfg = C.RunConfig(quick=args.quick)
    blocks = cfg.ev.test_blocks[:1] if args.quick else cfg.ev.test_blocks
    windows = SHORT_WINDOWS[:len(blocks)]
    params = RP.quick_params(RP.selected_params(), args.quick)
    log.info("SHORT-history backtest with training windows %s days", windows)
    pred_s, tim_s, sc_s = B.run_backtest(ds["feat"], ds["intra"], params, blocks, cfg.models,
                                         windows=windows)
    pred_s.to_csv(C.OUTPUT_DIR / "predictions_short_history.csv.gz", index=False)

    # 4. comparison
    pred_l = pd.read_csv(C.OUTPUT_DIR / "predictions.csv.gz", parse_dates=["timestamp", "issue_ts"])
    pred_l = pred_l[pred_l["fold"].isin(pred_s["fold"].unique())]
    sc_l = pd.read_csv(C.TABLE_DIR / "mase_scales.csv")
    long_s = EV.summarise(pred_l, sc_l)
    short_s = EV.summarise(pred_s, sc_s)
    m = long_s[["task", "model", "MAE", "RMSE"]].merge(
        short_s[["task", "model", "MAE", "RMSE"]], on=["task", "model"], suffixes=("_long", "_short"))
    m["MAE_change_pct"] = 100 * (m["MAE_long"] / m["MAE_short"] - 1)
    rows = []
    for task in ["day_ahead", "intraday"]:
        Ll = EV.daily_loss(pred_l, task)
        Ls = EV.daily_loss(pred_s, task)
        for mod in ORDER:
            if mod in Ll and mod in Ls:
                idx = Ll.index.intersection(Ls.index)
                r = EV.dm_test(Ll.loc[idx, mod].to_numpy(), Ls.loc[idx, mod].to_numpy())
                rows.append({"task": task, "model": mod, "dm_long_vs_short": r["dm"],
                             "p_value": r["p_value"], "days": r["n"]})
    m = m.merge(pd.DataFrame(rows), on=["task", "model"], how="left")
    for col in ["long", "short"]:
        m[f"rank_{col}"] = m[m["model"] != "oracle"].groupby("task")[f"MAE_{col}"].rank()
    main_p = MAIN_TABLES / "model_comparison.csv"
    if main_p.exists():
        mm = pd.read_csv(main_p)[["task", "model", "MAE"]].rename(columns={"MAE": "MAE_main_2025"})
        m = m.merge(mm, on=["task", "model"], how="left")
    m["label"] = m["model"].map(LABELS)
    m = m.sort_values(["task", "MAE_long"]).round(4)
    m.to_csv(C.TABLE_DIR / "extended_comparison.csv", index=False)

    # figure
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0))
    for ax, task, title in zip(axes, ["day_ahead", "intraday"], ["Next day", "Next 1-6 hours"]):
        d = m[(m["task"] == task) & (m["model"] != "oracle")].set_index("model").reindex(ORDER)
        y = np.arange(len(ORDER))
        ax.barh(y - 0.2, d["MAE_short"], height=0.38, color="#c9c8c3", label="Short history")
        ax.barh(y + 0.2, d["MAE_long"], height=0.38, color=[MODEL_COLORS[x] for x in ORDER],
                label="Long history")
        ax.set_yticks(y, [LABELS[x] for x in ORDER], fontsize=8)
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlabel("MAE (index points)")
        ax.grid(axis="y", visible=False)
    axes[0].legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "extended_history_length.png")
    plt.close(fig)

    # report
    lines = ["Extended experiment: 18 months of data (January 2025 - June 2026)",
             f"Test blocks: {', '.join(f'{a} to {b}' for a, b in blocks)}",
             f"SHORT training windows (days): {windows}", ""]
    for task in ["day_ahead", "intraday"]:
        lines.append(f"{task}:  MAE short -> long  (change, DM p-value)")
        for _, r in m[m["task"] == task].iterrows():
            pv = "" if pd.isna(r.get("p_value")) else f", p = {r['p_value']:.3f}"
            lines.append(f"  {r['label']:<26} {r['MAE_short']:.3f} -> {r['MAE_long']:.3f}"
                         f"  ({r['MAE_change_pct']:+.1f} %{pv})")
        lines.append("")
    rep = "\n".join(lines)
    (C.OUTPUT_DIR / "extended_report.txt").write_text(rep, encoding="utf-8")
    print(rep)
    print(f"Results in {C.OUTPUT_DIR}")


if __name__ == "__main__":
    main()
