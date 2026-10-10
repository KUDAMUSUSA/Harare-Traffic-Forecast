"""Figures for Chapters 3 and 4."""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from . import config as C
from .models import LABELS
from .plotstyle import GRID, MODEL_COLORS, NEUTRAL, SERIES, TEXT, TEXT2, plt

MODEL_ORDER = ["seasonal_naive", "sarima", "additive", "gbm", "lstm"]


# ---------------------------------------------------------------- Chapter 3
def _box(ax, x, y, w, h, text, fc="#eef4fc", ec=SERIES[0], size=9, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=TEXT,
            weight=weight, wrap=True)


def _arrow(ax, x0, y0, x1, y1, style="-|>", color=TEXT2, rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=11,
                                 color=color, lw=1.2, connectionstyle=f"arc3,rad={rad}"))


def fig_crisp_dm(path):
    fig, ax = plt.subplots(figsize=(6.5, 4.7))
    ax.set_xlim(-0.1, 11.1), ax.set_ylim(0, 7.5), ax.axis("off")
    phases = [
        ("1. Business understanding", "Reactive congestion\nmanagement; five objectives"),
        ("2. Data understanding", "Calendar, holidays, rainfall,\ncalibration figures; EDA"),
        ("3. Data preparation", "Generate, assess quality,\nclean, merge, engineer"),
        ("4. Modelling", "Naive, SARIMA, additive,\nGBM, LSTM; tuning"),
        ("5. Evaluation", "Four test blocks; MAE, RMSE,\nMASE, DM test, oracle"),
        ("6. Deployment", "FastAPI service, dashboard,\ncamera data interface"),
    ]
    cx, cy = 5.5, 3.7
    ang = np.deg2rad(np.array([90, 30, -30, -90, -150, 150]))
    pos = [(cx + 3.95 * np.cos(a), cy + 2.9 * np.sin(a)) for a in ang]
    w, h = 2.9, 1.2
    for (t, sub), (x, y) in zip(phases, pos):
        _box(ax, x - w / 2, y - h / 2, w, h, "", fc="#eef4fc")
        ax.text(x, y + 0.27, t, ha="center", va="center", fontsize=8.5, weight="bold", color=TEXT)
        ax.text(x, y - 0.2, sub, ha="center", va="center", fontsize=7, color=TEXT2,
                linespacing=1.25)
    def exit_t(dx, dy, gap=0.1):
        """Fraction of the centre-to-centre segment that lies inside a box."""
        tx = (w / 2 + gap) / abs(dx) if dx else np.inf
        ty = (h / 2 + gap) / abs(dy) if dy else np.inf
        return min(tx, ty)

    for i in range(6):
        (x0, y0), (x1, y1) = pos[i], pos[(i + 1) % 6]
        dx, dy = x1 - x0, y1 - y0
        t = exit_t(dx, dy)
        _arrow(ax, x0 + t * dx, y0 + t * dy, x1 - t * dx, y1 - t * dy)
    ax.add_patch(plt.Circle((cx, cy), 0.95, fc="#fdf0ea", ec=SERIES[1], lw=1.2))
    ax.text(cx, cy, "Harare\ncorridor data", ha="center", va="center", fontsize=8.5, weight="bold")
    # iteration: evaluation results send the project back to earlier phases
    _arrow(ax, pos[4][0] + w / 2 + 0.1, pos[4][1] + 0.25, pos[2][0] - w / 2 - 0.1, pos[2][1] + 0.25,
           color=SERIES[1], rad=0.3)
    ax.text(cx, pos[4][1] - 0.62, "iterate", color=SERIES[1], fontsize=7.5, style="italic",
            ha="center")
    fig.savefig(path)
    plt.close(fig)


def fig_architecture(path):
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    ax.set_xlim(0, 11.2), ax.set_ylim(-0.4, 7), ax.axis("off")
    col = {"real": ("#e6f6f0", SERIES[2]), "sim": ("#fdf0ea", SERIES[1]),
           "proc": ("#eef4fc", SERIES[0]), "out": ("#f0eefc", SERIES[6])}
    _box(ax, 0.1, 5.6, 2.5, 0.9, "Calendar and\npublic holidays", *col["real"], size=7.5)
    _box(ax, 0.1, 4.4, 2.5, 0.9, "Open-Meteo hourly\nrainfall (ERA5)", *col["real"], size=7.5)
    _box(ax, 0.1, 3.2, 2.5, 0.9, "Calibration figures:\n170,000 veh, 32.3 km/h", *col["real"], size=7.5)
    _box(ax, 3.2, 4.4, 2.4, 1.4, "Calibrated\ngenerator (BPR)\nand oracle", *col["sim"], size=7.5)
    _box(ax, 3.2, 2.6, 2.4, 1.1, "Raw feed with\ncamera-type faults", *col["sim"], size=7.5)
    for y in (6.05, 4.85, 3.65):
        _arrow(ax, 2.6, y, 3.2, 5.1)
    _arrow(ax, 4.4, 4.4, 4.4, 3.7)
    steps = ["Quality\nassessment", "Cleaning and\nimputation", "Integration\n(date, hour)",
             "Feature\nengineering"]
    for i, s_ in enumerate(steps):
        _box(ax, 6.2, 5.7 - i * 1.25, 2.0, 0.9, s_, *col["proc"], size=7.5)
        if i:
            _arrow(ax, 7.2, 5.7 - (i - 1) * 1.25, 7.2, 5.7 - i * 1.25 + 0.9)
    _arrow(ax, 5.6, 3.15, 6.2, 6.15)
    _box(ax, 8.9, 4.7, 2.2, 1.5, "Five models tuned\non the validation\nblock", *col["out"], size=7.5)
    _box(ax, 8.9, 2.6, 2.2, 1.5, "Rolling-origin\nevaluation on\nfour test blocks", *col["out"], size=7.5)
    _box(ax, 8.9, 0.5, 2.2, 1.5, "FastAPI service\nand dashboard", *col["out"], size=7.5)
    _arrow(ax, 8.2, 2.45, 8.9, 5.45)
    _arrow(ax, 10.0, 4.7, 10.0, 4.1)
    _arrow(ax, 10.0, 2.6, 10.0, 2.0)
    _box(ax, 3.2, 0.8, 5.0, 0.9, "Camera system readings (POST /api/readings)", "#ffffff", NEUTRAL,
         size=7.5)
    _arrow(ax, 8.2, 1.25, 8.9, 1.25)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c[0], ec=c[1]) for c in col.values()]
    ax.legend(handles, ["Real input", "Simulated", "Preparation", "Modelling and use"],
              loc="lower left", bbox_to_anchor=(0.0, -0.04), ncol=4, fontsize=7.5)
    fig.savefig(path)
    plt.close(fig)


def fig_backtest_design(path, ev=None):
    ev = ev or C.EvalConfig()
    start, end = pd.Timestamp(C.START_DATE), pd.Timestamp(C.END_DATE)
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    rows = [("Validation", ev.validation_block)] + \
           [(f"Test block {i}", b) for i, b in enumerate(ev.test_blocks, 1)]
    for j, (lab, (s, e)) in enumerate(rows[::-1]):
        s, e = pd.Timestamp(s), pd.Timestamp(e)
        y = j
        ax.barh(y, (s - start).days, left=0, color="#cfe0f5", height=0.55, edgecolor="white")
        color = SERIES[1] if lab.startswith("Test") else SERIES[2]
        ax.barh(y, (e - s).days + 1, left=(s - start).days, color=color, height=0.55, edgecolor="white")
        ax.text(-2, y, lab, ha="right", va="center", fontsize=8.5, color=TEXT)
        ax.text((e - start).days + 3, y, f"{s:%d %b} - {e:%d %b}", va="center", fontsize=7.5,
                color=TEXT2)
    months = pd.date_range(start, end, freq="MS")
    ax.set_xticks([(m - start).days for m in months])
    ax.set_xticklabels([m.strftime("%b") for m in months])
    ax.set_yticks([])
    ax.set_xlim(0, (end - start).days + 32)
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c) for c in ("#cfe0f5", SERIES[2], SERIES[1])]
    ax.legend(handles, ["Training (expanding window)", "Validation", "Test"], ncol=3,
              loc="upper center", bbox_to_anchor=(0.45, 1.2), fontsize=8)
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- Chapter 4
def fig_model_comparison(comp: pd.DataFrame, path):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.9), sharey=False)
    for ax, task, title in zip(axes, ["day_ahead", "intraday"], ["Next day", "Next 1-6 hours"]):
        d = comp[comp["task"] == task].set_index("model")
        models = [m for m in MODEL_ORDER if m in d.index]
        y = np.arange(len(models))
        ax.barh(y, d.loc[models, "MAE"], color=[MODEL_COLORS[m] for m in models], height=0.6,
                edgecolor="white")
        for yi, m in zip(y, models):
            ax.text(d.loc[m, "MAE"] + 0.1, yi, f"{d.loc[m, 'MAE']:.2f}", va="center", fontsize=8,
                    color=TEXT)
        if "oracle" in d.index:
            ax.axvline(d.loc["oracle", "MAE"], color=TEXT, lw=1, ls="--")
            ax.text(d.loc["oracle", "MAE"], len(models) - 0.35, " best achievable", fontsize=7,
                    color=TEXT2)
        ax.set_yticks(y, [LABELS[m] for m in models], fontsize=8)
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlabel("MAE (index points)")
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_horizon(curve: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    for m in MODEL_ORDER:
        d = curve[curve["model"] == m]
        if len(d):
            ax.plot(d["horizon"], d["MAE"], marker="o", markersize=4, color=MODEL_COLORS[m],
                    label=LABELS[m])
    ax.set_xlabel("Hours ahead")
    ax.set_ylabel("MAE (index points)")
    ax.set_ylim(0, None)
    ax.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    fig.savefig(path)
    plt.close(fig)


def fig_example(pred: pd.DataFrame, path, corridor=C.PRIMARY_CORRIDOR, fold="block2"):
    p = pred[(pred["task"] == "day_ahead") & (pred["corridor_id"] == corridor) & (pred["fold"] == fold)]
    first = p["timestamp"].min().normalize()
    p = p[p["timestamp"] < first + pd.Timedelta(days=7)]
    fig, ax = plt.subplots(figsize=(6.5, 2.9))
    actual = p[p["model"] == "seasonal_naive"].sort_values("timestamp")
    x = np.arange(len(actual))
    ax.plot(x, actual["y"], color=TEXT, lw=1.6, label="Observed")
    for m in ["seasonal_naive", "sarima", "gbm", "lstm"]:
        d = p[p["model"] == m].sort_values("timestamp")
        if len(d):
            ax.plot(x, d["yhat"], color=MODEL_COLORS[m], lw=1.2, label=LABELS[m],
                    ls="--" if m == "seasonal_naive" else "-")
    ticks = np.arange(0, len(x), C.STEPS_PER_DAY)
    ax.set_xticks(ticks, [d.strftime("%a %d %b") for d in actual["timestamp"].iloc[ticks]], fontsize=7.5)
    ax.set_ylabel("Congestion index")
    ax.legend(ncol=5, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 1.17))
    fig.savefig(path)
    plt.close(fig)


def fig_importance(imp: pd.DataFrame, path, top=12):
    d = imp[imp["task"] == "day_ahead"].sort_values("importance", ascending=False).head(top)
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    y = np.arange(len(d))
    ax.barh(y, d["importance"], xerr=d["sd"], color=SERIES[2], height=0.6,
            error_kw={"ecolor": TEXT2, "lw": 0.8})
    ax.set_yticks(y, d["feature"], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Increase in validation MAE when the feature is permuted")
    ax.grid(axis="y", visible=False)
    fig.savefig(path)
    plt.close(fig)


def make_methodology_figures():
    fig_crisp_dm(C.FIG_DIR / "fig3_1_crisp_dm.png")
    fig_architecture(C.FIG_DIR / "fig3_2_pipeline_architecture.png")
    fig_backtest_design(C.FIG_DIR / "fig3_3_rolling_origin_design.png")


def make_all(feat: pd.DataFrame):
    make_methodology_figures()
    comp_p = C.TABLE_DIR / "model_comparison.csv"
    if comp_p.exists():
        fig_model_comparison(pd.read_csv(comp_p), C.FIG_DIR / "model_comparison.png")
    hc = C.TABLE_DIR / "intraday_horizon_curve.csv"
    if hc.exists():
        fig_horizon(pd.read_csv(hc), C.FIG_DIR / "intraday_horizon_curve.png")
    pp = C.OUTPUT_DIR / "predictions.csv.gz"
    if pp.exists():
        pred = pd.read_csv(pp, parse_dates=["timestamp"])
        folds = pred["fold"].unique()
        fig_example(pred, C.FIG_DIR / "example_forecast_borrowdale.png",
                    fold="block2" if "block2" in folds else folds[0])
    ip = C.TABLE_DIR / "permutation_importance.csv"
    if ip.exists():
        fig_importance(pd.read_csv(ip), C.FIG_DIR / "permutation_importance.png")
