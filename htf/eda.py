"""Descriptive, univariate, bivariate and multivariate statistical analysis."""
from __future__ import annotations

import json
import logging
import warnings
from typing import Dict

import numpy as np
import pandas as pd
from scipy import stats

from . import config as CFG
from .plotstyle import DAYTYPE_COLORS, TEXT2, plt

log = logging.getLogger(__name__)


def descriptive(feat: pd.DataFrame) -> pd.DataFrame:
    cols = {"ci": "Congestion index", "avg_speed_kmh": "Average speed (km/h)",
            "vehicle_count": "Vehicle count (veh/h)", "rain_mm": "Rainfall (mm/h)"}
    rows = []
    for c, label in cols.items():
        s = feat[c]
        rows.append({"variable": label, "n": int(s.count()), "mean": s.mean(), "sd": s.std(),
                     "min": s.min(), "q1": s.quantile(.25), "median": s.median(),
                     "q3": s.quantile(.75), "max": s.max(), "skewness": stats.skew(s),
                     "kurtosis": stats.kurtosis(s)})
    return pd.DataFrame(rows).round(2)


def by_corridor(feat: pd.DataFrame) -> pd.DataFrame:
    names = CFG.corridor_table().set_index("corridor_id")["name"]
    wk = feat[feat["day_type"].isin(["weekday", "friday"])]
    g = wk.groupby("corridor_id").agg(mean_ci=("ci", "mean"), peak_ci=("ci", lambda s: s.quantile(.95)),
                                      mean_speed=("avg_speed_kmh", "mean"),
                                      daily_count=("vehicle_count", lambda s: s.sum() / wk["date"].nunique()))
    g.insert(0, "corridor", names)
    return g.round(1).reset_index()


def hypothesis_tests(feat: pd.DataFrame) -> Dict:
    out: Dict = {}
    from statsmodels.tsa.stattools import adfuller, kpss
    s = feat[feat["corridor_id"] == CFG.PRIMARY_CORRIDOR].sort_values("timestamp")["ci"].to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf = adfuller(s, autolag="AIC")
        kp = kpss(s, regression="c", nlags="auto")
        d = s[CFG.STEPS_PER_DAY:] - s[:-CFG.STEPS_PER_DAY]
        adf_d = adfuller(d, autolag="AIC")
        kp_d = kpss(d, regression="c", nlags="auto")
    out["adf_level"] = {"stat": adf[0], "p": adf[1]}
    out["kpss_level"] = {"stat": kp[0], "p": kp[1]}
    out["adf_seasonal_diff"] = {"stat": adf_d[0], "p": adf_d[1]}
    out["kpss_seasonal_diff"] = {"stat": kp_d[0], "p": kp_d[1]}
    # day type (all hours): Kruskal-Wallis
    groups = [g["ci"].to_numpy() for _, g in feat.groupby("day_type")]
    kw = stats.kruskal(*groups)
    out["kruskal_day_type"] = {"H": kw.statistic, "p": kw.pvalue}
    # rain at weekday peaks: Mann-Whitney
    pk = feat[feat["day_type"].isin(["weekday", "friday"]) & ((feat["is_am_peak"] == 1) | (feat["is_pm_peak"] == 1))]
    wet, dry = pk.loc[pk["rain_any"] == 1, "ci"], pk.loc[pk["rain_any"] == 0, "ci"]
    if len(wet) > 5:
        mw = stats.mannwhitneyu(wet, dry, alternative="greater")
        out["mannwhitney_rain_peak"] = {"U": mw.statistic, "p": mw.pvalue, "n_wet": int(len(wet)),
                                        "median_wet": float(wet.median()), "median_dry": float(dry.median())}
    rho = stats.spearmanr(pk["rain_mm"], pk["ci"])
    out["spearman_rain_ci_peak"] = {"rho": rho.statistic, "p": rho.pvalue}
    # Friday vs Monday-Thursday PM peak
    pm = feat[feat["is_pm_peak"] == 1]
    f, w = pm.loc[pm["day_type"] == "friday", "ci"], pm.loc[pm["day_type"] == "weekday", "ci"]
    mw2 = stats.mannwhitneyu(f, w, alternative="greater")
    out["mannwhitney_friday_pm"] = {"U": mw2.statistic, "p": mw2.pvalue,
                                    "median_friday": float(f.median()), "median_mon_thu": float(w.median())}
    return out


def multivariate_ols(feat: pd.DataFrame) -> pd.DataFrame:
    import statsmodels.formula.api as smf
    d = feat.copy()
    d["hour_f"] = d["hour"].astype(str)
    m = smf.ols("ci ~ C(day_type, Treatment('weekday')) + C(hour_f) + rain_any + rain_x_peak"
                " + rain_prev_mm + C(corridor_id)", data=d).fit(cov_type="HC3")
    t = pd.DataFrame({"coef": m.params, "se": m.bse, "p": m.pvalues})
    keep = ~t.index.str.startswith("C(hour_f)") & ~t.index.str.startswith("C(corridor_id)")
    t = t[keep].round(4).reset_index().rename(columns={"index": "term"})
    t.attrs["r2"] = m.rsquared
    return t


# ----------------------------------------------------------------- figures
def fig_profiles(feat: pd.DataFrame, path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for dt, g in feat.groupby("day_type"):
        prof = g.groupby("hour")["ci"].mean()
        ax.plot(prof.index, prof.values, color=DAYTYPE_COLORS[dt], label=dt.capitalize(),
                marker="o", markersize=3.5)
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Mean congestion index")
    ax.set_xticks(CFG.HOURS)
    ax.set_ylim(0, None)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.13), fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def fig_acf(feat: pd.DataFrame, path) -> None:
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
    s = feat[feat["corridor_id"] == CFG.PRIMARY_CORRIDOR].sort_values("timestamp")["ci"].to_numpy()
    d = s[CFG.STEPS_PER_DAY:] - s[:-CFG.STEPS_PER_DAY]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.8))
    plot_acf(d, lags=42, ax=axes[0], color="#2a78d6", vlines_kwargs={"colors": "#2a78d6"})
    plot_pacf(d, lags=42, ax=axes[1], method="ywm", color="#2a78d6", vlines_kwargs={"colors": "#2a78d6"})
    axes[0].set_title("ACF, seasonally differenced")
    axes[1].set_title("PACF, seasonally differenced")
    for a in axes:
        a.set_xlabel("Lag (hours of operation)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_stl(feat: pd.DataFrame, path) -> None:
    from statsmodels.tsa.seasonal import STL
    s = (feat[feat["corridor_id"] == CFG.PRIMARY_CORRIDOR].sort_values("timestamp")
         .set_index("timestamp")["ci"])
    res = STL(s.to_numpy(), period=CFG.STEPS_PER_DAY * 7, robust=True).fit()
    fig, axes = plt.subplots(4, 1, figsize=(6.5, 5.2), sharex=True)
    for a, (lab, y) in zip(axes, [("Observed", res.observed), ("Trend", res.trend),
                                  ("Seasonal (weekly)", res.seasonal), ("Remainder", res.resid)]):
        a.plot(np.arange(len(y)), y, lw=0.8, color="#2a78d6")
        a.set_ylabel(lab, fontsize=8, color=TEXT2)
    axes[-1].set_xlabel(f"Hourly readings, Borrowdale Road, {pd.Timestamp(CFG.START_DATE):%B %Y} - {pd.Timestamp(CFG.END_DATE):%B %Y}")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_distribution(feat: pd.DataFrame, path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    ax.hist(feat["ci"], bins=50, color="#2a78d6", edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Congestion index")
    ax.set_ylabel("Corridor-hours")
    fig.savefig(path)
    plt.close(fig)


def run(feat: pd.DataFrame) -> Dict:
    from . import config as CFG
    descriptive(feat).to_csv(CFG.TABLE_DIR / "descriptive_statistics.csv", index=False)
    by_corridor(feat).to_csv(CFG.TABLE_DIR / "corridor_summary.csv", index=False)
    tests = hypothesis_tests(feat)
    (CFG.TABLE_DIR / "hypothesis_tests.json").write_text(json.dumps(tests, indent=2, default=float))
    ols = multivariate_ols(feat)
    ols.to_csv(CFG.TABLE_DIR / "ols_ci_drivers.csv", index=False)
    corr = feat[["ci", "rain_mm", "ci_lag1d", "ci_lag7d", "ci_same_hour_mean7",
                 "ci_same_dow_mean4w", "ci_daytype_profile", "ci_mean_lag1d"]].corr(method="spearman")
    corr.round(3).to_csv(CFG.TABLE_DIR / "feature_correlation_spearman.csv")
    fig_profiles(feat, CFG.FIG_DIR / "hourly_profile_by_day_type.png")
    fig_acf(feat, CFG.FIG_DIR / "acf_pacf_borrowdale.png")
    fig_stl(feat, CFG.FIG_DIR / "stl_borrowdale.png")
    fig_distribution(feat, CFG.FIG_DIR / "ci_distribution.png")
    return {"tests": tests, "ols_r2": ols.attrs.get("r2")}
