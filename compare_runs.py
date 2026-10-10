"""Compare two full pipeline runs (for example a laptop run and a Google Colab run).

    python compare_runs.py <run_A_folder> <run_B_folder> [--names Laptop Colab]

Each folder is a project folder that has completed `python run_pipeline.py`
(it must contain outputs/ and data/). The script checks:
  1. that both runs used the same data (SHA-256 hashes from run_manifest.json)
  2. the software versions on each machine
  3. the selected hyperparameters
  4. MAE, RMSE and MASE of every model, the difference, and the model ranking
  5. the rain-unknown experiment and the sensitivity rankings
and writes outputs/run_comparison/*.csv plus a short text report.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


def load(folder: Path) -> dict:
    t = folder / "outputs" / "tables"
    need = ["model_comparison.csv"]
    for n in need:
        if not (t / n).exists():
            sys.exit(f"{folder}: {n} not found - has the full pipeline finished there?")
    man_p = folder / "outputs" / "run_manifest.json"
    out = {
        "comparison": pd.read_csv(t / "model_comparison.csv"),
        "manifest": json.loads(man_p.read_text()) if man_p.exists() else {},
        "params": json.loads((t / "selected_params.json").read_text())
        if (t / "selected_params.json").exists() else {},
    }
    for name in ["rain_unknown_comparison", "sensitivity_ranks", "oracle_gap"]:
        p = t / f"{name}.csv"
        out[name] = pd.read_csv(p) if p.exists() else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_a", type=Path)
    ap.add_argument("run_b", type=Path)
    ap.add_argument("--names", nargs=2, default=["Run A", "Run B"])
    args = ap.parse_args()
    na, nb = args.names
    A, B = load(args.run_a), load(args.run_b)
    out_dir = args.run_a / "outputs" / "run_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [f"Comparison of {na} ({args.run_a}) and {nb} ({args.run_b})", ""]

    # 1. data
    fa, fb = A["manifest"].get("files", {}), B["manifest"].get("files", {})
    rows = []
    for f in sorted(set(fa) | set(fb)):
        ha, hb = fa.get(f, {}).get("sha256"), fb.get(f, {}).get("sha256")
        rows.append({"file": f, f"{na}_sha256": (ha or "-")[:16], f"{nb}_sha256": (hb or "-")[:16],
                     "identical": ha == hb and ha is not None})
    data = pd.DataFrame(rows)
    data.to_csv(out_dir / "data_hashes.csv", index=False)
    data_files = data[data["file"].str.startswith("data/")]
    lines.append("1. Data")
    lines.append(f"   Rainfall source: {na} = {A['manifest'].get('config', {}).get('rain_source', '?')}, "
                 f"{nb} = {B['manifest'].get('config', {}).get('rain_source', '?')}")
    lines.append(f"   Data files identical: {int(data_files['identical'].sum())} of {len(data_files)}")
    for _, r in data_files[~data_files["identical"]].iterrows():
        lines.append(f"   DIFFERENT: {r['file']}")
    lines.append("")

    # 2. software
    pa, pb = A["manifest"].get("packages", {}), B["manifest"].get("packages", {})
    sw = pd.DataFrame([{"package": "python", na: A["manifest"].get("python"), nb: B["manifest"].get("python")}] +
                      [{"package": k, na: pa.get(k), nb: pb.get(k)} for k in sorted(set(pa) | set(pb))])
    sw.to_csv(out_dir / "software_versions.csv", index=False)
    lines.append("2. Software versions that differ")
    diff = sw[sw[na] != sw[nb]]
    lines += [f"   {r['package']}: {r[na]} vs {r[nb]}" for _, r in diff.iterrows()] or ["   none"]
    lines.append("")

    # 3. hyperparameters
    lines.append("3. Selected hyperparameters")
    for m in sorted(set(A["params"]) | set(B["params"])):
        same = A["params"].get(m) == B["params"].get(m)
        lines.append(f"   {m}: {'same' if same else 'DIFFERENT'}")
    lines.append("")

    # 4. accuracy
    ca, cb = A["comparison"], B["comparison"]
    m = ca[["task", "model", "MAE", "RMSE", "MASE"]].merge(
        cb[["task", "model", "MAE", "RMSE", "MASE"]], on=["task", "model"], suffixes=(f"_{na}", f"_{nb}"))
    for k in ["MAE", "RMSE", "MASE"]:
        m[f"{k}_difference"] = m[f"{k}_{nb}"] - m[f"{k}_{na}"]
    m["MAE_difference_pct"] = 100 * m["MAE_difference"] / m[f"MAE_{na}"]
    for run in (na, nb):
        m[f"rank_{run}"] = (m[m["model"] != "oracle"].groupby("task")[f"MASE_{run}"].rank())
    m = m.round(4)
    m.to_csv(out_dir / "accuracy_comparison.csv", index=False)
    lines.append("4. Accuracy (MAE) and ranking")
    for task in ["day_ahead", "intraday"]:
        d = m[m["task"] == task].sort_values(f"MAE_{na}")
        lines.append(f"   {task}:")
        for _, r in d.iterrows():
            rk = "" if r["model"] == "oracle" else \
                f"  rank {int(r[f'rank_{na}'])} vs {int(r[f'rank_{nb}'])}"
            lines.append(f"     {r['model']:<15} {r[f'MAE_{na}']:.3f} vs {r[f'MAE_{nb}']:.3f}"
                         f"  ({r['MAE_difference_pct']:+.2f} %){rk}")
        dd = d[d["model"] != "oracle"]
        same_rank = (dd[f"rank_{na}"] == dd[f"rank_{nb}"]).all()
        best_a = dd.sort_values(f"MASE_{na}")["model"].iloc[0]
        best_b = dd.sort_values(f"MASE_{nb}")["model"].iloc[0]
        lines.append(f"     Same ranking: {'yes' if same_rank else 'no'}; best model {best_a} vs {best_b}")
    lines.append(f"   Largest absolute MAE difference: {m['MAE_difference'].abs().max():.4f} index points")
    lines.append("")

    # 5. experiments
    if A["rain_unknown_comparison"] is not None and B["rain_unknown_comparison"] is not None:
        r = A["rain_unknown_comparison"][["model", "MAE_increase_pct"]].merge(
            B["rain_unknown_comparison"][["model", "MAE_increase_pct"]], on="model", suffixes=(f"_{na}", f"_{nb}"))
        r.round(2).to_csv(out_dir / "rain_unknown_comparison.csv", index=False)
        lines.append("5. Rain-unknown experiment (MAE increase %)")
        lines += [f"   {x['model']:<10} {x[f'MAE_increase_pct_{na}']:.1f} vs {x[f'MAE_increase_pct_{nb}']:.1f}"
                  for _, x in r.iterrows()]
        lines.append("")
    if A["sensitivity_ranks"] is not None and B["sensitivity_ranks"] is not None:
        sa = A["sensitivity_ranks"].set_index(A["sensitivity_ranks"].columns[0])
        sb = B["sensitivity_ranks"].set_index(B["sensitivity_ranks"].columns[0])
        common = [c for c in sa.columns if c in sb.columns]
        agree = {c: bool((sa[c].sort_index() == sb[c].sort_index()).all()) for c in common}
        pd.DataFrame({"scenario": list(agree), "same_ranking": list(agree.values())}).to_csv(
            out_dir / "sensitivity_comparison.csv", index=False)
        lines.append("6. Sensitivity scenarios with the same model ranking on both machines: "
                     f"{sum(agree.values())} of {len(agree)}")

    report = "\n".join(lines)
    (out_dir / "comparison_report.txt").write_text(report, encoding="utf-8")
    print(report)
    print(f"\nTables written to {out_dir}")


if __name__ == "__main__":
    main()
