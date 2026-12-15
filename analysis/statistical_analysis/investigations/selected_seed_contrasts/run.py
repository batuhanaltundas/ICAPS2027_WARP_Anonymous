"""Compare 320-selected seeds at 640 tasks using existing primary fitted models."""

import argparse
import hashlib
from html import escape
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from figures.data import prepare_data
from figures.make_hourly_640_table import METHODS, rank_seeds_by_tto
from statistical_analysis.workflow.group_letters import letters_for

METRICS = {"time": "time", "primal": "npi", "pdi_normalized": "ndpi", "optima": "optima"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "output/analysis/latest")
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--allow-pending-cox", action="store_true",
                        help="Export completed endpoints while the Cox fit is still pending.")
    parser.add_argument("--model-seed-only", action="store_true",
                        help="Compare method and seed effects with problem effects held at zero.")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    pending_cox = args.allow_pending_cox and not (run / "results/primary/models/time.rds").exists()
    metrics = {key: value for key, value in METRICS.items() if not (pending_cox and key == "time")}
    suffix = "_available" if pending_cox else ""
    if args.model_seed_only:
        suffix = "_model_seed_pairs" + suffix
    methods = dict(METHODS)
    output = run / f"results/selected_seeds_from_320{suffix}"
    output.mkdir(exist_ok=True)
    rscript = shutil.which(args.rscript)
    if rscript is None:
        parser.error("Rscript must be on PATH or supplied with --rscript.")
    prepared = prepare_data(run / "inputs")
    model_data = pd.read_csv(run / "data/analysis.csv")
    snapshots = {m: hashlib.sha256((run / f"results/primary/models/{m}.rds").read_bytes()).hexdigest()
                 for m in metrics}
    selected = []
    cells = []
    selection_audit = []
    for i, (label, method) in enumerate(methods.items(), 1):
        source = prepared.runs.loc[prepared.runs.Environment.eq("r48_t320")
                                   & prepared.runs.Method.eq(method)]
        ranking = rank_seeds_by_tto(source)
        seed = int(ranking.iloc[0].Seed)
        selection_audit.extend(ranking.assign(Method=method).to_dict("records"))
        indices = model_data.index[model_data.Environment.eq("r96_t640")
                                   & model_data.Method.eq(method) & model_data.Seed.eq(seed)]
        assert len(indices) > 0, f"No observed 640-task evaluations for {label} seed {seed}."
        for index in indices:
            selected.append(dict(CellIndex=i, RowIndex=int(index) + 1, Weight=1 / len(indices)))
        rows = model_data.loc[indices]
        cells.append(dict(Label=label, Method=method, Seed=seed, Evaluations=len(rows),
                          Problems=rows.Problem.nunique(), Found=int(rows.OptimalReached.sum()),
                          FoundPercent=100 * rows.OptimalReached.mean(),
                          MeanCappedTTOHours=rows.TotalTime.mean() / 3600,
                          SDCappedTTOHours=rows.TotalTime.std(ddof=1) / 3600,
                          MeanNPI=rows.NormalizedPrimalIntegral.mean(),
                          SDNPI=rows.NormalizedPrimalIntegral.std(ddof=1),
                          MeanNDPI=rows.NormalizedPDI.mean(),
                          SDNDPI=rows.NormalizedPDI.std(ddof=1)))
    pd.DataFrame(selected).to_csv(output / "selected_rows.csv", index=False)
    cells = pd.DataFrame(cells)
    cells.to_csv(output / "cells.csv", index=False)
    environment = os.environ.copy()
    environment["R_LIBS"] = str(ROOT / "statistical_analysis/.r-library") + (
        os.pathsep + environment["R_LIBS"] if environment.get("R_LIBS") else "")
    with (output / "contrasts.log").open("w", encoding="utf-8") as log:
        subprocess.run([rscript, "--vanilla", str(Path(__file__).with_name("contrasts.R")),
                        str(run), str(output), "skip-cox" if pending_cox else "all",
                        "model-seed" if args.model_seed_only else "observed-problems"], cwd=ROOT, env=environment,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    export_comparisons(run, output, prepared.sources, cells, metrics, selection_audit, snapshots,
                       pending_cox, args.model_seed_only, suffix)


def export_comparisons(run, output, sources, cells, metrics, selection_audit, snapshots=None,
                       pending_cox=False, model_seed_only=False, suffix=""):
    """Build groups, numerical manifest and HTML from the fitted contrast CSVs."""
    groups = cells[["Label", "Seed", "Evaluations", "Problems", "Found", "FoundPercent", "MeanCappedTTOHours", "SDCappedTTOHours",
                    "MeanNPI", "SDNPI", "MeanNDPI", "SDNDPI"]].copy()
    comparisons = {}
    for metric, label in metrics.items():
        estimates = pd.read_csv(output / f"{metric}_estimates.csv")
        contrasts = pd.read_csv(output / f"{metric}_comparisons.csv")
        lower_is_better = metric in ("primal", "pdi_normalized")
        ranked = estimates.sort_values("Estimate", ascending=lower_is_better, kind="stable").Label.tolist()
        significant = contrasts.loc[contrasts.AdjustedP.lt(.05), ["First", "Second"]]
        letters = letters_for(ranked, significant.itertuples(index=False, name=None))
        for pair in contrasts.itertuples():
            assert bool(set(letters[pair.First]) & set(letters[pair.Second])) == (pair.AdjustedP >= .05)
        groups[label + "_group"] = groups.Label.map(letters)
        comparisons[metric] = contrasts.to_dict("records")
        if snapshots:
            assert hashlib.sha256((run / f"results/primary/models/{metric}.rds").read_bytes()).hexdigest() == snapshots[metric]
    groups.to_csv(output / "groups.csv", index=False)
    details = dict(pending_endpoints=["time"] if pending_cox else [],
        selection="Lowest mean capped generation-plus-overhead-plus-solver proof time at 320 tasks (overhead when supplied), then lowest seed label",
        selection_audit=selection_audit,
        timing="Measured overhead consumes the unchanged budget between generation and solver execution. A feasible initial schedule is available at generation end, including initially optimal attainment; partial schedules retain the upper fallback. The primary fits and hourly report use this same timeline.",
        fitted_models_sha256=snapshots, sources=sources,
        estimand=("Conditional method-plus-seed log hazard (TTO), log odds (attainment), or fitted log1p normalized integral, with Problem and Problem-by-solver-seed effects held at zero"
                  if model_seed_only else "Average conditional log hazard (TTO), log odds (attainment), or fitted log1p normalized integral over the actual observed problem blocks at each selected method/seed"),
        uncertainty=("Full joint fitted covariance projected onto method and seed effects, with problem effects held at zero; no refitting; variance-component and seed-selection uncertainty not additionally propagated"
                     if model_seed_only else "Full joint fitted covariance, including seed and problem-block effects; no refitting; variance-component and seed-selection uncertainty not additionally propagated"),
        adjustment=f"Asymptotic Tukey within {len(cells)} selected method-seed combinations ({len(cells) * (len(cells) - 1) // 2} pairs), separately for each endpoint",
        limitation="GNN seed effects are shared across MS, PI and WARP; the model has no method-by-training-seed interaction. These are fitted conditional comparisons with unbalanced problem coverage. Additional evaluations prioritized CP-SAT, GRB, and WARP as the best-performing models for comparison.",
        groups=groups.to_dict("records"), comparisons=comparisons)
    (output / "manifest.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    html = ["<!doctype html><html lang='en'><meta charset='utf-8'><title>Selected-seed conditional comparisons</title>",
            "<style>body{font:15px/1.5 system-ui;max-width:1100px;margin:32px auto;padding:0 16px;color:#182534}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:9px;border-bottom:1px solid #d9e1eb;text-align:right}th:first-child,td:first-child{text-align:left}thead{background:#e7edf5}</style>",
            "<h1>640-task conditional comparisons for seeds selected at 320 tasks</h1>",
            "<p>Seeds minimize mean capped generation-plus-overhead-plus-solver time at 320 tasks, including solver proof time and measured overhead when supplied.</p>",
            f"<p>Full 12-hour results from the primary fits for {', '.join(label.replace('ndpi', 'npdi') for label in metrics.values())}. "
            + ("Cox comparisons are pending. " if pending_cox else "")
            + "Each selected model–seed pair uses its actual observed evaluations, with counts shown below. Shared letters indicate no difference detected at α = 0.05. NPI assigns 100% to runs with no feasible incumbent; NPDI retains dual progress; unsuccessful OA outcomes remain zero.</p>",
            "<p><a href='index.html'>Analysis index</a> | <a href='hourly_640_comparison_best_seed_from_320.html'>Hourly selected-seed report</a></p>",
            groups.rename(columns=lambda c: c.replace("NDPI", "NPDI").replace("ndpi", "npdi")).to_html(index=False, float_format=lambda x: f"{x:.4f}")]
    for key in ["timing", "estimand", "uncertainty", "adjustment", "limitation"]:
        html.append(f"<p><strong>{key.title()}:</strong> {escape(details[key])}</p>")
    for metric in comparisons:
        html += [f"<h2>{metric.title()} pairwise comparisons</h2>",
                 pd.DataFrame(comparisons[metric]).to_html(index=False, float_format=lambda x: f"{x:.6g}")]
    html.append("</html>")
    (run / f"report/selected_seeds_from_320_groups{suffix}.html").write_text("\n".join(html), encoding="utf-8")
    print(groups.to_string(index=False))
    for metric in comparisons:
        print(metric)
        print(pd.DataFrame(comparisons[metric])[["First", "Second", "AdjustedP"]].to_string(index=False))


if __name__ == "__main__":
    main()
