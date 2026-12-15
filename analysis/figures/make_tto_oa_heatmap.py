"""Update Table 1 from one completed run, using the supplied LaTeX layout."""

import argparse
import hashlib
import json
from pathlib import Path

from matplotlib.colors import to_hex
import numpy as np
import pandas as pd

from .config import PUBLISHED_RUN_DIR
from .make_integral_heatmap import COLORMAP, LABELS, METHODS
from statistical_analysis.workflow.settings import FOLLOWUP_BUDGETS


METRICS = {"time": "TTO", "optima": "OA"}
STEM = "tto_oa_through_320_heatmap"
TEMPLATE = Path(__file__).with_name("templates") / f"{STEM}.tex"


def heatmap_data(run):
    sources = [run / "data/summary.csv", run / "data/coverage.csv"]
    summary, coverage = (pd.read_csv(source) for source in sources)
    grid = pd.MultiIndex.from_product(
        [FOLLOWUP_BUDGETS, METRICS, METHODS], names=["Environment", "Metric", "Method"]
    ).to_frame(index=False)
    data = grid.merge(summary, how="left", validate="one_to_one")
    data = data.merge(coverage, on=["Environment", "Method"], how="left", validate="many_to_one")
    groups = []
    for metric in METRICS:
        source = run / f"results/primary/{metric}_groups.csv"
        if not source.is_file():
            raise ValueError(f"Table 1 requires completed {metric} comparisons; wait for Cox to finish.")
        sources.append(source)
        groups.append(pd.read_csv(source, keep_default_na=False).assign(Metric=metric))
    # Do not publish time letters from a numerically invalid Cox fit.
    diagnostic = run / "results/primary/time_diagnostics.csv"
    diagnostics = pd.read_csv(diagnostic)
    if len(diagnostics) != 1 or not diagnostics.Valid.eq(True).all():
        raise ValueError("Table 1 requires a valid completed Cox fit.")
    sources.append(diagnostic)
    data = data.merge(pd.concat(groups), on=["Environment", "Metric", "Method"],
                      how="left", validate="one_to_one")
    data["Group"] = data.Group.fillna("")
    observed = data.Mean.notna()
    if (not np.isfinite(data.loc[observed, ["Mean", "SD"]]).all().all()
            or data.loc[observed, "Mean"].lt(0).any()
            or data.loc[observed, "SD"].lt(0).any()
            or not data.loc[observed, "Evaluations"].gt(0).all()
            or data.loc[observed, "Group"].eq("").any()):
        raise ValueError("Observed Table 1 cells need valid summaries, counts, and updated grouping letters.")
    if (data.loc[~observed, "Evaluations"].fillna(0).gt(0).any()
            or data.loc[~observed, "Group"].ne("").any()):
        raise ValueError("Missing Table 1 cells cannot have observed coverage or grouping letters.")
    data["Rank"] = np.nan
    data["Color"] = "FFFFFF"
    for (scale, metric), block in data.loc[observed].groupby(["Environment", "Metric"], sort=False):
        maximum = FOLLOWUP_BUDGETS[scale] if metric == "time" else 100
        if block.Mean.gt(maximum + 1e-6).any():
            raise ValueError(f"Invalid {metric} range at {scale}.")
        data.loc[block.index, "Rank"] = block.Mean.rank(method="dense", ascending=metric == "time")
        low, high = block.Mean.min(), block.Mean.max()
        scores = ((block.Mean - low) / (high - low) if metric == "optima"
                  else (high - block.Mean) / (high - low)) if high > low else np.ones(len(block))
        data.loc[block.index, "Color"] = [to_hex(COLORMAP(float(score)))[1:].upper() for score in scores]
    data["MetricLabel"] = data.Metric.map(METRICS)
    data["MethodLabel"] = data.Method.map(LABELS)
    return data, sources


def latex_table(data):
    text = TEMPLATE.read_text(encoding="utf-8")
    labels = [line for line in text.splitlines() if line.startswith(r"\methodcell{")]
    expected = [r"\methodcell{" + label.replace("%", r"\%").replace("\n", r"\\") + "}"
                for label in LABELS.values()]
    if labels != expected:
        raise ValueError("Table 1 template headings do not match the configured methods.")
    cells = data.set_index(["Environment", "Metric", "Method"])
    index = 0
    for method in METHODS:
        for scale in FOLLOWUP_BUDGETS:
            for metric in METRICS:
                token = f"@@CELL_{index}@@"
                if text.count(token) != 1:
                    raise ValueError("Table 1 template does not match the configured method/scale order.")
                row = cells.loc[scale, metric, method]
                result = "--"
                if pd.notna(row.Mean):
                    mean = f"{row.Mean:,.2f}"
                    if row.Rank == 1:
                        mean = r"\textbf{" + mean + "}"
                    elif row.Rank == 2:
                        mean = r"\textit{" + mean + "}"
                    result = rf"\heatcell{{{row.Color}}}{{{mean}}}{{{row.SD:,.2f}}}{{{row.Group}}}"
                text = text.replace(token, result)
                index += 1
    if "@@CELL_" in text:
        raise ValueError("Unfilled Table 1 result cell.")
    return text


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=PUBLISHED_RUN_DIR)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    data, sources = heatmap_data(args.run_dir)
    output = args.output_dir or args.run_dir / "report"
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{STEM}.tex").write_text(latex_table(data), encoding="utf-8")
    data.to_csv(output / f"{STEM}.csv", index=False)
    manifest = dict(
        run=".." if output == args.run_dir / "report" else args.run_dir.name, metrics=METRICS,
        source_sha256={p.relative_to(args.run_dir).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sources},
        template_sha256=hashlib.sha256(TEMPLATE.read_bytes()).hexdigest(),
        frozen_snapshot=json.loads((args.run_dir / "snapshot_manifest.json").read_text(encoding="utf-8-sig")),
        ranking="Unrounded means: lower TTO and higher OA are better; bold best, italic second distinct mean.",
        shading="Existing red-yellow-green heatmap palette, normalized within each metric and scale.",
        inference="Updated primary Cox hazard and regularized Bernoulli/logit Tukey groups; no refitting.",
        summaries="TTO: individual-evaluation mean/sample SD; OA: mean/sample SD of observed per-seed percentages.",
    )
    (output / f"{STEM}.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Updated Table 1: {STEM}.tex ({len(data)} cells).")


if __name__ == "__main__":
    main()
