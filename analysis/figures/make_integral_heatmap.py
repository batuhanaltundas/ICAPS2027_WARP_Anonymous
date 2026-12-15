"""Export an NPI/NPDI heatmap matching the TTO/attainment table through 320 tasks."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_hex
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from .config import PUBLISHED_RUN_DIR
from statistical_analysis.workflow.settings import FOLLOWUP_BUDGETS, METHODS as PRIMARY_METHODS


METRICS = {"primal": "NPI", "pdi_normalized": "NPDI"}
# Display order follows Table 1 and differs from the fitted cell order.
LABELS = {
    "Gurobi Empty w/ Heuristics": "GRB",
    "Gurobi Empty w/o Heuristics": "GRB/H",
    "Improved EDF": "CA-EDF",
    "CP-SAT": "CP-SAT",
    "Neural Diving (33% Greedy)": "Neural Diving\n(Single-Dive), 33%",
    "Neural Diving (67% Greedy)": "Neural Diving\n(Single-Dive), 67%",
    "GNN (Makespan)": "MS",
    "GNN (Primal Integral Accept)": "PI",
    "GNN (Warmstart)": "WARP",
}
if set(LABELS) != set(PRIMARY_METHODS):
    raise ValueError("Heatmap labels must cover exactly the fitted methods.")
METHODS = list(LABELS)
METHOD_LABELS = list(LABELS.values())
COLORS = ["#F4B6B2", "#FFF2CC", "#BFE3CF"]
COLORMAP = LinearSegmentedColormap.from_list("relative_performance", COLORS, N=65536)
STEM = "npi_npdi_through_320_heatmap"


def heatmap_data(run):
    """Join saved descriptive statistics and letters from one published run."""
    sources = [run / "data/summary.csv", run / "data/coverage.csv"]
    summary = pd.read_csv(sources[0])
    summary = summary.loc[summary.Environment.isin(FOLLOWUP_BUDGETS)
                          & summary.Method.isin(METHODS) & summary.Metric.isin(METRICS)]
    grid = pd.MultiIndex.from_product(
        [FOLLOWUP_BUDGETS, METRICS, METHODS], names=["Environment", "Metric", "Method"]
    ).to_frame(index=False)
    data = grid.merge(summary, how="left", validate="one_to_one")
    coverage = pd.read_csv(sources[1])
    data = data.merge(coverage, how="left", on=["Environment", "Method"], validate="many_to_one")
    groups = []
    for metric in METRICS:
        source = run / f"results/primary/{metric}_groups.csv"
        sources.append(source)
        groups.append(pd.read_csv(source, keep_default_na=False).assign(Metric=metric))
    data = data.merge(pd.concat(groups), how="left", on=["Environment", "Method", "Metric"],
                      validate="one_to_one")
    observed = data.Mean.notna()
    if (not np.isfinite(data.loc[observed, "Mean"]).all()
            or data.loc[observed, "Mean"].lt(0).any()
            or not data.loc[observed, "Evaluations"].gt(0).all()):
        raise ValueError("Observed integral cells require finite nonnegative means and positive counts.")
    needs_sd = observed & data.Evaluations.gt(1)
    if (not np.isfinite(data.loc[needs_sd, "SD"]).all()
            or data.loc[needs_sd, "SD"].lt(0).any()):
        raise ValueError("Replicated cells require finite nonnegative sample SDs.")
    if (data.loc[~observed, "Evaluations"].fillna(0).gt(0).any()
            or data.loc[~observed, "Group"].fillna("").ne("").any()):
        raise ValueError("Observed coverage or grouping letters lack descriptive statistics.")
    data["Group"] = data.Group.fillna("")
    data["Rank"] = data.groupby(["Environment", "Metric"]).Mean.rank(method="dense")
    data["Color"] = "FFFFFF"
    for _, block in data.loc[observed].groupby(["Environment", "Metric"], sort=False):
        low, high = block.Mean.min(), block.Mean.max()
        # Both endpoints are losses: lower values receive the best color.
        scores = (high - block.Mean) / (high - low) if high > low else np.ones(len(block))
        data.loc[block.index, "Color"] = [to_hex(COLORMAP(float(score)))[1:].upper() for score in scores]
    data["MetricLabel"] = data.Metric.map(METRICS)
    data["MethodLabel"] = data.Method.map(LABELS)
    return data, sources


def scale_label(scale, tex=False):
    agents, tasks = scale[1:].split("_t")
    if tex:
        return rf"${agents}\mathrm{{A}}\times{tasks}\mathrm{{T}}$"
    return f"{agents}A × {tasks}T"


def formatted_mean(row, tex=False):
    value = f"{row.Mean:.2f}"
    if row.Rank == 1:
        value = (r"\textbf{" if tex else r"\mathbf{") + value + "}"
    elif row.Rank == 2:
        value = (r"\textit{" if tex else r"\mathit{") + value + "}"
    return value


def render(data, output):
    """Keep the reference's paired columns, pastel colors and two-line cells."""
    label_width, cell_width, row_height = 2.35, 1.0, 0.77
    table_top = 3.0
    table_bottom = table_top + len(METHODS) * row_height
    width = label_width + 2 * len(FOLLOWUP_BUDGETS) * cell_width
    fig, ax = plt.subplots(figsize=(21.2, 9.5))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    ax.set(xlim=(0, width), ylim=(11.9, 0))
    ax.axis("off")
    ax.text(0, 0.45, "Normalized primal and primal–dual integrals", fontsize=23, weight="bold")
    ax.text(0, 0.83,
            "Mean (sample SD); bold = best mean, italic = second-best distinct mean; ties share formatting.",
            fontsize=14, color="#444444")
    ax.hlines(1.05, 0, width, color="#333333", linewidth=1)
    ax.text(0.05, 1.45, "Method", fontsize=15, weight="bold", va="center")
    for index, scale in enumerate(FOLLOWUP_BUDGETS):
        x = label_width + 2 * index
        ax.text(x + 1, 1.45, scale_label(scale), fontsize=15, weight="bold", ha="center", va="center")
        ax.hlines(1.9, x + 0.07, x + 1.93, color="#888888", linewidth=0.6)
        for metric_index, label in enumerate(METRICS.values()):
            ax.text(x + metric_index + 0.5, 2.37, f"{label} (%)", fontsize=13.5,
                    ha="center", va="center")
    ax.hlines(table_top - 0.1, 0, width, color="#333333", linewidth=0.9)
    cells = data.set_index(["Environment", "Metric", "Method"])
    for method_index, (method, label) in enumerate(zip(METHODS, METHOD_LABELS)):
        y = table_top + method_index * row_height
        ax.text(0.05, y + row_height * 0.5, label, fontsize=13.5, va="center", linespacing=1.4)
        for scale_index, scale in enumerate(FOLLOWUP_BUDGETS):
            for metric_index, metric in enumerate(METRICS):
                row = cells.loc[scale, metric, method]
                x = label_width + 2 * scale_index + metric_index
                ax.add_patch(Rectangle((x, y), cell_width, row_height,
                                       facecolor="#" + row.Color, edgecolor="none"))
                if pd.isna(row.Mean):
                    ax.text(x + 0.5, y + row_height * 0.5, "—", ha="center", va="center", fontsize=13.5)
                    continue
                group = r"^{\mathrm{" + row.Group + "}}" if row.Group else ""
                ax.text(x + 0.5, y + row_height * 0.29, "$" + formatted_mean(row) + group + "$",
                        fontsize=13.5, ha="center", va="center")
                sd = f"({row.SD:.2f})" if pd.notna(row.SD) else "(—)"
                ax.text(x + 0.5, y + row_height * 0.72, sd, fontsize=12.5,
                        color="#383838", ha="center", va="center")
        ax.hlines(y + row_height, 0, width, color="#888888", linewidth=0.3)
    ax.hlines(table_bottom, 0, width, color="#333333", linewidth=1)
    legend_y = table_bottom + 0.5
    for x, color, label in zip([label_width, label_width + 1.7, label_width + 3.4],
                               COLORS, ["Worst mean", "Midpoint", "Best mean"]):
        ax.add_patch(Rectangle((x, legend_y), 0.29, 0.23, color=color, linewidth=0))
        ax.text(x + 0.38, legend_y + 0.115, label, fontsize=13, va="center")
    ax.text(label_width + 5.3, legend_y + 0.115,
            "Colors normalized within each metric and scale; lower is better.",
            fontsize=12.5, color="#444444", va="center")
    counts = data.Evaluations.dropna().unique()
    count_note = (f"{int(counts[0])} evaluations per method and scale. " if len(counts) == 1
                  else "Observed evaluation counts are recorded in the companion CSV. ")
    notes = [
        count_note + "NPI and NPDI are percentages over the full scale budget, including generation and overhead.",
        "Superscripts retain the existing Tukey-adjusted comparison groups; shading reflects observed means.",
        "Disjoint letters indicate p < 0.05 within a metric and scale; comparisons use Gaussian mixed models of log1p integrals.",
    ]
    for index, note in enumerate(notes):
        ax.text(0.05, legend_y + 0.64 + 0.29 * index, note, fontsize=12, color="#444444")
    fig.savefig(output / f"{STEM}.png", dpi=200, facecolor="white")
    fig.savefig(output / f"{STEM}.svg", facecolor="white", metadata={"Date": None})
    plt.close(fig)


def latex_table(data):
    lines = [
        r"% Requires \usepackage{booktabs,graphicx,xcolor,colortbl}",
        r"\begin{table*}[t]", r"\centering\small", r"\begingroup",
        r"\setlength{\tabcolsep}{3pt}", r"\renewcommand{\arraystretch}{1.15}",
        r"\newcommand{\methodcell}[1]{\begin{tabular}[t]{@{}l@{}}#1\end{tabular}}",
        r"\newcommand{\resultcell}[3]{\begin{tabular}[t]{@{}r@{}}#1\textsuperscript{#3}\\(#2)\end{tabular}}",
        r"\newcommand{\heatcell}[4]{\resultcell{#2}{#3}{#4}\cellcolor[HTML]{#1}}",
        r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{@{}l*{6}{rr}@{}}", r"\toprule",
        "Method & " + " & ".join(r"\multicolumn{2}{c}{" + scale_label(scale, tex=True) + "}"
                                    for scale in FOLLOWUP_BUDGETS) + r"\\",
        "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(FOLLOWUP_BUDGETS))),
        " & " + " & ".join([r"NPI (\%)", r"NPDI (\%)"] * len(FOLLOWUP_BUDGETS)) + r"\\",
        r"\midrule",
    ]
    cells = data.set_index(["Environment", "Metric", "Method"])
    for index, (method, label) in enumerate(zip(METHODS, METHOD_LABELS)):
        if index:
            lines.append(r"\midrule[0.25pt]")
        lines.append(r"\methodcell{" + label.replace("%", r"\%").replace("\n", r"\\") + "}")
        for scale in FOLLOWUP_BUDGETS:
            row_cells = []
            for metric in METRICS:
                row = cells.loc[scale, metric, method]
                sd = f"{row.SD:.2f}" if pd.notna(row.SD) else "--"
                cell = (rf"\heatcell{{{row.Color}}}{{{formatted_mean(row, tex=True)}}}{{{sd}}}{{{row.Group}}}"
                        if pd.notna(row.Mean) else "--")
                row_cells.append(cell)
            lines.append("& " + " & ".join(row_cells))
        lines[-1] += r"\\"
    lines += [r"\bottomrule", r"\end{tabular}%", "}", r"\par\smallskip",
              r"{\scriptsize Color within each metric and scale: ",
              r"\colorbox[HTML]{F4B6B2}{worst mean}\quad",
              r"\colorbox[HTML]{FFF2CC}{midpoint}\quad",
              r"\colorbox[HTML]{BFE3CF}{best mean}}", r"\endgroup"]
    counts = data.Evaluations.dropna().unique()
    count_note = (f"Each method/scale cell summarizes {int(counts[0])} individual evaluations. "
                  if len(counts) == 1 else "Observed denominators are recorded in the companion CSV. ")
    caption = (
        "Heat-map version of the normalized primal integral (NPI) and normalized primal--dual integral (NPDI) "
        "at all scales through 320 tasks; A denotes agents and T denotes tasks. "
        "Entries are percentage means with sample SDs in parentheses. " + count_note +
        "Both integrals include schedule generation and measured overhead and are normalized by the full scale budget: "
        "30~s for 20--80 tasks, 600~s for 160 tasks, and 3,600~s for 320 tasks. "
        "NPI averages the relative incumbent--optimum gap with the current incumbent as denominator. "
        "Runs without a feasible incumbent receive 100\\% NPI. NPDI divides the integrated primal--dual gap by the budget and initial upper reference. "
        "Lower values are better for both metrics. Background color is linearly normalized separately "
        "within each metric and scale, from red for the worst observed mean through pale yellow to green "
        "for the best. Colors indicate relative observed performance within a column, not statistical significance. "
        "Ranks use unrounded observed means: the best is bold and the second-best distinct mean is italic; ties share formatting. "
        "Within each metric and scale, disjoint superscripts denote a significant Tukey-adjusted contrast "
        r"($p<0.05$) from the existing Gaussian mixed model of log1p normalized integrals. "
        "Shared letters indicate no detected difference. GRB and GRB/H denote Gurobi with and without heuristics, respectively."
    )
    lines += [r"\caption{" + caption + "}", r"\label{tab:npi-npdi-all-scales-heatmap}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=PUBLISHED_RUN_DIR,
                        help="Published analysis containing summaries and primary comparison groups.")
    parser.add_argument("--output-dir", type=Path, help="Defaults to the selected run's report directory.")
    args = parser.parse_args(argv)
    output = args.output_dir or args.run_dir / "report"
    data, sources = heatmap_data(args.run_dir)
    output.mkdir(parents=True, exist_ok=True)
    render(data, output)
    (output / f"{STEM}.tex").write_text(latex_table(data), encoding="utf-8")
    data.to_csv(output / f"{STEM}.csv", index=False)
    manifest = dict(
        run=".." if output == args.run_dir / "report" else args.run_dir.name, metrics=METRICS,
        source_sha256={path.relative_to(args.run_dir).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in sources},
        frozen_snapshot=json.loads((args.run_dir / "snapshot_manifest.json").read_text(encoding="utf-8")),
        ranking="Ascending unrounded observed mean; best in bold, second distinct mean in italic.",
        shading="Linear within metric and scale; green is lower (better), red is higher (worse).",
        inference="Saved primary log1p Gaussian mixed-model Tukey comparisons; no model refitting.",
    )
    (output / f"{STEM}.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(data)} cells to {STEM} (.png, .svg, .tex, .csv, .json).")


if __name__ == "__main__":
    main()
