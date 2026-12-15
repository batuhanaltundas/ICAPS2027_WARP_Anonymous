"""Render the paper supplement's tables from one completed benchmark run."""

import argparse
import json
import math
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.stats import studentized_range

from .config import PUBLISHED_RUN_DIR
from .make_hourly_640_table import rank_seeds_by_tto
from .make_integral_heatmap import LABELS
from statistical_analysis.workflow.primary_data import load_runs, method_name
from statistical_analysis.workflow.settings import BUDGETS, INITIAL_METRICS, METRICS

TEMPLATE = Path(__file__).with_name("templates") / "supplement_tables.tex"
METHOD = {label.replace("\n(Single-Dive),", "").replace("%", r"\%"): method
          for method, label in LABELS.items()}
TRANSFER = ("WARP", "MS", "PI", "CP-SAT", "GRB", "GRB/H", "CA-EDF")
ENDPOINTS = ("time", "optima", "primal", "pdi_normalized")
LARGE = "r96_t640"


def number(value):
    return f"{value:.2f}"


def effect_size(value):
    return f"{value:.3f}" if not value or abs(value) >= .01 else f"{value:.3g}"


def probability(value):
    if value == 0:
        return "<10^{-12}"
    if value < .0001:
        mantissa, exponent = f"{value:.3e}".split("e")
        return mantissa + r"\times10^{" + str(int(exponent)) + "}"
    return f"{value:.4g}"


def contrast(title, scale, primary, conditional):
    effect, other = title.split(" & WARP vs. ")
    metric = ("time" if effect == "Hazard ratio" else "optima" if effect == "Odds ratio"
              else "pdi_normalized" if "NPDI" in effect else "primal")
    if scale == LARGE:
        row = conditional[metric].loc["WARP", other]
        estimate = row.Estimate
        low, high = math.log(row.Lower95Ratio), math.log(row.Upper95Ratio)
    else:
        pairs = primary[metric]
        a, b = METHOD["WARP"], METHOD[other]
        if (scale, a, b) in pairs.index:
            row = pairs.loc[scale, a, b]
            estimate = row.Estimate
        else:
            row = pairs.loc[scale, b, a]
            estimate = -row.Estimate
        # Simultaneous Tukey intervals for all nine methods through 320 tasks.
        delta = studentized_range.ppf(.95, len(METHOD), np.inf) * row.SE / math.sqrt(2)
        low, high = estimate - delta, estimate + delta
    if metric in ("time", "optima"):
        estimate, low, high = map(math.exp, (estimate, low, high))
    return [title, f"${effect_size(estimate)}$",
            rf"$[{effect_size(low)},\, {effect_size(high)}]$", f"${probability(row.AdjustedP)}$"]


def seed_scores(run, analysis):
    raw = load_runs(run / "inputs")
    raw = raw.loc[raw.Environment.eq("r48_t320")].copy()
    raw["Method"] = raw.apply(method_name, axis=1)
    raw["Budget"] = BUDGETS["r48_t320"]
    keys = ["Environment", "Method", "Seed", "Problem"]
    raw["Problem"] = raw.Environment + "::" + raw["Problem Index"].astype(str)
    raw = raw.merge(analysis[keys + ["TotalTime"]], on=keys, validate="many_to_one")
    raw["CappedTime"] = raw.TotalTime
    scores, best = {}, {}
    for label in TRANSFER:
        ranking = rank_seeds_by_tto(raw.loc[raw.Method.eq(METHOD[label])])
        best[label] = int(ranking.iloc[0].Seed)
        scores[label] = ranking.set_index("Seed").MeanCappedTTOSeconds
    return scores, best


def render(run):
    data = run / "data"
    results = run / "results/primary"
    saved = run / "results/selected_seeds_from_320"
    analysis = pd.read_csv(data / "analysis.csv")
    hourly = json.loads((run / "report/hourly_640_comparison_best_seed_from_320.json").read_text(
        encoding="utf-8"))
    hours = {(row["method"], row["hour"]): row for row in hourly["results"]}
    scores, best = seed_scores(run, analysis)
    # The supplement captions identify this specific experiment and selected cohort.
    if (len(analysis) != 13672 or list(best.values()) != [11, 11, 14, 13, 12, 10, 11]
            or hourly["best_seeds"] != {k: best[k] for k in TRANSFER[:5]}):
        raise ValueError("The supplement captions require the paper's snapshot and seed selection.")
    large = analysis.loc[analysis.Environment.eq(LARGE)]
    blocks = {(name, seed): block for (name, seed), block in large.groupby(["Method", "Seed"])}
    chosen = {label: blocks[METHOD[label], best[label]] for label in TRANSFER}
    if [len(block) for block in chosen.values()] != [15, 4, 5, 15, 12, 4, 4]:
        raise ValueError("Selected problem coverage differs from the paper.")
    summary = pd.concat([pd.read_csv(data / path / "summary.csv")
                         for path in ("", "initial_feasibility", "initial_makespan")])
    summary = summary.set_index(["Environment", "Method", "Metric"], verify_integrity=True)
    groups = {}
    for metric in (*METRICS, *INITIAL_METRICS):
        frame = pd.read_csv(results / f"{metric}_groups.csv", keep_default_na=False)
        groups[metric] = frame.set_index(["Environment", "Method"]).Group.to_dict()
    primary = {m: pd.read_csv(results / f"{m}_comparisons.csv").set_index(
        ["Environment", "First", "Second"], verify_integrity=True) for m in METRICS}
    conditional = {m: pd.read_csv(saved / f"{m}_comparisons.csv").set_index(
        ["First", "Second"], verify_integrity=True) for m in METRICS}

    def cell(scale, label, metric):
        key = scale, METHOD[label], metric
        if key not in summary.index:
            if metric == "initial_makespan":
                return "---"
            raise ValueError(f"Missing benchmark cell {key}")
        row = summary.loc[key]
        group = groups[metric].get(key[:2], "")
        sup = r"\textsuperscript{" + group + "}" if group else ""
        sd = number(row.SD) if np.isfinite(row.SD) else "--"
        return f"{number(row.Mean)}{sup} ({sd})"

    def row_values(table, token, scale, second):
        if table == "scales":
            agents, tasks = token[1:].split("_t")
            block = analysis.loc[analysis.Environment.eq(token)]
            if token == LARGE:
                counts = [len(d) for d in chosen.values()]
                return [agents, tasks, f"{min(counts)}--{max(counts)}", "1", f"{BUDGETS[token] // 3600} h"]
            return [agents, tasks, str(block.Problem.nunique()), str(block.Seed.nunique()),
                    f"{BUDGETS[token]:,} s"]
        if table in ("conditional", "contrasts"):
            return contrast(token, scale, primary, conditional)
        if table == "seedcheck":
            seed = int(token)
            values = [token]
            for name in TRANSFER[:4]:
                d = blocks[METHOD[name], seed]
                value = (f"{d.OptimalReached.sum()}/{len(d)}" if second
                         else f"{scores[name][seed]:,.0f}")
                values.append(r"\textbf{" + value + "}" if best[name] == seed else value)
            return values
        if table == "pairs":
            values = [token]
            for name in TRANSFER[:4]:
                d = chosen[name]
                hit = d.loc[d.Problem.eq(f"{LARGE}::{token}")]
                values.append("n/a" if hit.empty else number(hit.TotalTime.item() / 3600)
                              if hit.OptimalReached.item() else "---")
            return values
        if table == "hourly":
            values = [token]
            for name in (TRANSFER[2:4] if second else TRANSFER[:2]):
                row = hours[name, int(token)]
                for field in ("tto_hours", "npi_percent", "ndpi_percent"):
                    sd = field.replace("_", "_sd_")
                    values.append(f"{number(row[field])} ({number(row[sd])})")
                values.append(str(row["optima_found"]))
            return values
        if table == "transfer":
            if second:
                d = chosen[token]
                def describe(v):
                    return f"{number(v.mean())} ({number(v.std())})"
                return [token, str(best[token]), f"{scores[token][best[token]]:,.2f}",
                        describe(d.TotalTime / 3600), f"{d.OptimalReached.sum()}/{len(d)}",
                        describe(d.NormalizedPrimalIntegral), describe(d.NormalizedPDI)]
            count = large.Method.eq(METHOD[token]).sum()
            return [f"{token} ($n={count}$)", *[cell(LARGE, token, m) for m in ENDPOINTS]]
        if table == "cover640":
            return [token, *[cell(LARGE, token, m) for m in INITIAL_METRICS[:2]]]
        if second:
            key = scale, METHOD[token], "initial_makespan"
            n = int(summary.loc[key].Starts) if key in summary.index else 0
            return [token, *[cell(scale, token, m) for m in INITIAL_METRICS], str(n)]
        return [token, *[cell(scale, token, m) for m in ENDPOINTS]]

    tables = {}
    for template in TEMPLATE.read_text(encoding="utf-8").strip().split("\n\n"):
        table = re.search(r"\\label\{tab:([^}]+)", template)[1]
        scale, second = LARGE, False
        lines = []
        for line in template.splitlines():
            match = re.search(r"\$(\d+)\\times(\d+)\$", line)
            if match:
                scale, second = f"r{match[1]}_t{match[2]}", False
            if any(marker in line for marker in ("Before search &", "Targets attained /",
                    "Seeds selected at 320 tasks", r"\textbf{PI (14)}")):
                second = True
            if line.startswith("@@"):
                line = " & ".join(row_values(table, line[2:-2], scale, second)) + r"\\"
            lines.append(line)
        tables[table] = "\n".join(lines)
    if len(tables) != 15 or any("@@" in text for text in tables.values()):
        raise ValueError("Incomplete supplement template.")
    report = run / "report"
    parts = report / "supplement"
    parts.mkdir(exist_ok=True)
    for name, text in tables.items():
        (parts / f"{name}.tex").write_text(text + "\n", encoding="utf-8")
    (report / "supplement_tables.tex").write_text("\n\n".join(tables.values()) + "\n", encoding="utf-8")
    print(f"Exported {len(tables)} supplement tables.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=PUBLISHED_RUN_DIR)
    render(parser.parse_args().run_dir)
