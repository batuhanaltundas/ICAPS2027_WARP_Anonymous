"""Render the original per-scale layout with methods as columns."""
from html import escape
import math

import pandas as pd

from .settings import (BUDGETS, FOLLOWUP_BUDGETS, HEADINGS, INITIAL_METHODS, INITIAL_METRICS, MAX_640_PROBLEM, METHODS,
                       METRICS, TITLES, method_label)

NOTES = ("Counts report evaluations (n), distinct problems (P), and observed seed labels (S). "
         "Optimum-attainment summaries use observed per-seed percentages with actual evaluated denominators; "
         "Initial schedule percentages summarize observed seed means. A start is fully feasible only when all tasks are feasible. "
         "CA-EDF, GNN Makespan, GNN Primal Integral and GNN Warmstart enter the initial schedule models. "
         "Task coverage uses a beta-binomial logit mixed model of feasible and infeasible task counts, "
         "including zero and full coverage without a continuity correction. "
         "Cell logits use Normal(0, 3 squared) regularization; within-scale Tukey comparisons use fitted log odds "
         "averaged over the observed problem and seed blocks with joint model uncertainty. "
         "The displayed task coverage uses observed percentages. "
         "The model retains the same problem and seed roles; the all-zero diving term is omitted. "
         "Repeated deterministic EDF outcomes across seed labels do not represent distinct generated schedules. "
         "Initial makespan uses fully feasible schedules through 320 tasks, with one CA-EDF start per problem. "
         "Its summaries show the number of feasible starts used. Lower makespan is better. "
         "Its Gaussian mixed model uses scale-specific residual variances, shared problem effects and learned-policy "
         "seed, problem-by-seed and training-run effects. "
         "Other summaries use individual evaluations. Missing methods are unavailable, not failures. "
         "A dash in parentheses means sample SD is unavailable for one observation. "
         "Q1 and Q3 use linear interpolation. Time includes generation and caps unsolved runs at the budget. "
         "Time grouping letters compare regularized conditional optimum-attainment hazards from the Cox mixed model, "
         "using attainment times and right-censoring at the budget. The Cox equation assumes proportional hazards. "
         "The paper reports normalized integrals only (NPI and NPDI); raw PI and PDI endpoints are disabled. "
         "A run with no recorded feasible incumbent within budget receives NPI = 100%, "
         "OA = 0, and a censored TTO at the budget. The NPDI equation is unchanged and retains dual progress. "
         "An unknown certified optimum is allowed only when no feasible incumbent was recorded; "
         "the unknown optimum is never replaced by a dual bound or artificial optimum. "
         "When supplied, Overhead Time occurs after generation and before solver execution and consumes "
         "the existing end-to-end budget. The rounded, reference-floored objective of a fully feasible "
         "initial schedule is available at generation end and holds through overhead; an initially optimal "
         "schedule attains optimum at generation end. Partial schedules retain the initial upper fallback. "
         "Solver primal and dual events shift by generation plus overhead; dual progress starts with the solver. "
         "The solver-only paired-search follow-ups retain their existing definition and exclude overhead.")
def preliminary_note(coverage):
    part = coverage[coverage["Environment"] == "r96_t640"]
    problems = int(part["Problems"].max())
    text = f"Preliminary 640 results: {problems} problems. "
    for row in part[(part.Evaluations > 0) & (part.Evaluations < part.Evaluations.max())].itertuples():
        word = "problem" if row.Problems == 1 else "problems"
        text += f"{method_label(row.Method)} has {row.Evaluations} evaluations on {row.Problems} {word}. "
    return text + (f"The 640-task cohort is restricted to problem IDs 1 through {MAX_640_PROBLEM}. "
                   "Additional evaluations prioritized CP-SAT, GRB, and WARP as the best-performing models "
                   "for comparison. All other observed methods remain in the fitted comparisons. "
                   "Coverage is unbalanced and concentrated in selected seed labels; results are preliminary "
                   "and conditional on the observed evaluations. OA percentages retain unsuccessful runs "
                   "and use the established observed per-seed percentage summaries.")


def row_exponent(part):
    largest = part["Median"].max()
    return math.floor(math.log10(largest)) - 1 if largest > 0 else 0


def counts(coverage, scale, method):
    row = coverage[(coverage["Environment"] == scale) & (coverage["Method"] == method)].iloc[0]
    return f'n={int(row.Evaluations)}, P={int(row.Problems)}, S={int(row.Seeds)}'


def group_letter(groups, metric, scale, method):
    if metric not in groups:
        return ""
    part = groups[metric]
    selected = part.loc[part["Environment"].eq(scale) & part["Method"].eq(method), "Group"]
    return selected.iloc[0] if not selected.empty else ""


def unavailable(metric, scale, method):
    if metric in INITIAL_METRICS and method not in INITIAL_METHODS:
        return "Not applicable"
    if metric == "initial_makespan":
        return "No feasible starts" if scale in FOLLOWUP_BUDGETS else "Outside analysis scope"
    return "Unavailable"


def latex(text):
    return text.replace("%", r"\%").replace("_", r"\_")


def format_values(statistic, values, metric, exponent):
    divisor = 10 ** exponent
    number_format = ".3g" if metric in ["pdi", "primal_raw"] else ".2f"
    if statistic == "mean_sd":
        center = format(values["Mean"] / divisor, number_format)
        sd = format(values["SD"] / divisor, number_format) if pd.notna(values["SD"]) else "--"
        uncertainty = "(" + sd + ")"
    else:
        center = format(values["Median"] / divisor, number_format)
        q1 = format(values["Q1"] / divisor, number_format)
        q3 = format(values["Q3"] / divisor, number_format)
        uncertainty = "[" + q1 + ", " + q3 + "]"
    return center, uncertainty


def html_style():
    """Share the original benchmark report styling with selected-seed views."""
    return """<style>
body { margin: 28px; color: #17212b; background: #f7f9fb; font: 14px Arial, sans-serif; }
h1 { margin-bottom: 10px; font-size: 26px; }
h2 { margin: 32px 0 12px; font-size: 20px; }
p { max-width: 1050px; line-height: 1.6; }
a { color: #155c93; }
nav { display: flex; flex-wrap: wrap; gap: 12px; margin: 18px 0; }
.table-scroll { overflow-x: auto; border: 1px solid #cdd7e0; border-radius: 6px; }
table { width: 100%; min-width: 1420px; border-spacing: 0; background: white; }
th, td { padding: 12px 10px; border-bottom: 1px solid #dde4eb; text-align: center; }
thead th { background: #e9eff5; font-size: 13px; line-height: 1.4; }
thead th:first-child { z-index: 2; }
th:first-child { position: sticky; left: 0; min-width: 210px; text-align: left; }
tbody th { background: white; font-weight: normal; }
tbody tr:nth-child(even), tbody tr:nth-child(even) th { background: #f3f6f9; }
tbody tr:last-child > * { border-bottom: 0; }
td { min-width: 100px; font-variant-numeric: tabular-nums; white-space: nowrap; }
.center { font-size: 15px; }
.uncertainty { display: block; margin-top: 5px; color: #52616d; font-size: 12px; }
sup { margin-left: 2px; font-size: 10px; }
details { margin-top: 28px; max-width: 1050px; }
summary { cursor: pointer; font-weight: bold; }
@media print { body { margin: 0; background: white; } .table-scroll { overflow: visible; } }
</style>"""


def write_html(statistic, summary, groups, coverage, status):
    metrics = [*METRICS, *INITIAL_METRICS]
    pending = [TITLES[metric] for metric in metrics if metric not in groups]
    title = "Mean and standard deviation"
    description = "Mean above (sample standard deviation)."
    if statistic == "median_quartiles":
        title = "Median and quartiles"
        description = "Median above [Q1, Q3]."
    lines = ["<!doctype html>", '<html lang="en">', "<head>",
             '<meta charset="utf-8">', '<meta name="viewport" content="width=device-width, initial-scale=1">',
             "<title>" + title + " | Statistical analysis</title>", html_style(),
             "</head>", "<body>", "<h1>" + title + "</h1>",
             '<nav aria-label="Summary type"><a href="mean_sd.html">Mean / SD</a>'
             '<a href="median_quartiles.html">Median / Q1 / Q3</a><a href="index.html">Analysis index</a></nav>',
             "<p><strong>" + escape(status) + "</strong></p>",
             "<p>" + description + " Superscripts show the current Tukey-adjusted comparisons "
             "within each metric and scale (α = 0.05). Shared letters mean no detected difference; "
             "they do not establish equivalence. Raw values and their uncertainty share the row multiplier. "
             "Normalized values are percentages.</p>", '<nav aria-label="Scales">']
    if pending:
        lines.append('<p><strong>Descriptive statistics are shown for all metrics. Grouping pending: ' +
                     escape(", ".join(pending)) + '. See the analysis index for fit status.</strong></p>')
    for scale in BUDGETS:
        resources, tasks = scale[1:].split("_t")
        lines.append('<a href="#' + scale + '">' + resources + " × " + tasks + "</a>")
    lines.append("</nav>")
    for scale in BUDGETS:
        resources, tasks = scale[1:].split("_t")
        lines += ['<section id="' + scale + '">', "<h2>Scale " + resources + " × " + tasks + "</h2>"]
        if scale == "r96_t640":
            lines.append("<p><strong>" + escape(preliminary_note(coverage)) + "</strong></p>")
        lines += ['<div class="table-scroll"><table>', "<thead><tr><th scope=\"col\">Metric</th>"]
        for method, heading in zip(METHODS, HEADINGS):
            words = []
            for word in heading:
                words.append(escape(word))
            lines.append('<th scope="col" title="' + escape(method_label(method), quote=True) + '">' + "<br>".join(words) +
                         '<span class="uncertainty">' + counts(coverage, scale, method) + '</span></th>')
        lines.append("</tr></thead><tbody>")
        for metric in metrics:
            part = summary[(summary["Environment"] == scale) & (summary["Metric"] == metric)]
            title = escape(TITLES[metric])
            exponent = 0
            if metric in ["pdi", "primal_raw"]:
                exponent = row_exponent(part)
                title += " (×10<sup>" + str(exponent) + "</sup>)"
            lines.append('<tr data-metric="' + metric + '"><th scope="row">' + title + "</th>")
            for method in METHODS:
                selected = part[part["Method"] == method]
                if selected.empty:
                    lines.append('<td class="unavailable">' + unavailable(metric, scale, method) + '</td>')
                    continue
                values = selected.iloc[0]
                group = group_letter(groups, metric, scale, method)
                center, uncertainty = format_values(statistic, values, metric, exponent)
                if metric == "initial_makespan":
                    uncertainty += f' · n={int(values["Starts"])}'
                superscript = "<sup>" + escape(group) + "</sup>" if group else ""
                lines.append('<td><span class="center">' + center + superscript +
                             '</span><span class="uncertainty">' + uncertainty + "</span></td>")
            lines.append("</tr>")
        lines.append("</tbody></table></div></section>")
    lines += ["<details><summary>Analysis notes</summary>",
              "<p>" + escape(NOTES) + " Lower time and integral values are better; higher optimum attainment is better.</p>",
              '<p><a href="../data/coverage.csv">Method coverage</a> | '
              '<a href="../data/seed_coverage.csv">Per-seed counts and attainment denominators</a></p>',
              "<p>Group letters come directly from the current model comparisons. The model includes problem, "
              "solver-seed, problem/solver-seed, and family-specific training-seed effects. "
              "Time, optima and initial feasibility are regularized. Bernoulli comparisons average complete fitted log odds over the "
              "evaluated problem/seed blocks with joint model uncertainty; they do not generalize to new "
              "training seeds. Tests are approximate. Gaussian fits have boundary variances.</p>",
              "</details>", "</body>", "</html>"]
    return "\n".join(lines)


def write_table(statistic, summary, groups, coverage):
    metrics = [*METRICS, *INITIAL_METRICS]
    lines = []
    scales = list(BUDGETS)
    panel_size = math.ceil(len(METHODS) / math.ceil(len(METHODS) / 5))
    table_number = 0
    for scale_start in range(0, len(scales), 2):
        for method_start in range(0, len(METHODS), panel_size):
            table_number += 1
            selected_methods = METHODS[method_start:method_start + panel_size]
            selected_headings = HEADINGS[method_start:method_start + panel_size]
            # Balance panels so an added method does not create a one-column panel.
            column_count = len(selected_methods)
            data_width = 360 / column_count
            lines += [r"\begin{table*}[!tp]", r"\centering", r"\begingroup", r"\small",
                      r"\setlength{\tabcolsep}{1mm}",
                      r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{110pt}*{" + str(column_count) +
                      r"}{>{\centering\arraybackslash}p{" + str(data_width) + r"pt}}@{}}",
                      r"\toprule"]
            header = [r"\textbf{Metric}"]
            for heading in selected_headings:
                words = []
                for word in heading:
                    words.append(latex(word))
                header.append(r"\textbf{\shortstack{" + r"\\".join(words) + "}}")
            lines.append(" & ".join(header) + r"\\")
            for scale in scales[scale_start:scale_start + 2]:
                resources, tasks = scale[1:].split("_t")
                lines += [r"\midrule", r"\multicolumn{" + str(column_count + 1) +
                          r"}{@{}l}{\textbf{Scale $" + resources + r"\times" + tasks + r"$}}\\"]
                lines.append(" & ".join(["Coverage (n, P, S)"] +
                             [counts(coverage, scale, method).replace("n=", "").replace("P=", "").replace("S=", "")
                              for method in selected_methods]) + r"\\")
                for metric in metrics:
                    part = summary[(summary["Environment"] == scale) & (summary["Metric"] == metric)]
                    title = latex(TITLES[metric])
                    exponent = 0
                    if metric in ["pdi", "primal_raw"]:
                        exponent = row_exponent(part)
                        title += r" ($\times10^{" + str(exponent) + "}$)"
                    if metric == "time":
                        title = r"\shortstack[l]{Time to optimum (s)\\capped}"
                    row = [title]
                    for method in selected_methods:
                        selected = part[part["Method"] == method]
                        if selected.empty:
                            row.append(unavailable(metric, scale, method))
                            continue
                        values = selected.iloc[0]
                        group = group_letter(groups, metric, scale, method)
                        center, uncertainty = format_values(statistic, values, metric, exponent)
                        if metric == "initial_makespan":
                            uncertainty += f' n={int(values["Starts"])}'
                        row.append(r"\result{" + center + "}{" + uncertainty + "}{" + group + "}")
                    lines.append(" & ".join(row) + r"\\")
            description = "Mean above (sample standard deviation)."
            if statistic == "median_quartiles":
                description = "Median above [Q1, Q3]."
            caption = description + " Coverage is evaluations, problems and seed labels. "
            caption += ("Initial makespan uses only fully feasible starts, with one CA-EDF start per problem. "
                        "Its row gives the feasible start count. Superscripts show within-scale Tukey groupings when available. "
                        "Time superscripts compare conditional optimum-attainment hazards from the Cox mixed model.")
            lines += [r"\bottomrule", r"\end{tabular}", r"\endgroup", r"\caption{" + latex(caption) + "}",
                      r"\label{tab:warm-start-" + statistic + "-" + str(table_number) + "}", r"\end{table*}"]
        lines.append(r"\clearpage")
    return "\n".join(lines)
