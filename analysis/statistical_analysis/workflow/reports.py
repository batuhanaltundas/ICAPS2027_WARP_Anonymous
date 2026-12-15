"""Write HTML and LaTeX from the same tables and grouping letters."""
from html import escape
from itertools import count

import pandas as pd

from .benchmark_tables import (NOTES, preliminary_note, write_html as benchmark_html,
                               write_table as benchmark_latex)
from .settings import INITIAL_METRICS, METRICS, TITLES, method_label

QUALITY_NOTES = (
    "Initial-quality comparisons are WS minus the named comparator. Marginal differences "
    "are in percentage points (pp). Search comparisons measure additional solver "
    "seconds to the known optimum on a common horizon. Negative differences favor WS. "
    "The intervals are pointwise 95% intervals. Holm adjustments preserve the planned families."
)
def scale_label(scale):
    resources, tasks = scale.split("_t")
    return f"{resources[1:]} × {tasks}"


def number(value):
    if pd.isna(value):
        return "—"
    return f"{value:.4g}"


def interval(lower, upper):
    return f"[{number(lower)}, {number(upper)}]" if pd.notna(lower) and pd.notna(upper) else "—"


def p_value(value):
    if pd.notna(value) and value < 0.001:
        return "<0.001"
    return number(value)


def benchmark_data(run, grouped_metrics):
    data = run / "data"
    summary = pd.read_csv(data / "summary.csv")
    for name in ("initial_feasibility", "initial_makespan"):
        initial = data / name / "summary.csv"
        if initial.is_file():
            summary = pd.concat([summary, pd.read_csv(initial)], ignore_index=True)
    groups = {}
    for metric in grouped_metrics:
        groups[metric] = pd.read_csv(run / "results" / "primary" / f"{metric}_groups.csv")
    return summary, groups, pd.read_csv(data / "coverage.csv")


def paired_effects(path, label_column, filters):
    if not path.is_file():
        return []
    contrasts = pd.read_csv(path)
    for column, value in filters.items():
        contrasts = contrasts.loc[contrasts[column].eq(value)]
    tables = []
    for (cohort, adjustment), block in contrasts.groupby(["Cohort", "Adjustment"], sort=False):
        rows = []
        for _, row in block.iterrows():
            seconds = row["estimate"] * row["Horizon"]
            lower = row["lower.CL"] * row["Horizon"]
            upper = row["upper.CL"] * row["Horizon"]
            rows.append([scale_label(row["Scale"]), method_label(row[label_column]).replace("_", " "),
                         int(row["Pairs"]), int(row["Seeds"]), number(seconds),
                         interval(lower, upper), p_value(row["HolmP"])])
        title = f"{cohort.replace('_', ' ').capitalize()} — {adjustment.replace('_', ' ')}"
        if "Family" in filters:
            title += f" — {filters['Family']}"
        tables.append((title, ["Scale", "Contrast", "Pairs", "Seeds", "Seconds", "95% CI", "Holm p"], rows))
    return tables


def quality_tables(run):
    data = run / "data" / "initial_quality"
    results = run / "results" / "initial_quality"
    summary = pd.read_csv(data / "quality_summary.csv")
    tables = [("Observed starts", ["Scale", "Method", "n", "Complete", "Complete (%)", "Task coverage (%)"],
               [[scale_label(row.Scale), method_label(row.Method), row.Evaluations, row.CompleteStarts,
                 number(row.CompletePercent), number(row.MeanCoveragePercent)] for row in summary.itertuples()])]
    diagnostics = pd.read_csv(results / "fit_diagnostics.csv").set_index("Model")
    for model, title in [("fully_feasible", "Fully feasible starts"), ("coverage", "Feasible task coverage")]:
        marginal = pd.read_csv(results / f"{model}_marginal_contrasts.csv")
        conditional = pd.read_csv(results / f"{model}_contrasts.csv")
        valid = bool(diagnostics.at[model, "Valid"])
        rows = []
        for kind, source in [("Marginal (pp)", marginal), ("Conditional OR", conditional)]:
            if kind.startswith("Marginal"):
                columns = ["DifferencePP", "Lower95PP", "Upper95PP"]
            else:
                columns = ["OddsRatio", "ORLower95", "ORUpper95"]
            for _, row in source.iterrows():
                estimate, lower, upper = row[columns]
                p = p_value(row["HolmP"]) if valid else "—"
                rows.append([scale_label(row.Scale), method_label(row.Comparison), kind, number(estimate), interval(lower, upper), p])
        tables.append((title, ["Scale", "Comparator", "Effect", "Estimate", "95% CI", "Holm p"], rows))
    coverage = pd.read_csv(data / "pair_coverage.csv")
    tables.append(coverage_table(coverage, ["Comparison"], "Search cohort coverage", "Inferential"))
    tables.extend(paired_effects(results / "search_contrasts.csv", "Comparison", {}))
    return tables


def coverage_table(frame, extra_columns, title, eligibility):
    headings = ["Scale", *extra_columns, "Cohort", "Pairs", "Seeds", "Eligible"]
    rows = []
    for _, row in frame.iterrows():
        rows.append([scale_label(row["Scale"]), *[method_label(row[column]) for column in extra_columns],
                     row["Cohort"].replace("_", " "), row["Pairs"], row["Seeds"],
                     "Yes" if row[eligibility] else "No"])
    return title, headings, rows


def schedule_tables(run):
    results = run / "results" / "schedules"
    summary = pd.read_csv(results / "summary.csv")
    rows = []
    for row in summary.itertuples():
        scale = "Pooled" if row.Scale == "pooled_observed" else scale_label(row.Scale)
        rows.append([scale, row.Cohort.replace("_", " "), row.Pairs, row.Seeds,
                     row.AssignmentSetEqualPairs, row.PerAgentSequenceEqualPairs,
                     number(row.TaskWeightedSameAssignmentPct)])
    headings = ["Scale", "Cohort", "Pairs", "Seeds", "Same assignments", "Same agent queues", "Same tasks (%)"]
    return [("MS and WS initial schedules", headings, rows)]


def report_sections(run, completed):
    sections = {}
    if "initial_quality" in completed:
        sections["initial_quality_and_search.html"] = (
            "Initial quality and search", QUALITY_NOTES, quality_tables(run),
            [("Fit diagnostics", "../results/initial_quality/fit_diagnostics.csv"),
             ("Leave-one-seed-out results", "../results/initial_quality/leave_one_seed_out.csv")])
    if "schedules" in completed:
        sections["schedule_comparison.html"] = (
            "Schedule comparisons", "Pairs match MS and WS by scale, problem, and recorded seed. "
            "Equal agent queues require matching ordered task lists for every agent.", schedule_tables(run),
            [("Whole-schedule details", "../results/schedules/pair_details.csv")])
    return sections


def html_report(title, note, tables, links, images=()):
    lines = [f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title>""", """<style>
body{max-width:82rem;margin:2rem auto;padding:0 1rem;font:16px/1.5 system-ui,sans-serif;color:#182534;background:#f7f9fc}
nav,section{background:white;border:1px solid #dce4ef;border-radius:.5rem;padding:1rem;margin:1rem 0}
nav a{display:inline-block;margin:.25rem 1rem .25rem 0} a{color:#155c93}
.scroll{overflow:auto} table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
caption{text-align:left;font-weight:650;padding:.5rem 0} th,td{padding:.45rem .6rem;text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left} thead{background:#e6edf6}
tbody tr:nth-child(even){background:#f1f5fb} sup{color:#174e83;font-weight:bold;margin-left:.15em}
.spread{display:block;font-size:.875em;color:#46566c}
summary{cursor:pointer;font-weight:600;margin:.5rem 0}
.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(16rem,1fr));gap:1rem}
.gallery figure{margin:0;padding:.6rem;border:1px solid #dce4ef}.gallery img{width:100%;height:13rem;object-fit:contain}
</style></head><body>""",
             f'<h1>{escape(title)}</h1><p>{escape(note)}</p>', '<section>']
    for label, target in links:
        lines.append(f'<p><a href="{escape(target, quote=True)}">{escape(label)}</a></p>')
    for table_index, (caption, headings, rows) in enumerate(tables):
        display = " open" if table_index == 0 else ""
        lines.append(f'<details{display}><summary>{escape(caption)}</summary><div class="scroll"><table aria-label="{escape(caption, quote=True)}">')
        lines.append('<thead><tr>' + "".join(f'<th scope="col">{escape(h)}</th>' for h in headings) + '</tr></thead><tbody>')
        for row in rows:
            lines.append('<tr>' + "".join(f'<td>{escape(str(cell))}</td>' for cell in row) + '</tr>')
        lines.append('</tbody></table></div></details>')
    if images:
        lines.append('<div class="gallery">')
        for label, image, download in images:
            lines.append(f'<figure><a href="{escape(download, quote=True)}">'
                         f'<img loading="lazy" src="{escape(image, quote=True)}" alt="{escape(label, quote=True)}">'
                         f'</a><figcaption>{escape(label)}</figcaption></figure>')
        lines.append('</div>')
    lines.append('</section>')
    return "\n".join(lines + ['</body></html>'])


LATEX_CHARACTERS = {
    '\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$', '#': r'\#', '_': r'\_',
    '{': r'\{', '}': r'\}', '~': r'\textasciitilde{}', '^': r'\textasciicircum{}',
    '—': '---', '×': r'\ensuremath{\times}', 'α': r'\ensuremath{\alpha}', '’': "'",
    '<': r'\textless{}', '>': r'\textgreater{}',
}


def latex_text(value):
    return "".join(LATEX_CHARACTERS.get(character, character) for character in str(value))


def latex_report(sections, status, benchmarks):
    lines = [
        r'% Add \usepackage{booktabs,array,tabularx} to the main document preamble.',
        r'% After \appendix, include this file with \input{path/to/appendix.tex}.',
        r'\section{Warm-start analysis}', latex_text(status), '',
        latex_text(preliminary_note(benchmarks[2])), '', latex_text(NOTES), '',
    ]
    lines.append(r"\newcommand{\result}[3]{\begin{tabular}[c]{@{}c@{}}#1\textsuperscript{#3}\\{#2}\end{tabular}}")
    for statistic, title in [("mean_sd", "Mean and standard deviation"),
                             ("median_quartiles", "Median and quartiles")]:
        lines.append(r"\subsection{" + title + "}")
        lines.append(benchmark_latex(statistic, *benchmarks))
    labels = count(1)
    for title, note, tables, _ in sections:
        lines.extend([r'\subsection{' + latex_text(title) + '}', latex_text(note), ''])
        for caption, headings, rows in tables:
            for start in range(0, len(rows), 18):
                label = next(labels)
                continued = ' (continued)' if start else ''
                format_spec = '@{}X' + 'r' * (len(headings) - 1) + '@{}'
                lines.extend([
                    r'\begin{table*}[!tp]', r'\centering', r'\footnotesize',
                    r'\setlength{\tabcolsep}{3pt}',
                    r'\caption{' + latex_text(caption + continued) + '}',
                    r'\label{tab:warm-start-appendix-' + str(label) + '}',
                    r'\begin{tabularx}{\textwidth}{' + format_spec + '}', r'\toprule',
                    ' & '.join(latex_text(h) for h in headings) + r' \\', r'\midrule',
                ])
                for row in rows[start:start + 18]:
                    lines.append(' & '.join(latex_text(cell) for cell in row) + r' \\')
                lines.extend([r'\bottomrule', r'\end{tabularx}', r'\end{table*}', ''])
        lines.append(r'\clearpage')
    return '\n'.join(lines)


def write_reports(run, cox_status, grouped_metrics=(), completed=()):
    status = {
        "preparing": "Descriptive results are available. Statistical analysis is starting.",
        "pending": "Cox inference is pending. Capped time summaries are available.",
        "failed": "The Cox fit failed. Capped time summaries are available.",
        "complete": "Cox inference is complete.",
    }[cox_status]
    pending = [TITLES[metric] for metric in METRICS
               if metric not in grouped_metrics and metric != "time"]
    if pending:
        status += " Grouping pending for " + ", ".join(pending) + "."
    ungrouped_initial = [TITLES[metric] for metric in INITIAL_METRICS if metric not in grouped_metrics]
    if ungrouped_initial:
        status += " Grouping pending for " + ", ".join(ungrouped_initial) + "."
    if "initial_task_coverage" in grouped_metrics:
        diagnostics = pd.read_csv(run / "results/primary/initial_task_coverage_diagnostics.csv").iloc[0]
        if not diagnostics["PositiveHessian"]:
            status += " The task-coverage fit reported a non-positive-definite Hessian. Treat its letters as provisional."
    benchmarks = benchmark_data(run, grouped_metrics)
    sections = report_sections(run, completed)
    links = [("Mean and standard deviation", "mean_sd.html"),
             ("Median and quartiles", "median_quartiles.html"),
             ("Extended analysis appendix", "appendix.tex")]
    if "published_estimates" in completed:
        status += " Figures and summaries were recomputed using the published estimates and adjusted comparisons."
    if (run / "logs/cox.log").is_file():
        links.append(("Cox log", "../logs/cox.log"))
    for label, filename in [
        ("Supplement tables (LaTeX)", "supplement_tables.tex"),
        ("NPI/NPDI heatmap (LaTeX)", "npi_npdi_through_320_heatmap.tex"),
        ("Table 1: TTO/OA heatmap (LaTeX)", "tto_oa_through_320_heatmap.tex"),
        ("640-task best-seed hourly report (seeds selected at 320 tasks)", "hourly_640_comparison_best_seed_from_320.html"),
        ("640-task best-seed fitted comparisons and diagnostics", "selected_seeds_from_320_groups.html"),
    ]:
        if (run / "report" / filename).is_file():
            links.append((label, filename))
    if (run / "results/primary/time_diagnostics.csv").is_file():
        links.append(("Cox fit diagnostics", "../results/primary/time_diagnostics.csv"))
    if "time" in grouped_metrics:
        links.extend([("Cox log-hazard estimates", "../results/primary/time_estimates.csv"),
                      ("Cox log-hazard Tukey contrasts", "../results/primary/time_comparisons.csv")])
    if "initial_task_coverage" in grouped_metrics:
        links.extend([("Initial task coverage model estimates", "../results/primary/initial_task_coverage_estimates.csv"),
                      ("Initial task coverage Tukey contrasts", "../results/primary/initial_task_coverage_comparisons.csv"),
                      ("Initial task coverage diagnostics", "../results/primary/initial_task_coverage_diagnostics.csv")])
    if "initial_makespan" in grouped_metrics:
        links.extend([("Initial makespan model estimates", "../results/primary/initial_makespan_estimates.csv"),
                      ("Initial makespan Tukey contrasts", "../results/primary/initial_makespan_comparisons.csv"),
                      ("Initial makespan diagnostics", "../results/primary/initial_makespan_diagnostics.csv"),
                      ("Initial makespan cohort coverage", "../data/initial_makespan/coverage.csv")])
    pages = {}
    for filename, (title, note, tables, sources) in sections.items():
        links.append((title, filename))
        pages[filename] = html_report(title, note, tables, [("Analysis index", "index.html"), *sources])
    if "figures" in completed:
        links.append(("Conference figures", "figures.html"))
        figures = [("Analysis index", "index.html")]
        images = []
        for figure in sorted((run / "figures").glob("*.pdf")):
            label = figure.stem.replace("_", " ")
            download = f"../figures/{figure.name}"
            thumbnail = figure.with_suffix(".png")
            if thumbnail.is_file():
                images.append((label, f"../figures/{thumbnail.name}", download))
            else:
                figures.append((label, download))
        pages["figures.html"] = html_report("Conference figures", "Select a figure to open its PDF.", [], figures, images)
    pages["index.html"] = html_report("Warm-start analysis", status, [], links)
    pages["mean_sd.html"] = benchmark_html("mean_sd", *benchmarks, status)
    pages["median_quartiles.html"] = benchmark_html("median_quartiles", *benchmarks, status)
    pages["appendix.tex"] = latex_report(sections.values(), status, benchmarks)
    output = run / "report"
    output.mkdir(exist_ok=True)
    for name, content in pages.items():
        path = output / name
        temporary = path.with_suffix(".tmp")
        temporary.write_text(content + "\n", encoding="utf-8")
        temporary.replace(path)
