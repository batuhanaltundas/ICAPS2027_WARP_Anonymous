"""Report hourly all-run mean/median and best-seed performance at 640 tasks."""

import argparse
import hashlib
from html import escape
import json
from pathlib import Path

import numpy as np

from .config import PUBLISHED_RUN_DIR, SEEDS
from .data import prepare_data
from statistical_analysis.workflow.primary_data import calculate_metrics
from statistical_analysis.workflow.benchmark_tables import format_values, html_style


METHODS = {
    "WARP": "GNN (Warmstart)",
    "MS": "GNN (Makespan)",
    "PI": "GNN (Primal Integral Accept)",
    "CP-SAT": "CP-SAT",
    "GRB": "Gurobi Empty w/ Heuristics",
}
CATEGORIES = {
    "mean": "Mean of all evaluations",
    "median": "Median of all evaluations",
    "best_seed": "Best seed: mean TTO across its observed evaluations",
}


def rank_seeds_by_tto(block):
    """Rank by mean capped elapsed proof time (generation, overhead and solver), then seed label.

    Zero final optimality gap identifies completed proofs. Other runs contribute
    their full budget. Recorded proof times above the budget are capped there.
    """
    if block.empty:
        raise ValueError("Seed selection requires observed evaluations.")
    elapsed = block["Model Run Time"] + block.get("Overhead Time", 0.0) + block["Warm-Start Model Run Time"]
    if not np.isfinite(elapsed).all() or elapsed.lt(0).any():
        raise ValueError("Seed selection requires finite nonnegative run times.")
    proven = block["Warm-Start Optimality Gap"].eq(0)
    capped = elapsed.clip(upper=block["Budget"]).where(proven, block["Budget"])
    ranking = block.assign(SelectionTTO=capped, ProvenOptimal=proven).groupby("Seed").agg(
        Evaluations=("Seed", "size"),
        ProvenOptimal=("ProvenOptimal", "sum"),
        MeanCappedTTOSeconds=("SelectionTTO", "mean"),
        MeanAttainmentTTOSeconds=("CappedTime", "mean"),
    ).reset_index()
    return ranking.sort_values(["MeanCappedTTOSeconds", "Seed"]).reset_index(drop=True)


def hourly_integrals(runs):
    """Calculate elapsed-horizon NPI and NPDI with the primary metric equations."""
    integrals = {}
    for index, run in runs.iterrows():
        row = run.to_dict()
        for hour in range(1, 13):
            metrics = calculate_metrics({**row, "TimeLimit": hour * 3600})
            np.testing.assert_allclose(metrics[0], min(run.HitTime, hour * 3600))
            integrals[hour, index] = (float(metrics[4]), float(metrics[2]))
        np.testing.assert_allclose(metrics[4], run.NormalizedPrimalIntegral)
    return integrals


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PUBLISHED_RUN_DIR / "inputs")
    parser.add_argument("--output-dir", type=Path, default=PUBLISHED_RUN_DIR / "report")
    parser.add_argument("--selection-scale", choices=["r48_t320", "r96_t640"],
                        default="r96_t640", help="Scale used to select each method's seed.")
    parser.add_argument("--best-seed-only", action="store_true",
                        help="Report only the selected-seed category at 640 tasks.")
    args = parser.parse_args(argv)
    selection_tasks = 320 if args.selection_scale == "r48_t320" else 640
    categories = ({"best_seed": f"640-task performance: best seed selected at {selection_tasks} tasks"}
                  if args.best_seed_only else CATEGORIES)
    data = prepare_data(args.data_dir)
    runs = data.runs.loc[data.runs.Environment.eq("r96_t640")
                         & data.runs.Method.isin(METHODS.values())].copy()
    assert not runs.duplicated(["Method", "Seed", "Problem Index"]).any()
    assert runs.Budget.eq(43200).all()
    # Retain the actual, potentially unequal observed problem sets.
    assert not runs.empty
    seed_performance = []
    best_seeds = {}
    selection_runs = data.runs.loc[data.runs.Environment.eq(args.selection_scale)
                                   & data.runs.Method.isin(METHODS.values())]
    selection_budget_hours = float(selection_runs.Budget.iloc[0]) / 3600
    for label, method in METHODS.items():
        target = runs.loc[runs.Method.eq(method)]
        assert set(target.Seed) == set(SEEDS)
        block = selection_runs.loc[selection_runs.Method.eq(method)]
        assert set(block.Seed) == set(SEEDS)
        if args.selection_scale == "r48_t320":
            assert block.groupby("Seed").size().nunique() == 1
        ranking = rank_seeds_by_tto(block)
        for row in ranking.itertuples(index=False):
            group = block.loc[block.Seed.eq(row.Seed)]
            attained = int(group.Reached.sum())
            seed_performance.append(dict(
                method=label, seed=int(row.Seed), evaluations=len(group),
                selection_environment=args.selection_scale,
                optima_found=attained, found_percent=100 * attained / len(group),
                proven_optimal=int(row.ProvenOptimal),
                mean_capped_tto_hours=float(row.MeanCappedTTOSeconds) / 3600,
                mean_attainment_tto_hours=float(row.MeanAttainmentTTOSeconds) / 3600,
            ))
        best_seeds[label] = int(ranking.iloc[0].Seed)

    grouping = {}
    grouping_manifest = args.output_dir.parent / "results/selected_seeds_from_320/manifest.json"
    if args.best_seed_only and selection_tasks == 320 and grouping_manifest.is_file():
        comparisons = json.loads(grouping_manifest.read_text(encoding="utf-8"))
        source_hashes = {source["file"]: source["sha256"] for source in data.sources}
        comparison_hashes = {source["file"]: source["sha256"] for source in comparisons["sources"]}
        if source_hashes != comparison_hashes:
            raise ValueError("Selected-seed grouping inputs differ from this table's frozen inputs.")
        for group in comparisons["groups"]:
            label = group["Label"]
            if best_seeds[label] != group["Seed"]:
                raise ValueError("Selected-seed grouping must be regenerated for the current seeds.")
            grouping[label] = {field: group[field] for field in
                               ("time_group", "npi_group", "ndpi_group", "optima_group")}

    integrals = hourly_integrals(runs)
    results = []
    for category in categories:
        for hour in range(1, 13):
            for label, method in METHODS.items():
                block = runs.loc[runs.Method.eq(method)]
                if category == "best_seed":
                    block = block.loc[block.Seed.eq(best_seeds[label])]
                times = block.HitTime.to_numpy(float)
                capped = np.minimum(times, hour * 3600) / 3600
                npi = np.asarray([integrals[hour, index][0] for index in block.index])
                ndpi = np.asarray([integrals[hour, index][1] for index in block.index])
                center = np.median if category == "median" else np.mean
                found = int((times <= hour * 3600).sum())
                result = dict(
                    category=category, hour=hour, method=label,
                    tto_hours=float(center(capped)),
                    tto_sd_hours=float(np.std(capped, ddof=1)),
                    npi_percent=float(center(npi)),
                    npi_sd_percent=float(np.std(npi, ddof=1)),
                    ndpi_percent=float(center(ndpi)),
                    ndpi_sd_percent=float(np.std(ndpi, ddof=1)),
                    found_percent=100 * found / len(block),
                    optima_found=found, evaluations=len(block),
                    problems=block["Problem Index"].nunique(), seeds=block.Seed.nunique(),
                    seed=best_seeds[label] if category == "best_seed" else None,
                )
                if category == "best_seed" and hour == 12 and label in grouping:
                    result.update(grouping[label])
                results.append(result)
    lookup = {(r["category"], r["hour"], r["method"]): r for r in results}
    for label in METHODS:
        if not args.best_seed_only:
            for hour in range(1, 13):
                mean = lookup["mean", hour, label]
                median = lookup["median", hour, label]
                assert mean["found_percent"] == median["found_percent"]
        for category in categories:
            rows = [lookup[category, h, label] for h in range(1, 13)]
            assert np.all(np.diff([r["found_percent"] for r in rows]) >= 0)
            assert np.all(np.diff([r["tto_hours"] for r in rows]) >= -1e-12)
            assert all(0 <= r["tto_hours"] <= r["hour"] for r in rows)
    for source in data.sources:
        actual = hashlib.sha256((args.data_dir / source["file"]).read_bytes()).hexdigest()
        assert actual == source["sha256"], "Inputs changed during export."

    definitions = [
        "Scale: 96 agents × 640 tasks. All observed evaluations in the configured problem-1–15 cohort are retained; actual problem, run and seed counts are shown for each method.",
        "Each hour is a cumulative cutoff from evaluation start. TTO includes generation time and first attainment of the certified optimum; it is not time to prove optimality.",
        "When Overhead Time is supplied, it occurs after generation and before the solver, and consumes the existing budget. A fully feasible initial schedule is available at generation end and holds through overhead; an initially optimal schedule has TTO equal to generation time. Partial schedules retain the initial upper fallback. Solver primal and dual traces shift by generation plus overhead; seed selection includes measured overhead in elapsed proof time.",
        "For cutoff h, the time summary uses min(TTO, h hours) for every evaluation. A run not attaining optimum by h contributes h, including runs that succeed later. These are capped descriptive times, not solved-only TTO estimates.",
        "Mean and median categories summarize all observed individual evaluations directly. They do not aggregate seed means. Their optima-found percentage is the same fraction of observed runs that attained optimum by the cutoff; a median of binary indicators is not used as a success rate.",
        f"Seed selection minimizes mean capped elapsed proof time (generation, overhead and solver) across all evaluations at {selection_tasks} tasks. Runs with a zero final optimality gap contribute their elapsed time capped at {selection_budget_hours:g} hours. Other runs contribute that full budget. Equal means are resolved by the lowest seed label. Each chosen seed stays fixed for every 640-task hour.",
        "The 640-task table reports first attainment of the certified objective and cumulative attainment percentage. Seed selection includes the time to finish the solver proof.",
        f"Seed selection uses {selection_tasks}-task outcomes. The hourly summaries describe those seeds on their observed, potentially different 640-task problem sets. Additional evaluations prioritized CP-SAT, GRB, and WARP as the best-performing models for comparison.",
        "PI denotes the Primal Integral Accept training objective, matching the maintained figures.",
        "TTO, NPI, and NPDI are shown as mean (sample standard deviation) in the mean and selected-seed sections. The median section shows median (sample standard deviation). SD uses n minus one in the denominator across observed individual problems.",
        "At each hourly cutoff, a run with no feasible incumbent yet receives NPI = 100%; NPDI retains dual progress. OA includes unsuccessful runs as zero and TTO is capped at that cutoff. No reference optimum is imputed. The selected-seed report is exploratory and does not propagate seed-selection uncertainty.",
        "NPI is the normalized primal integral, 100/h times the integral from zero to h of max(P(t) - f*, 0)/P(t). NPDI is the normalized primal-dual integral, 100/(h U) times the integral of max(P(t) - D(t), 0), where U is the initial upper reference and D is the recorded full-problem dual bound. Both include generation and measured overhead over the elapsed horizon h. With no feasible incumbent by h, NPI is 100%. Lower values are better.",
    ]
    if args.best_seed_only:
        definitions = [note for note in definitions
                       if not note.startswith("Mean and median categories")]
    if grouping:
        definitions.append(
            "Superscript letters on the 12-hour values compare individual model-seed pairs "
            f"using the saved primary fitted models, with {len(METHODS) * (len(METHODS) - 1) // 2} asymptotic Tukey-adjusted "
            "pairwise comparisons per endpoint at alpha 0.05. TTO uses conditional "
            "attainment hazards, NPI and NPDI use conditional log1p fitted responses, and "
            "optimum attainment uses conditional log odds. Pairs sharing a letter have "
            "no detected difference. These comparisons condition on the selected seeds "
            "and estimated variance components. The earlier hourly rows show descriptive values."
        )
    introduction = (
        f"Each method uses only its best seed selected on {selection_tasks} tasks. "
        "The table evaluates those fixed seeds on 640 tasks at hours 1–12. "
        if args.best_seed_only else
        "Three separate categories: all-run mean, all-run median, and best-seed performance. "
    )
    lines = ["<!doctype html><html lang='en'><head><meta charset='utf-8'>",
             "<meta name='viewport' content='width=device-width,initial-scale=1'>",
             "<title>640-task hourly comparison | Selected seeds</title>",
             html_style(), "</head><body>", "<h1>640-task comparison at every hour</h1>",
             '<nav aria-label="Summary type"><a href="mean_sd.html">Original mean / SD report</a>'
             '<a href="index.html">Analysis index</a></nav>',
             "<p>" + introduction + "</p>",
             "<p>Mean above (sample standard deviation). Time is capped at each hourly "
             "cutoff and displayed in hours. NPI and NPDI are percentages normalized "
             "over the elapsed interval.</p>"]
    if grouping:
        lines.append(
            '<p>Superscripts on the 12-hour results show Tukey-adjusted grouping for '
            f'the {len(METHODS)} selected model–seed pairs (alpha 0.05). '
            '<a href="selected_seeds_from_320_groups.html">Fitted comparisons and diagnostics</a>.</p>'
        )
    metric_rows = [
        ("time", "Time to optimum (h), capped", "tto_hours", "tto_sd_hours", "time_group"),
        ("primal", "Primal, normalized (NPI, %)", "npi_percent", "npi_sd_percent", "npi_group"),
        ("pdi_normalized", "PDI, normalized (NPDI, %)", "ndpi_percent", "ndpi_sd_percent", "ndpi_group"),
        ("optima", "Optima reached (%)", "found_percent", None, "optima_group"),
    ]
    for category, title in categories.items():
        lines += [f"<section id='{category}'><h2>{escape(title)}</h2>"]
        if category == "best_seed":
            lines.append("<p>Fixed selected seeds: " + "; ".join(
                f"{label}: {best_seeds[label]}" for label in METHODS) + ".</p>")
            lines.append("<p>Selection-scale performance: " + "; ".join(
                f"{r['method']}: mean capped elapsed proof time (generation, overhead and solver) "
                f"{r['mean_capped_tto_hours'] * 3600:.2f} s, "
                f"{r['proven_optimal']}/{r['evaluations']} proven optimal"
                for r in seed_performance if r['seed'] == best_seeds[r['method']]
            ) + ".</p>")
        lines.append('<div class="table-scroll"><table><thead><tr><th scope="col" rowspan="2">Hour</th>')
        for label in METHODS:
            row = lookup[category, 12, label]
            seed_text = f"Seed {row['seed']}" if category == "best_seed" else "Seeds 10–14"
            lines.append(f'<th scope="colgroup" colspan="4">{label}<br>{seed_text}'
                         f'<span class="uncertainty">n={row["evaluations"]}, P={row["problems"]}, S={row["seeds"]}</span></th>')
        lines.append("</tr><tr>" + '<th scope="col">TTO (h)</th><th scope="col">NPI (%)</th>'
                     '<th scope="col">NPDI (%)</th><th scope="col">Optima found</th>' * len(METHODS) + "</tr></thead><tbody>")
        for hour in range(1, 13):
            lines.append(f'<tr id="{category}_{hour}"><th scope="row">{hour}</th>')
            for label in METHODS:
                row = lookup[category, hour, label]
                for metric, metric_title, value_field, sd_field, group_field in metric_rows:
                    values = {"Mean": row[value_field], "SD": row[sd_field] if sd_field else np.nan}
                    center, uncertainty = format_values("mean_sd", values, metric, 0)
                    group = row.get(group_field, "")
                    superscript = f"<sup>{escape(group)}</sup>" if group else ""
                    lines.append(f'<td><span class="center">{center}{superscript}</span>'
                                 f'<span class="uncertainty">{uncertainty if sd_field else ""}</span></td>')
            lines.append("</tr>")
        lines.append("</tbody></table></div></section>")
    lines += ["<details open><summary>Definitions and interpretation</summary><ul>",
              *[f"<li>{escape(note)}</li>" for note in definitions],
              "</ul></details></body></html>"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_best_seed" if args.best_seed_only else ""
    if args.selection_scale == "r48_t320":
        suffix += "_from_320"
    stem = args.output_dir / ("hourly_640_comparison" + suffix)
    stem.with_suffix(".html").write_text("\n".join(lines), encoding="utf-8")
    stem.with_suffix(".json").write_text(json.dumps(dict(
        definitions=definitions, sources=data.sources,
        input_directory=args.data_dir.name, best_seeds=best_seeds,
        selection_environment=args.selection_scale,
        selection_criterion="lowest mean capped elapsed proof time (generation, overhead and solver) across all evaluations, then lowest seed label",
        selection_budget_hours=selection_budget_hours,
        standard_deviation_ddof=1,
        integral_normalization="elapsed hourly horizon in seconds",
        metric_equations="statistical_analysis.workflow.primary_data.calculate_metrics",
        grouping_manifest=grouping_manifest.relative_to(args.output_dir.parent).as_posix() if grouping else None,
        grouping_horizon_hours=12 if grouping else None,
        seed_performance=seed_performance, results=results,
    ), indent=2) + "\n", encoding="utf-8")
    print("Best seeds:", best_seeds)
    for category in categories:
        print(category, [(label, lookup[category, 12, label]["tto_hours"],
                          lookup[category, 12, label]["found_percent"])
                         for label in METHODS])
    print(f"Saved {stem.name}.html")


if __name__ == "__main__":
    main()
