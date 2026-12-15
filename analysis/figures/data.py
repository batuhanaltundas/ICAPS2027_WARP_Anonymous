"""Read original evaluation CSVs and prepare the data needed by figures."""

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    ATOL,
    CHECKPOINT,
    CORE_METHODS,
    EXPECTED_PROBLEMS,
    MAIN_METHODS,
    METHOD_LABELS,
    SCALE_SPECS,
    SEEDS,
)
from .metrics import calculate_run, feasible_primal_events, is_diving, valid_primal_points
from statistical_analysis.workflow.settings import included_problem


@dataclass
class FigureData:
    """Prepared observations and provenance shared by every figure family."""

    runs: pd.DataFrame
    exported_runs: pd.DataFrame
    summary: pd.DataFrame
    coverage: pd.DataFrame
    references: pd.DataFrame
    available_methods: dict
    main_methods: list
    sources: list


def prepare_data(data_dir: Path) -> FigureData:
    """Prepare figures from seven original scale CSVs without writing files."""
    raw, sources = load_runs(Path(data_dir).resolve())
    references = reference_optima(raw)
    data = raw.loc[raw["Method"].notna()].merge(
        references[["Environment", "Problem Index", "Optimum"]],
        on=["Environment", "Problem Index"],
        how="left",
        validate="many_to_one",
    )
    assert all(np.isfinite(row["Optimum"]) or not feasible_primal_events(row, row["Budget"])
               for row in data.to_dict("records")), "Missing certified reference for a feasible run."
    assert not data.duplicated(["Environment", "Method", "Seed", "Problem Index"]).any()
    coverage, available_methods = run_coverage(data)
    runs, exported_runs, summary = summarize_runs(data)
    return FigureData(
        runs=runs,
        exported_runs=exported_runs,
        summary=summary,
        coverage=coverage,
        references=references,
        available_methods=available_methods,
        main_methods=MAIN_METHODS,
        sources=sources,
    )


def load_runs(data_dir):
    """Read configured seeds/checkpoints and map raw method identities."""
    columns = [
        "Model Name",
        "Configuration",
        "Seed",
        "Checkpoint",
        "Problem Index",
        "Wandb Hash",
        "Model Run Time",
        "Warm-Start Model Run Time",
        "Warm-Start Max Time Limit",
        "Time Taken to Verify Optimality",
        "Warm-Start Optimality Gap",
        "Primal Data",
        "Dual Data",
        "Lower Bound from Gurobi After Warm-Start",
        "Max Makespan",
        "Post Warm-Start Makespan",
        "Feasible Task Count",
        "Total Task Count",
        "Makespan",
    ]
    frames, source_manifest = [], []
    for environment, (resources, tasks, budget) in SCALE_SPECS.items():
        path = data_dir / (
            f"warmstart_eval_problem_set_r{resources}_t{tasks}"
            "_s15_f35_tw15_w25_no_capacity_schedule_first.csv"
        )
        available = pd.read_csv(path, nrows=0).columns
        optional = [column for column in ("Overhead Time", "Overhead Status") if column in available]
        frame = pd.read_csv(path, usecols=columns + optional, na_values=["-"])
        frame["Primal Data"] = frame["Primal Data"].fillna("")
        frame["Dual Data"] = frame["Dual Data"].fillna("")
        frame["Configuration"] = frame["Configuration"].fillna("").astype(str)
        cp = pd.to_numeric(frame["Checkpoint"], errors="coerce")
        frame = frame.loc[frame["Seed"].isin(SEEDS) & (cp.isna() | cp.eq(CHECKPOINT))].copy()
        frame = frame.loc[frame["Problem Index"].map(lambda index: included_problem(environment, index))].copy()
        frame["Environment"] = environment
        frame["Budget"] = budget
        identity = [
            "Environment",
            "Model Name",
            "Configuration",
            "Seed",
            "Problem Index",
            "Wandb Hash",
            "Checkpoint",
        ]
        frame = frame.drop_duplicates(identity, keep="last")
        key = frame["Model Name"].copy()
        learned = key.str.startswith(("hgt_", "neural_"))
        key.loc[learned] += " - " + frame.loc[learned, "Configuration"]
        frame["Method"] = key.map(METHOD_LABELS)
        frames.append(frame)
        source_manifest.append(
            dict(
                file=path.name,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                retained_source_rows=len(frame),
                budget_seconds=budget,
            )
        )

    return pd.concat(frames, ignore_index=True), source_manifest


def reference_optima(raw):
    """Certify shared full-problem optima, excluding restricted diving solves."""
    reference_candidates = []
    for row in raw.to_dict("records"):
        if is_diving(row) or row["Warm-Start Optimality Gap"] != 0:
            continue
        points = valid_primal_points(row)
        if points:
            best, first_time = min((v, t) for t, v in points)
            reference_candidates.append(
                {
                    "Environment": row["Environment"],
                    "Problem Index": row["Problem Index"],
                    "Optimum": best,
                    "Reference model": row["Model Name"],
                    "Reference configuration": row["Configuration"],
                    "Reference seed": row["Seed"],
                    "Reference solver time": first_time,
                }
            )
    references = (
        pd.DataFrame(reference_candidates)
        .sort_values(["Environment", "Problem Index", "Optimum"], kind="stable")
        .drop_duplicates(["Environment", "Problem Index"])
    )
    assert not references.empty
    return references


def run_coverage(data):
    """Keep observed blocks and record missing or incomplete evaluations."""
    # Include every observed block; retain balance flags and actual denominators.
    available_methods, coverage_rows = {}, []
    for environment in SCALE_SPECS:
        block = data.loc[data["Environment"].eq(environment)]
        problem_ids = set(block.loc[block["Method"].isin(CORE_METHODS), "Problem Index"])
        assert problem_ids
        if environment != "r96_t640":
            assert len(problem_ids) == EXPECTED_PROBLEMS
        available = []
        for method in METHOD_LABELS.values():
            group = block.loc[block["Method"].eq(method)]
            complete = (
                set(group["Seed"]) == set(SEEDS)
                and len(group) == len(SEEDS) * EXPECTED_PROBLEMS
                and all(set(g["Problem Index"]) == problem_ids for _, g in group.groupby("Seed"))
            )
            if method in CORE_METHODS and environment != "r96_t640":
                assert complete, f"Incomplete required method: {environment}, {method}"
            if not group.empty:
                available.append(method)
            coverage_rows.append(
                dict(
                    Environment=environment,
                    Method=method,
                    ObservedRuns=len(group),
                    ExpectedRuns=len(SEEDS) * EXPECTED_PROBLEMS,
                    Included=not group.empty,
                    Balanced=complete,
                    Status="complete" if complete else ("missing" if group.empty else "incomplete"),
                )
            )
        available_methods[environment] = available
    coverage = pd.DataFrame(coverage_rows)
    for environment in SCALE_SPECS:
        block = data.loc[data["Environment"].eq(environment)]
        assert set(block["Method"]) == set(available_methods[environment])
        assert block.groupby("Problem Index")["Max Makespan"].nunique().eq(1).all()

    return coverage, available_methods


def summarize_runs(data):
    """Calculate per-run curves and full-budget descriptive summaries."""
    computed = pd.DataFrame([calculate_run(row) for row in data.to_dict("records")])
    runs = pd.concat([data.reset_index(drop=True), computed], axis=1)
    assert runs["NormalizedPrimalIntegral"].between(0, 100 + ATOL).all()
    assert np.isfinite(runs["HitTime"]).equals(runs["Reached"])
    numeric_columns = [
        "Environment",
        "Method",
        "Seed",
        "Problem Index",
        "Budget",
        "Optimum",
        "Reached",
        "HasFeasibleIncumbent",
        "HitTime",
        "CappedTime",
        "NormalizedPrimalIntegral",
        "LegacyTimeBeforeVerification",
    ]
    # CSV uses an empty HitTime for censored runs; Reached disambiguates failures.
    exported_runs = runs[numeric_columns + [column for column in ("Overhead Time", "Overhead Status")
                                           if column in runs]].copy()
    exported_runs["HitTime"] = exported_runs["HitTime"].replace(np.inf, np.nan)
    summary = runs.groupby(["Environment", "Method"], sort=False).agg(
        Evaluations=("Seed", "size"),
        OptimaReachedPercent=("Reached", lambda x: 100 * x.mean()),
        CappedTimeMean=("CappedTime", "mean"),
        CappedTimeMedian=("CappedTime", "median"),
        PrimalIntegralMean=("NormalizedPrimalIntegral", "mean"),
        PrimalIntegralMedian=("NormalizedPrimalIntegral", "median"),
    )
    return runs, exported_runs, summary


def export_data(data: FigureData, output_dir: Path) -> None:
    """Write figure-only numeric exports; censored HitTime values are empty."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data.coverage.to_csv(output_dir / "run_coverage.csv", index=False)
    data.references.to_csv(output_dir / "reference_optima.csv", index=False)
    data.exported_runs.to_csv(output_dir / "figure_run_metrics.csv", index=False)
    data.summary.to_csv(output_dir / "figure_summary.csv")
