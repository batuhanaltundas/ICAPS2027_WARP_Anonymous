"""Step 1: prepare every model input and descriptive summary in Python."""
import math
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.io import mmwrite
from scipy.sparse import csr_matrix
from figures.metrics import feasible_primal_events, recorded_primal_events, solver_start_time

from .settings import (BASELINES, BUDGETS, CHECKPOINT, DIVING, FOLLOWUP_BUDGETS, GNN, INITIAL_METHODS,
                       METHODS, METRICS, SEEDS, included_problem, input_name)


def read_trace(text):
    points = []
    for item in text.split("_"):
        if item:
            time, value = item.split(":")
            points.append((float(time), float(value)))
    return sorted(points)


def load_runs(input_dir):
    files = []
    for scale, budget in BUDGETS.items():
        runs = pd.read_csv(input_dir / input_name(scale), na_values=["-"])
        runs["Configuration"] = runs["Configuration"].fillna("").astype(str)
        runs["Primal Data"] = runs["Primal Data"].fillna("")
        runs["Dual Data"] = runs["Dual Data"].fillna("")
        checkpoint = pd.to_numeric(runs["Checkpoint"], errors="coerce")
        runs = runs[runs["Seed"].isin(SEEDS) & (checkpoint.isna() | checkpoint.eq(CHECKPOINT))].copy()
        runs = runs.loc[runs["Problem Index"].map(lambda index: included_problem(scale, index))].copy()
        runs["Environment"] = scale
        runs["TimeLimit"] = budget
        identity = ["Environment", "Model Name", "Configuration", "Seed", "Problem Index", "Wandb Hash", "Checkpoint"]
        runs = runs.drop_duplicates(identity, keep="last")
        files.append(runs)
    return pd.concat(files, ignore_index=True)


def find_reference_optima(runs):
    """Only full-problem, zero-gap solver runs certify the reference optimum."""
    references = []
    for _, row in runs.iterrows():
        restricted = (row["Configuration"].startswith("dive_") or row["Model Name"] == "neural_diving"
                      or row["Model Name"].startswith("dive_"))
        if row["Warm-Start Optimality Gap"] == 0 and not restricted:
            best = float("inf")
            for time, value in read_trace(row["Primal Data"]):
                if time >= 0 and 0 <= value <= row["Max Makespan"]:
                    best = min(best, value)
            references.append({"Environment": row["Environment"], "Problem Index": row["Problem Index"], "Optimum": best})
    references = pd.DataFrame(references)
    return references.groupby(["Environment", "Problem Index"], as_index=False)["Optimum"].min()


def method_name(row):
    if row["Model Name"] == "hgt_edge_resnet_v3":
        return GNN.get(row["Configuration"])
    if row["Model Name"] == "neural_diving":
        return DIVING.get(row["Configuration"])
    return BASELINES.get(row["Model Name"])


def calculate_metrics(row):
    """Integrate the common end-to-end primal and dual step curves."""
    budget = row["TimeLimit"]
    upper = row["Max Makespan"]
    optimum = row["Optimum"]
    solver_start = solver_start_time(row)
    stop = solver_start + row["Warm-Start Model Run Time"]
    has_feasible = bool(feasible_primal_events(row, budget))
    if not math.isfinite(optimum) and has_feasible:
        raise ValueError("A feasible incumbent requires a certified reference optimum.")
    primal = {}
    dual = {}

    events = recorded_primal_events(row)
    events.append((stop, row["Post Warm-Start Makespan"]))

    for time, value in events:
        if 0 <= time <= budget and math.isfinite(value) and 0 <= value <= upper:
            primal[time] = min(primal.get(time, upper), max(value, optimum))

    restricted = (row["Configuration"].startswith("dive_") or row["Model Name"] == "neural_diving"
                      or row["Model Name"].startswith("dive_"))
    if not restricted:
        events = []
        for time, value in read_trace(row["Dual Data"]):
            if time >= 0:
                events.append((solver_start + time, value))
        events.append((stop, row["Lower Bound from Gurobi After Warm-Start"]))
        for time, value in events:
            if 0 <= time <= budget and math.isfinite(value):
                dual[time] = max(dual.get(time, 0), value, 0)

    times = sorted(set([0, budget] + list(primal) + list(dual)))
    current_primal = upper
    current_dual = 0
    previous = 0
    raw_pdi = 0
    raw_primal = 0
    relative_primal = 0
    reached = 0
    total_time = budget
    for time in times:
        duration = time - previous
        gap = max(current_primal - optimum, 0)
        raw_pdi += duration * max(current_primal - current_dual, 0)
        raw_primal += duration * gap
        relative_primal += duration * gap / current_primal
        current_primal = min(current_primal, primal.get(time, current_primal))
        current_dual = max(current_dual, dual.get(time, current_dual))
        if has_feasible and reached == 0 and abs(current_primal - optimum) <= 0.000001:
            reached = 1
            total_time = time
        previous = time
    return [total_time, raw_pdi, 100 * raw_pdi / (budget * upper),
            raw_primal, 100 * relative_primal / budget if has_feasible else 100.0, reached]


def summarize(values):
    return {"Mean": values.mean(), "SD": values.std(), "Median": values.median(),
            "Q1": values.quantile(0.25), "Q3": values.quantile(0.75)}


def write_cells(output, cells, weights):
    cell_table = pd.DataFrame(cells, columns=["Environment", "Method", "TimeCell"] if any(
        "TimeCell" in cell for cell in cells) else ["Environment", "Method"])
    cell_table.to_csv(output / "cells.csv", index=False)
    pairs = []
    for scale, observed in cell_table.groupby("Environment", sort=False):
        for first, second in combinations(observed.index, 2):
            pairs.append({
                "Environment": scale, "First": cell_table.at[first, "Method"],
                "Second": cell_table.at[second, "Method"],
                "FirstIndex": first + 1, "SecondIndex": second + 1, "FamilySize": len(observed),
            })
    pd.DataFrame(pairs, columns=["Environment", "First", "Second", "FirstIndex",
                                "SecondIndex", "FamilySize"]).to_csv(output / "pairs.csv", index=False)
    mmwrite(output / "cell_weights.mtx", csr_matrix(weights))


def prepare_initial_feasibility(runs, data, output):
    output.mkdir(exist_ok=True)
    selected = runs["Method"].isin(INITIAL_METHODS)
    initial = data.loc[selected].reset_index(drop=True)
    counts = runs.loc[selected, ["Feasible Task Count", "Total Task Count"]].to_numpy(dtype=float)
    feasible = counts[:, 0]
    total = counts[:, 1]
    if (not np.isfinite(counts).all() or not np.equal(counts, np.floor(counts)).all()
            or (total <= 0).any() or (feasible < 0).any() or (feasible > total).any()):
        raise ValueError("Invalid pre-optimization task counts.")
    initial["FullyFeasible"] = (feasible == total).astype(int)
    initial["InitialTaskCoverage"] = 100 * feasible / total
    initial["FeasibleTasks"] = feasible.astype(int)
    initial["InfeasibleTasks"] = (total - feasible).astype(int)
    initial.to_csv(output / "analysis.csv", index=False)

    cells, weights, rows = [], [], []
    for scale in BUDGETS:
        for method in INITIAL_METHODS:
            part = initial[initial["Environment"].eq(scale) & initial["Method"].eq(method)]
            if part.empty:
                continue
            cells.append({"Environment": scale, "Method": method})
            weight = np.zeros(len(initial))
            weight[part.index] = 1 / len(part)
            weights.append(weight)
            by_seed = part.groupby("Seed")[["FullyFeasible", "InitialTaskCoverage"]].mean()
            row = {"Environment": scale, "Method": method, "Evaluations": len(part),
                   "Starts": int(part["FullyFeasible"].sum()), "Seeds": len(by_seed)}
            rows.append({**row, "Metric": "initial_feasibility", **summarize(100 * by_seed["FullyFeasible"])})
            rows.append({**row, "Metric": "initial_task_coverage", **summarize(by_seed["InitialTaskCoverage"])})
    pd.DataFrame(rows).to_csv(output / "summary.csv", index=False)
    write_cells(output, cells, weights)


def prepare_initial_makespan(runs, output):
    """Prepare policy-generated makespans conditional on full initial feasibility."""
    columns = ["Environment", "Method", "Problem Index", "Seed", "Wandb Hash", "Checkpoint",
               "Feasible Task Count", "Total Task Count", "Pre-Warmstart Schedule", "Makespan",
               "Max Makespan", "Optimum"]
    selected = runs["Method"].isin(INITIAL_METHODS) & runs["Environment"].isin(FOLLOWUP_BUDGETS)
    initial = runs.loc[selected, columns].copy()
    initial["IsGNN"] = initial["Method"].ne("Improved EDF").astype(int)
    learned = initial["IsGNN"].eq(1)
    initial = initial.loc[~learned | pd.to_numeric(initial["Checkpoint"], errors="coerce").eq(CHECKPOINT)].copy()
    if initial.duplicated(["Environment", "Method", "Problem Index", "Seed"]).any():
        raise ValueError("Repeated initial makespan evaluation identity.")
    feasible = initial["Feasible Task Count"].to_numpy(dtype=float)
    total = initial["Total Task Count"].to_numpy(dtype=float)
    problem_index = initial["Problem Index"].to_numpy(dtype=float)
    if (not np.isfinite([feasible, total, problem_index]).all()
            or not np.equal(problem_index, np.floor(problem_index)).all()
            or not np.equal(feasible, np.floor(feasible)).all() or not np.equal(total, np.floor(total)).all()
            or (total <= 0).any() or (feasible < 0).any() or (feasible > total).any()):
        raise ValueError("Invalid problem identifiers or pre-optimization task counts.")
    initial["Problem"] = initial["Environment"] + "::" + initial["Problem Index"].astype(int).astype(str)
    initial["ProblemSeed"] = initial["Problem"] + "::" + initial["Seed"].astype(str)
    initial["FullyFeasible"] = initial["Feasible Task Count"].eq(initial["Total Task Count"])
    learned = initial["IsGNN"].eq(1)
    hashes = initial["Wandb Hash"].astype("string").str.strip()
    if (hashes.loc[learned].isna() | hashes.loc[learned].eq("")).any():
        raise ValueError("A learned schedule lacks its training-run identifier.")
    initial["TrainingRun"] = np.where(learned, hashes.fillna("") + f"::{CHECKPOINT}", "not_trained")
    initial["Cell"] = initial["Environment"] + "::" + initial["Method"]

    deterministic = initial.loc[~learned].sort_values("Seed", kind="stable")
    fields = ["Feasible Task Count", "Total Task Count", "Pre-Warmstart Schedule", "Makespan"]
    if deterministic.groupby("Problem")[fields].nunique(dropna=False).gt(1).any().any():
        raise ValueError("CA-EDF initial schedules vary across recorded seed labels.")
    initial["UniqueStart"] = learned | initial.index.isin(deterministic.drop_duplicates("Problem").index)
    complete = initial.loc[initial["FullyFeasible"]]
    if (not np.isfinite(complete[["Makespan", "Max Makespan", "Optimum"]]).all().all()
            or not complete["Makespan"].between(0, complete["Max Makespan"]).all()
            or not complete["Optimum"].between(0, complete["Max Makespan"]).all()):
        raise ValueError("A fully feasible start has an invalid makespan or certified reference.")
    initial["RoundedMakespan"] = np.rint(complete["Makespan"])
    initial["InitialMakespan"] = np.maximum(initial["RoundedMakespan"], initial["Optimum"])
    data = initial.loc[initial["FullyFeasible"] & initial["UniqueStart"]].reset_index(drop=True)

    cells, weights, summaries, coverage = [], [], [], []
    for scale in FOLLOWUP_BUDGETS:
        for method in INITIAL_METHODS:
            part = data.loc[data["Environment"].eq(scale) & data["Method"].eq(method)]
            observed = initial.loc[initial["Environment"].eq(scale) & initial["Method"].eq(method)
                                   & initial["UniqueStart"]]
            cell = dict(Environment=scale, Method=method)
            counts = dict(Starts=len(part), Problems=part["Problem"].nunique(),
                          TrainingRuns=part.loc[part["IsGNN"].eq(1), "TrainingRun"].nunique())
            coverage.append({**cell, **counts, "ObservedStarts": len(observed),
                             "FeasibilityPercent": 100 * len(part) / len(observed) if len(observed) else np.nan})
            if part.empty:
                continue
            cells.append(cell)
            weight = np.zeros(len(data))
            weight[part.index] = 1 / len(part)
            weights.append(weight)
            summaries.append({**cell, **counts, "Metric": "initial_makespan",
                              **summarize(part["InitialMakespan"])})

    output.mkdir(exist_ok=True)
    initial.drop(columns="Pre-Warmstart Schedule").to_csv(output / "start_audit.csv", index=False)
    pd.DataFrame(coverage).to_csv(output / "coverage.csv", index=False)
    summary_columns = ["Environment", "Method", "Metric", "Starts", "Problems", "TrainingRuns",
                       "Mean", "SD", "Median", "Q1", "Q3"]
    pd.DataFrame(summaries, columns=summary_columns).to_csv(output / "summary.csv", index=False)
    data[["Environment", "Cell", "Problem", "Seed", "ProblemSeed", "TrainingRun", "IsGNN",
          "InitialMakespan"]].to_csv(output / "analysis.csv", index=False)
    if cells:
        write_cells(output, cells, weights)
    else:
        write_cells(output, [], np.empty((0, 0)))


def prepare_primary(input_dir, output):
    output.mkdir(exist_ok=True)
    runs = load_runs(input_dir)
    references = find_reference_optima(runs)
    references.to_csv(output / "reference_optima.csv", index=False)
    runs = runs.merge(references, on=["Environment", "Problem Index"], how="left", validate="many_to_one")
    runs["Method"] = runs.apply(method_name, axis=1)
    runs = runs[runs["Method"].notna()].reset_index(drop=True)
    if runs.duplicated(["Environment", "Method", "Problem Index", "Seed"]).any():
        raise ValueError("More than one retained evaluation for a method/problem/seed block.")
    runs["HasFeasibleIncumbent"] = [bool(feasible_primal_events(row, row["TimeLimit"]))
                                    for row in runs.to_dict("records")]
    if (runs["HasFeasibleIncumbent"] & ~np.isfinite(runs["Optimum"])).any():
        raise ValueError("Every problem with an observed feasible incumbent needs a finite certified optimum.")

    data = runs[["Environment", "Method", "Seed", "TimeLimit", "Optimum"]].copy()
    for column in ("Model Run Time", "Overhead Time", "Overhead Status"):
        if column in runs:
            data[column] = runs[column]
    data["HasFeasibleIncumbent"] = runs["HasFeasibleIncumbent"]
    data["Problem"] = runs["Environment"] + "::" + runs["Problem Index"].astype(str)
    data["is_gnn"] = data["Method"].isin(GNN.values()).astype(int)
    data["is_diving"] = data["Method"].isin(DIVING.values()).astype(int)
    # Separate random-effect roles, using the seed labels available in the CSVs.
    data["Gurobi_Seed"] = data["Seed"]
    data["GNN_Seed"] = data["Seed"]
    data["Diving_Seed"] = data["Seed"]
    data["ProblemGurobiSeed"] = data["Problem"] + "::gurobi_seed=" + data["Seed"].astype(str)
    data["TimeCell"] = data["Environment"] + "::" + data["Method"]
    values = []
    for _, row in runs.iterrows():
        values.append(calculate_metrics(row))
    # Retain calculation/audit columns while METRICS selects the paper endpoints.
    data[["TotalTime", "PrimalDualIntegral", "NormalizedPDI", "PrimalIntegral",
          "NormalizedPrimalIntegral", "OptimalReached"]] = values
    data["OptimalReached"] = data["OptimalReached"].astype(int)
    data["LogPDI"] = np.log1p(data["PrimalDualIntegral"])
    data["LogNormalizedPDI"] = np.log1p(data["NormalizedPDI"])
    data["LogRawPrimal"] = np.log1p(data["PrimalIntegral"])
    data["LogPrimal"] = np.log1p(data["NormalizedPrimalIntegral"])
    data.to_csv(output / "analysis.csv", index=False)

    # Each row of this matrix averages one method/scale cell. It is prepared
    # here, so R does not group, filter, join, transform, or aggregate the data.
    cells = []
    summaries = []
    coverage = []
    weights = []
    seed_coverage = []
    for scale in BUDGETS:
        for method in METHODS:
            part = data[(data["Environment"] == scale) & (data["Method"] == method)]
            coverage.append({"Environment": scale, "Method": method, "Evaluations": len(part),
                             "Problems": part["Problem"].nunique(), "Seeds": part["Seed"].nunique()})
            for seed, block in part.groupby("Seed"):
                seed_coverage.append({"Environment": scale, "Method": method, "Seed": seed,
                                      "ProblemsEvaluated": len(block),
                                      "OptimalReached": int(block["OptimalReached"].sum()),
                                      "OptimalPercent": 100 * block["OptimalReached"].mean()})
            if part.empty:
                continue
            weight = np.zeros(len(data))
            weight[part.index] = 1 / len(part)
            weights.append(weight)
            cells.append({"Environment": scale, "Method": method, "TimeCell": scale + "::" + method})
            for metric, column in METRICS.items():
                values = part[column]
                eligible = part.loc[values.notna()]
                if metric == "optima":
                    values = 100 * part.groupby("Seed")["OptimalReached"].mean()
                summaries.append({"Environment": scale, "Method": method, "Metric": metric,
                                  "MetricEvaluations": len(eligible),
                                  "MetricProblems": eligible["Problem"].nunique(),
                                  "MetricSeeds": eligible["Seed"].nunique(),
                                  **summarize(values)})
    pd.DataFrame(summaries).to_csv(output / "summary.csv", index=False)
    pd.DataFrame(coverage).to_csv(output / "coverage.csv", index=False)
    pd.DataFrame(seed_coverage).to_csv(output / "seed_coverage.csv", index=False)
    write_cells(output, cells, weights)
    data[["Environment", "Method", "Problem", "Seed", "Optimum", "HasFeasibleIncumbent"]].to_csv(
        output / "reference_eligibility.csv", index=False)
    prepare_initial_feasibility(runs, data, output / "initial_feasibility")
    prepare_initial_makespan(runs, output / "initial_makespan")
    print(f"Prepared {len(data)} evaluations and {len(cells)} method/scale cells.")
