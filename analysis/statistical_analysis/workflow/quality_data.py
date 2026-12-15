"""Prepare and validate inputs before R fits the initial-quality/search models."""
import math

import numpy as np
import pandas as pd
from patsy import dmatrix

from .settings import CHECKPOINT, FOLLOWUP_BUDGETS, SEEDS, input_name

METHODS = ("MS", "Primal", "WS", "EDF")
PAIRS = ("MS", "Primal", "EDF")
KEY = ["Scale", "Seed", "ProblemIndex"]
TOL = 1e-6


def paired_formula(terms, random_terms):
    fixed_terms = " + ".join(terms) or "1"
    return f"Difference ~ {fixed_terms} + {random_terms}"


def trace(text):
    if pd.isna(text) or text == "":
        return []
    return sorted(tuple(map(float, item.split(":"))) for item in text.split("_") if item)


def search_hit(row, horizon):
    if row.InitialOptimal:
        return 0.0, 1
    events = trace(row["Primal Data"])
    events.append((row["Warm-Start Model Run Time"], row["Post Warm-Start Makespan"]))
    times = []
    for time, value in events:
        if math.isfinite(time) and time >= 0 and math.isfinite(value) and 0 <= value <= row["Max Makespan"]:
            if value < row.Optimum - TOL:
                raise ValueError(f"Solver incumbent below reference: {row.Problem}, {row.Method}")
            if abs(value - row.Optimum) <= TOL and time <= horizon:
                times.append(time)
    return (min(times), 1) if times else (horizon, 0)


def prepare_quality(input_dir, reference_path, out):
    out.mkdir(parents=True, exist_ok=True)
    refs = pd.read_csv(reference_path).rename(
        columns={"Environment": "Scale", "Problem Index": "ProblemIndex"})
    frames = []
    for scale, budget in FOLLOWUP_BUDGETS.items():
        path = input_dir / input_name(scale)
        raw = pd.read_csv(path, na_values=["-"])
        checkpoint = pd.to_numeric(raw.Checkpoint, errors="coerce")
        raw = raw[raw.Seed.isin(SEEDS) & (checkpoint.isna() | checkpoint.eq(CHECKPOINT))].copy()
        raw["Method"] = np.where(raw["Model Name"].eq("Improved EDF"), "EDF",
            np.where(raw["Model Name"].eq("hgt_edge_resnet_v3"), raw.Configuration.map(
                {"ms": "MS", "ws": "WS", "primal_accept": "Primal"}), None))
        raw = raw[raw.Method.isin(METHODS)].copy()
        raw["Scale"] = scale
        raw["Budget"] = budget
        frames.append(raw)
    data = pd.concat(frames, ignore_index=True).rename(columns={"Problem Index": "ProblemIndex"})
    if data.duplicated(KEY + ["Method"]).any():
        raise ValueError("Repeated method/problem/seed identities")
    data = data.merge(refs, on=["Scale", "ProblemIndex"], how="left", validate="many_to_one")
    for name in ["Feasible Task Count", "Total Task Count", "Optimum", "Model Run Time"]:
        if not np.isfinite(data[name]).all():
            raise ValueError(f"Invalid values: {name}")
    if not ((data["Feasible Task Count"] >= 0) &
            (data["Feasible Task Count"] <= data["Total Task Count"]) &
            (data["Total Task Count"] > 0)).all():
        raise ValueError("Invalid task counts")
    for col in ["Feasible Task Count", "Total Task Count"]:
        if not np.equal(data[col], np.floor(data[col])).all():
            raise ValueError("Noninteger task counts")
    data["FeasibleTasks"] = data["Feasible Task Count"].astype(int)
    data["InfeasibleTasks"] = (data["Total Task Count"] - data.FeasibleTasks).astype(int)
    data["Coverage"] = data.FeasibleTasks / data["Total Task Count"]
    data["FullyFeasible"] = data.InfeasibleTasks.eq(0).astype(int)
    complete = data.FullyFeasible.eq(1)
    if not (np.isfinite(data.loc[complete, "Makespan"]) &
            data.loc[complete, "Makespan"].between(0, data.loc[complete, "Max Makespan"])).all():
        raise ValueError("Complete starts missing a valid makespan")
    rounded = np.round(data.Makespan)
    data["InitialObjective"] = np.where(complete, np.maximum(rounded, data.Optimum), np.nan)
    data["InitialGap"] = 100 * (data.InitialObjective - data.Optimum) / data.InitialObjective
    data["InitialOptimal"] = (complete & (data.InitialObjective - data.Optimum).abs().le(TOL)).astype(int)
    data["Problem"] = data.Scale + "::" + data.ProblemIndex.astype(str)
    data["ProblemSeed"] = data.Problem + "::" + data.Seed.astype(str)
    data["IsGNN"] = data.Method.ne("EDF").astype(int)
    data["TrainingRun"] = np.where(data.IsGNN.eq(1), data["Wandb Hash"].astype(str) + f"::{CHECKPOINT}", "not_trained")
    data["Cell"] = data.Scale + "::" + data.Method
    data["SourceSeed"] = data.Seed
    data["SourceProblemIndex"] = data.ProblemIndex

    # EDF's initial schedule is deterministic; validate before removing repeated starts.
    edf = data[data.Method.eq("EDF")]
    edf_fields = ["FeasibleTasks", "InfeasibleTasks", "Pre-Warmstart Schedule", "Makespan"]
    if edf.groupby("Problem")[edf_fields].nunique(dropna=False).gt(1).any().any():
        raise ValueError("EDF initial solution varies across seeds; cannot deduplicate")
    first_seed = edf.groupby("Problem")["Seed"].transform("min")
    first_edf_seed = edf.loc[edf["Seed"].eq(first_seed)]
    quality = pd.concat([data[data.IsGNN.eq(1)], first_edf_seed], ignore_index=True)
    quality_columns = ["Scale", "Method", "Seed", "Problem", "ProblemSeed", "TrainingRun", "IsGNN", "Cell",
                       "FullyFeasible", "FeasibleTasks", "InfeasibleTasks", "Coverage", "InitialOptimal", "InitialGap"]
    quality[quality_columns].to_csv(out / "quality.csv", index=False)
    summary = data.groupby(["Scale", "Method"]).agg(
        Evaluations=("Method", "size"), CompleteStarts=("FullyFeasible", "sum"),
        CompletePercent=("FullyFeasible", lambda x: 100*x.mean()),
        MeanCoveragePercent=("Coverage", lambda x: 100*x.mean()),
        InitialOptimalStarts=("InitialOptimal", "sum"), MeanCompleteGap=("InitialGap", "mean"))
    summary.to_csv(out / "quality_summary.csv")
    data.groupby(["Scale", "Method", "Seed"]).agg(
        CompleteStarts=("FullyFeasible", "sum"), MeanCoveragePercent=("Coverage", lambda x: 100*x.mean()),
        ZeroCoverageStarts=("Coverage", lambda x: int(x.eq(0).sum()))).to_csv(out / "quality_by_seed.csv")
    data.loc[complete, KEY + ["Method", "Makespan", "Optimum", "InitialObjective", "InitialGap", "InitialOptimal"]].to_csv(out / "initial_objective_audit.csv", index=False)

    coverage_records, datasets, descriptives, paired_audit = [], [], [], []
    for other in PAIRS:
        ws = data[data.Method.eq("WS")].set_index(KEY)
        comparator = data[data.Method.eq(other)].set_index(KEY)
        if not ws.index.equals(comparator.index):
            if set(ws.index) != set(comparator.index):
                raise ValueError(f"Unbalanced WS/{other} pairs")
            comparator = comparator.reindex(ws.index)
        for scale, budget in FOLLOWUP_BUDGETS.items():
            a, b = ws.loc[scale], comparator.loc[scale]
            joint = a.FullyFeasible.eq(1) & b.FullyFeasible.eq(1)
            full_keys = list(a.index[joint])
            if not full_keys:
                for cohort in ["all_feasible", "nonoptimal", "exact_nonoptimal"]:
                    coverage_records.append(dict(Comparison=other, Scale=scale, Cohort=cohort, Pairs=0, Seeds=0, Horizon=np.nan, Inferential=False))
                continue
            available = pd.concat([a.loc[full_keys, "Warm-Start Max Time Limit"], b.loc[full_keys, "Warm-Start Max Time Limit"]])
            if not np.isfinite(available).all() or (available <= 0).any():
                raise ValueError(f"No common positive solver budget: {other}/{scale}")
            horizon = min(budget, float(available.min()))
            nonoptimal = joint & a.InitialOptimal.eq(0) & b.InitialOptimal.eq(0)
            exact = nonoptimal & (a.InitialObjective - b.InitialObjective).abs().le(TOL)
            for cohort, mask in [("all_feasible", joint), ("nonoptimal", nonoptimal), ("exact_nonoptimal", exact)]:
                keys = list(a.index[mask])
                nseeds = len(set(seed for seed, problem in keys))
                coverage_records.append(dict(Comparison=other, Scale=scale, Cohort=cohort, Pairs=len(keys), Seeds=nseeds, Horizon=horizon, Inferential=len(keys)>=10 and nseeds>=2))
                for seed, problem in keys:
                    for method, block in [("WS", a), (other, b)]:
                        row = block.loc[(seed, problem)].copy()
                        if row.SourceSeed != seed or row.SourceProblemIndex != problem:
                            raise ValueError("Pair identifiers do not match the source evaluation")
                        # Original dataframe columns, including the actual trace, remain available.
                        elapsed, reached = search_hit(row, horizon)
                        record = {name: row[name] for name in ["Problem", "ProblemSeed", "TrainingRun", "IsGNN", "Cell", "InitialGap", "InitialOptimal"]}
                        record.update(Scale=scale, Method=method, Seed=seed, Comparison=other, Cohort=cohort,
                                      Horizon=horizon, SearchTime=elapsed, SearchFraction=elapsed/horizon, Reached=reached)
                        datasets.append(record)
    coverage = pd.DataFrame(coverage_records)
    coverage.to_csv(out / "pair_coverage.csv", index=False)
    search = pd.DataFrame(datasets)
    if not search.SearchFraction.between(0, 1).all():
        raise ValueError("Search outcome outside its cap")
    regression_configs = []
    for (other, cohort), part in search.groupby(["Comparison", "Cohort"], sort=False):
        adjusted = cohort != "exact_nonoptimal"
        # Paired difference models avoid a common residual variance across scales.
        # Every subset and leave-one-seed-out input is prepared here, before R.
        for scale, group in part.groupby("Scale"):
            a = group[group.Method.eq("WS")].set_index("ProblemSeed")
            b = group[group.Method.eq(other)].set_index("ProblemSeed").reindex(a.index)
            paired = a[["Problem", "Seed", "Horizon"]].copy()
            paired["Difference"] = a.SearchFraction - b.SearchFraction
            paired["GapDifference"] = a.InitialGap - b.InitialGap
            if len(paired) < 10 or paired.Seed.nunique() < 2:
                continue
            covariates = []
            if adjusted:
                work = group.copy()
                basis = np.asarray(dmatrix("cr(g, df=3, constraints='center') - 1", {"g": work.InitialGap}, return_type="dataframe"))
                for j in range(3):
                    work[f"B{j}"] = basis[:,j]
                x = work[work.Method.eq("WS")].set_index("ProblemSeed")
                y = work[work.Method.eq(other)].set_index("ProblemSeed").reindex(x.index)
                paired["OptimalDifference"] = a.InitialOptimal - b.InitialOptimal
                candidates = ["OptimalDifference"]
                for j in range(3):
                    name = f"GapDifference{j+1}"
                    paired[name] = x[f"B{j}"] - y[f"B{j}"]
                    candidates.append(name)
                matrix = np.ones((len(paired),1))
                for name in candidates:
                    proposal = np.column_stack([matrix, paired[name].to_numpy()])
                    if np.linalg.matrix_rank(proposal) == proposal.shape[1]:
                        covariates.append(name)
                        matrix = proposal
            basename = f"paired_{other}_{cohort}_{scale}"
            paired.to_csv(out / f"{basename}.csv", index=False)
            for omit in SEEDS:
                paired[paired.Seed.ne(omit)].to_csv(out / f"{basename}_omit_{omit}.csv", index=False)
            loo_seeds = [int(s) for s in sorted(paired.Seed.unique()) if paired[paired.Seed.ne(s)].Seed.nunique() >= 2]
            repeated_problem = paired.Problem.nunique() < len(paired) and all(
                paired[paired.Seed.ne(omit)].Problem.nunique() < len(paired[paired.Seed.ne(omit)]) for omit in loo_seeds)
            random_terms = "(1 | Seed)" + (" + (1 | Problem)" if repeated_problem else "")
            for adjustment in (["unadjusted", "quality_adjusted"] if adjusted else ["unadjusted"]):
                model_terms = covariates if adjustment == "quality_adjusted" else []
                regression_configs.append(dict(Comparison=other,Cohort=cohort,Scale=scale,Adjustment=adjustment,
                    File=f"{basename}.csv",Formula=paired_formula(model_terms, random_terms), Pairs=len(paired),
                    Horizon=float(paired.Horizon.iloc[0]),Seeds=paired.Seed.nunique(),
                    LOOSeeds=",".join(map(str,loo_seeds)) or "none"))
        for (scale, method), group in part.groupby(["Scale", "Method"]):
            descriptives.append(dict(Comparison=other, Cohort=cohort, Scale=scale, Method=method,
                                     Runs=len(group), MeanSearchTime=group.SearchTime.mean(), MedianSearchTime=group.SearchTime.median(),
                                     Attainment=group.Reached.mean(), MeanInitialGap=group.InitialGap.mean(), Horizon=group.Horizon.iloc[0]))
        pivot = part.pivot(index=["Scale", "ProblemSeed"], columns="Method", values=["SearchTime", "InitialGap"])
        for scale, group in pivot.groupby(level=0):
            dt = group.SearchTime.WS - group.SearchTime[other]
            dq = group.InitialGap.WS - group.InitialGap[other]
            paired_audit.append(dict(Comparison=other,Cohort=cohort,Scale=scale,Pairs=len(group),MeanPairedTimeDifference=dt.mean(),
                                     WSStartsBetter=int((dq < -TOL).sum()),WSStartsWorse=int((dq > TOL).sum()),
                                     WSStartsEqual=int((dq.abs() <= TOL).sum()),WSFasterWithNoBetterGap=int(((dq >= -TOL)&(dt < -TOL)).sum())))
    pd.DataFrame(regression_configs).to_csv(out / "paired_regressions.csv", index=False)
    pd.DataFrame(descriptives).to_csv(out / "search_summary.csv", index=False)
    pd.DataFrame(paired_audit).to_csv(out / "paired_audit.csv", index=False)
    planned = []
    for scale in FOLLOWUP_BUDGETS:
        for comparator in PAIRS:
            planned.append({"Scale": scale, "Comparison": comparator,
                            "FirstCell": f"{scale}::WS", "SecondCell": f"{scale}::{comparator}"})
    pd.DataFrame(planned).to_csv(out / "quality_pairs.csv", index=False)
    print(f"Prepared {len(data)} evaluations and {len(quality)} distinct quality records.")
