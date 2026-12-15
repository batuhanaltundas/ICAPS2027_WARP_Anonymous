"""Compare recorded pre-warm-start schedules and assignments."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from statistics import mean, median

from .settings import BUDGETS, CHECKPOINT, SEEDS, included_problem, input_name

SCALES = list(BUDGETS)
SEED_LABELS = {str(seed) for seed in SEEDS}
VARIANTS = ["ms", "ws"]
SOURCE_FIELDS = ["Model Name", "Configuration", "Seed", "Wandb Hash", "Checkpoint", "Problem Index",
                 "Feasible Task Count", "Total Task Count", "Makespan", "Pre-Warmstart Schedule"]


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def select_schedules(input_dir):
    selected = []
    for scale in BUDGETS:
        source = input_dir / input_name(scale)
        with source.open(newline="", encoding="utf-8-sig") as stream:
            for line, row in enumerate(csv.DictReader(stream), start=2):
                if (row["Model Name"] == "hgt_edge_resnet_v3"
                        and row["Configuration"] in VARIANTS
                        and row["Seed"] in SEED_LABELS
                        and included_problem(scale, row["Problem Index"])
                        and row["Checkpoint"] == str(CHECKPOINT)):
                    selected.append({"Scale": scale, "SourceFile": source.name,
                                     "SourceCSVRecord": line,
                                     **{field: row[field] for field in SOURCE_FIELDS}})
    return selected


def parse_schedule(row):
    text = row["Pre-Warmstart Schedule"].strip()
    if text in ("", "-", "nan"):
        raise ValueError(f"Missing schedule: {row['Scale']}/{row['Configuration']}/{row['Seed']}/{row['Problem Index']}")
    sequence = tuple(tuple(map(int, token.split("@"))) for token in text.split(";"))
    assignment = dict(sequence)
    total = int(row["Total Task Count"])
    agents = int(row["Scale"].split("_t")[0][1:])
    assert len(sequence) == len(assignment) == total, "Duplicate or missing tasks"
    assert set(assignment) == set(range(total)), "Unexpected task IDs"
    assert all(0 <= agent < agents for agent in assignment.values()), "Invalid agent ID"
    queues = defaultdict(list)
    for task, agent in sequence:
        queues[agent].append(task)
    feasible = int(row["Feasible Task Count"])
    assert 0 <= feasible <= total
    return {"sequence": sequence, "assignment": assignment,
            "agent_sequences": dict(queues), "total": total, "feasible": feasible,
            "full": feasible == total, "raw": row}


def compare(scale, kind, a_name, b_name, key, a, b):
    assert a["total"] == b["total"]
    total = a["total"]
    changed = [task for task in range(total) if a["assignment"][task] != b["assignment"][task]]
    ar, br = a["raw"], b["raw"]
    return {"Scale": scale, "ComparisonType": kind, "VariantA": a_name, "VariantB": b_name,
            "Seed": key[0], "ProblemIndex": key[1], "TotalTasks": total,
            "AssignmentSetEqual": a["assignment"] == b["assignment"],
            "PerAgentSequenceEqual": a["agent_sequences"] == b["agent_sequences"],
            "SerializedSequenceEqual": a["sequence"] == b["sequence"],
            "SameAssignmentTasks": total - len(changed), "DifferentAssignmentTasks": len(changed),
            "SameAssignmentTaskPct": 100 * (total - len(changed)) / total,
            "DifferentAssignmentTaskPct": 100 * len(changed) / total,
            "ChangedTaskIDs": ";".join(map(str, changed)),
            "ChangedAssignments_A_to_B": ";".join(f"{t}@{a['assignment'][t]}>{b['assignment'][t]}" for t in changed),
            "AFeasibleTasks": a["feasible"], "BFeasibleTasks": b["feasible"],
            "BothFullyFeasible": a["full"] and b["full"], "BothPartial": not a["full"] and not b["full"],
            "SameTrainingHash": ar["Wandb Hash"] == br["Wandb Hash"],
            "AMakespan": ar["Makespan"], "BMakespan": br["Makespan"],
            "ASourceCSVRecord": ar["SourceCSVRecord"], "BSourceCSVRecord": br["SourceCSVRecord"]}


def summarize(rows, scale, kind, a, b, cohort, seed="all"):
    n = len(rows)
    result = {"Scale": scale, "ComparisonType": kind, "VariantA": a, "VariantB": b,
              "Cohort": cohort, "Seed": seed, "Pairs": n,
              "Seeds": len({r["Seed"] for r in rows}),
              "Problems": len({(r["Scale"], r["ProblemIndex"]) for r in rows})}
    for column, label in [("AssignmentSetEqual", "AssignmentSet"),
                          ("PerAgentSequenceEqual", "PerAgentSequence"),
                          ("SerializedSequenceEqual", "SerializedSequence")]:
        equal = sum(r[column] for r in rows)
        result.update({f"{label}EqualPairs": equal, f"{label}DifferentPairs": n - equal,
                       f"{label}EqualPct": 100 * equal / n if n else "",
                       f"{label}DifferentPct": 100 * (n - equal) / n if n else ""})
    tasks = sum(r["TotalTasks"] for r in rows)
    same = sum(r["SameAssignmentTasks"] for r in rows)
    result.update({"TaskComparisons": tasks, "SameAssignmentTasks": same, "DifferentAssignmentTasks": tasks-same,
                   "TaskWeightedSameAssignmentPct": 100 * same / tasks if tasks else "",
                   "TaskWeightedDifferentAssignmentPct": 100 * (tasks-same) / tasks if tasks else "",
                   "MeanSameAssignmentTaskPct": mean(r["SameAssignmentTaskPct"] for r in rows) if n else "",
                   "MedianSameAssignmentTaskPct": median(r["SameAssignmentTaskPct"] for r in rows) if n else "",
                   "BothFullyFeasiblePairs": sum(r["BothFullyFeasible"] for r in rows),
                   "DifferentTrainingHashPairs": sum(not r["SameTrainingHash"] for r in rows)})
    return result


def analyze_schedules(input_dir, output):
    output.mkdir(exist_ok=True)
    selected = select_schedules(input_dir)
    runs = defaultdict(dict)
    for row in selected:
        key = (int(row["Seed"]), int(row["Problem Index"]))
        bucket = runs[(row["Scale"], row["Configuration"])]
        assert key not in bucket, "Duplicate experimental identity"
        bucket[key] = parse_schedule(row)
    details, coverage, summaries, seed_summaries = [], [], [], []
    kind, a, b = "between_generators_baseline", "ws", "ms"
    for scale in SCALES:
        aa, bb = runs[(scale, a)], runs[(scale, b)]
        shared = sorted(set(aa) & set(bb))
        coverage.append({"Scale": scale, "ComparisonType": kind, "VariantA": a, "VariantB": b,
                         "ARuns": len(aa), "BRuns": len(bb), "MatchedPairs": len(shared),
                         "AWithoutB": len(set(aa)-set(bb)), "BWithoutA": len(set(bb)-set(aa)),
                         "MatchedSeeds": len({key[0] for key in shared}),
                         "Status": "unavailable" if not shared else "complete" if len(shared) == 250 else "partial"})
        details.extend(compare(scale, kind, a, b, key, aa[key], bb[key]) for key in shared)
    for scale in SCALES + ["pooled_observed"]:
        group = details if scale == "pooled_observed" else [r for r in details if r["Scale"] == scale]
        cohorts = {"all_matched": group, "both_fully_feasible": [r for r in group if r["BothFullyFeasible"]]}
        for cohort, rows in cohorts.items():
            summaries.append(summarize(rows, scale, kind, a, b, cohort))
            for seed in SEEDS:
                seed_summaries.append(summarize([r for r in rows if r["Seed"] == seed], scale, kind, a, b, cohort, seed))
    for row in details:
        assert not row["SerializedSequenceEqual"] or row["PerAgentSequenceEqual"]
        assert not row["PerAgentSequenceEqual"] or row["AssignmentSetEqual"]
        assert row["AssignmentSetEqual"] == (row["DifferentAssignmentTasks"] == 0)
        assert row["SameAssignmentTasks"] + row["DifferentAssignmentTasks"] == row["TotalTasks"]
    for row in summaries:
        for metric in ["AssignmentSet", "PerAgentSequence", "SerializedSequence"]:
            assert row[f"{metric}EqualPairs"] + row[f"{metric}DifferentPairs"] == row["Pairs"]
    write_csv(output / "pair_details.csv", details)
    write_csv(output / "summary.csv", summaries)
    write_csv(output / "summary_by_seed.csv", seed_summaries)
    write_csv(output / "coverage.csv", coverage)
    checks = {"SelectedRuns": len(selected), "MatchedPairComparisons": len(details),
              "UniqueIdentities": True, "AllEncodedTasksPresentExactlyOnce": True,
              "AgentIDsWithinScale": True, "EqualityHierarchyAndComplements": True,
              "InputSnapshot": "../inputs"}
    (output / "validation.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
