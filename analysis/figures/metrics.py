"""Pure calculations on evaluation rows and seed curves; no file access."""

import numpy as np
import pandas as pd

from .config import ATOL


def parse_trace(value):
    """Read recorded time:value pairs, tolerating missing/malformed tokens."""
    if pd.isna(value):
        return []
    points = []
    for token in str(value).split("_"):
        try:
            time, objective = map(float, token.split(":", 1))
        except (ValueError, TypeError):
            continue
        if np.isfinite(time):
            points.append((time, objective))
    return sorted(points, key=lambda point: point[0])


def is_diving(row):
    """Identify restricted solves that cannot certify full-problem optima."""
    return (
        row["Model Name"] == "neural_diving"
        or row["Configuration"].startswith("dive_")
        or str(row["Model Name"]).startswith("dive_")
    )


def valid_primal_points(row):
    """Return finite recorded incumbents within a problem's upper bound."""
    upper = float(row["Max Makespan"])
    return [
        (t, v)
        for t, v in parse_trace(row["Primal Data"])
        if t >= 0 and np.isfinite(v) and 0 <= v <= upper
    ]


def numeric(value):
    """Convert a finite numeric value; represent missing/invalid values as NaN."""
    try:
        result = float(value)
        return result if np.isfinite(result) else np.nan
    except (ValueError, TypeError):
        return np.nan


def overhead_time(row):
    """Legacy inputs have no overhead; measured inputs require a valid value."""
    value = numeric(row.get("Overhead Time", 0.0))
    if not np.isfinite(value) or value < 0:
        raise ValueError("Overhead Time must be finite and nonnegative when supplied.")
    return value


def solver_start_time(row):
    return float(row["Model Run Time"]) + overhead_time(row)


def recorded_primal_events(row):
    """Initial schedule at generation end, then overhead-shifted solver events."""
    policy = float(row["Model Run Time"])
    solver_start = solver_start_time(row)
    events = [(solver_start + t, value) for t, value in parse_trace(row["Primal Data"]) if t >= 0]
    # Preserve the legacy convention for snapshots without an overhead column.
    total = numeric(row.get("Total Task Count"))
    if ("Overhead Time" in row and total > 0
            and numeric(row.get("Feasible Task Count")) == total):
        initial = numeric(row.get("Makespan"))
        if not np.isfinite(initial):
            raise ValueError("A fully feasible initial schedule requires a finite makespan.")
        # Use the established rounded initial objective and certified-reference floor.
        initial = float(np.rint(initial))
        optimum = numeric(row.get("Optimal Makespan", row.get("Optimum")))
        if np.isfinite(optimum):
            initial = max(initial, optimum)
        if not 0 < initial <= float(row["Max Makespan"]) + ATOL:
            raise ValueError("Initial schedule objective is outside the reference bounds.")
        events.append((policy, initial))
    return sorted(events)


def feasible_primal_events(row, budget):
    """Actual full-problem incumbents within budget, excluding the upper proxy."""
    events = recorded_primal_events(row)
    events.append((solver_start_time(row) + float(row["Warm-Start Model Run Time"]),
                   numeric(row.get("Post Warm-Start Makespan"))))
    upper = float(row["Max Makespan"])
    return [(time, value) for time, value in events
            if 0 <= time <= budget and np.isfinite(value) and 0 <= value <= upper]


def incumbent_trajectory(row):
    """One end-to-end incumbent curve for plots, attainment, and all integrals."""
    events = recorded_primal_events(row)
    final = numeric(row.get("Post Warm-Start Makespan"))
    if np.isfinite(final):
        events.append(
            (solver_start_time(row) + float(row["Warm-Start Model Run Time"]), final)
        )
    upper = float(row["Max Makespan"])
    optimum = numeric(row.get("Optimal Makespan"))
    budget = numeric(row.get("Evaluation Budget (s)", row.get("Warm-Start Max Time Limit")))
    if not np.isfinite(budget):
        budget = np.inf
    if np.isfinite(optimum) and upper < optimum - ATOL:
        raise ValueError("Initial upper bound is below the reference optimum.")
    times, values = [0.0], [max(upper, optimum) if np.isfinite(optimum) else upper]
    for time, value in sorted(events):
        if not (0 <= time <= budget and np.isfinite(value) and 0 <= value <= upper):
            continue
        if np.isfinite(optimum):
            if value < optimum - ATOL:
                raise ValueError(
                    "Recorded incumbent is below the reference optimum; verify reference extraction."
                )
            value = max(value, optimum)
        if value < values[-1]:
            times.append(time)
            values.append(value)
    return np.asarray(times), np.asarray(values)


def calculate_run(row):
    """Derive attainment, gaps, and their exact time integral from one curve."""
    budget, upper, optimum = map(float, (row["Budget"], row["Max Makespan"], row["Optimum"]))
    generation, solver_time = map(float, (row["Model Run Time"], row["Warm-Start Model Run Time"]))
    has_feasible = bool(feasible_primal_events(row, budget))
    if not np.isfinite(optimum) and has_feasible:
        raise ValueError("A feasible incumbent requires a certified reference optimum.")
    assert budget > 0 and (not np.isfinite(optimum) or (upper >= optimum - ATOL and optimum > 0))
    assert np.isfinite(generation) and generation >= 0
    assert np.isfinite(solver_time) and solver_time >= 0
    curve_row = {**row, "Evaluation Budget (s)": budget, "Optimal Makespan": optimum}
    times, incumbents = incumbent_trajectory(curve_row)
    hits = [time for time, value in zip(times, incumbents) if abs(value - optimum) <= ATOL]
    if not has_feasible:
        hits = []
    first_hit = min(hits, default=np.inf)
    gaps = 100 * np.maximum(incumbents - optimum, 0) / incumbents
    if not has_feasible:
        gaps = np.full_like(incumbents, 100.0)
    average_gap = float(np.dot(np.diff(np.r_[times, budget]), gaps) / budget)
    verification = row["Time Taken to Verify Optimality"]
    # Retain this historical audit column in CSV exports for continuity. It is
    # never used for attainment or any plotted curve.
    legacy = min(
        float(row["Warm-Start Max Time Limit"]),
        generation + overhead_time(row) + solver_time - (float(verification) if pd.notna(verification) else 0.0),
    )
    return dict(
        HitTime=first_hit,
        Reached=bool(hits),
        HasFeasibleIncumbent=has_feasible,
        CappedTime=min(first_hit, budget),
        NormalizedPrimalIntegral=average_gap,
        LegacyTimeBeforeVerification=legacy,
        EventTimes=times,
        GapValues=gaps,
    )


def empirical_cdf(values, grid):
    """Infinity denotes failure. The denominator always includes every run."""
    values = np.asarray(values, dtype=float)
    assert len(values) and not np.isnan(values).any()
    return 100 * np.searchsorted(np.sort(values), grid, side="right") / len(values)


def summarize_curves(curves, mode):
    """Summarize observed seed curves pointwise; bands describe seed variation."""
    if mode == "mean_std":
        center = curves.mean(axis=0)
        spread = curves.std(axis=0, ddof=0)
        return center, center - spread, center + spread
    if mode == "median_iqr":
        q1, center, q3 = np.quantile(curves, [0.25, 0.5, 0.75], axis=0)
        return center, q1, q3
    raise ValueError(f"Unknown summary mode: {mode}")
