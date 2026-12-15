# Metrics:
import math
import numpy as np
import pandas as pd


# ============================================================
# Trace parsing / preprocessing
# ============================================================

def parse_solver_trace(trace):
    """
    Parse a trace of the form:

        time1:value1_time2:value2_time3:value3

    Example:
        "0.0065:1149.0_0.498:1096.0_29.95:1096.0"

    Returns
    -------
    list[tuple[float, float]]
        Sorted list of (time, value).
    """
    if trace is None or pd.isna(trace):
        return []

    trace = str(trace).strip()

    if not trace:
        return []

    points = []

    for item in trace.split("_"):
        item = item.strip()

        if not item or ":" not in item:
            continue

        try:
            time_str, value_str = item.split(":", 1)
            t = float(time_str)
            value = float(value_str)

            if math.isfinite(t):
                points.append((t, value))

        except (ValueError, TypeError):
            continue

    return sorted(points, key=lambda x: x[0])


def preprocess_primal_trace(
    trace,
    upper_bound,
    lower_bound,
    time_budget,
):
    """
    Clean the primal/incumbent trajectory.

    Rules
    -----
    1. Only finite primal values are accepted.
    2. Values < 0 are ignored.
    3. Values > upper_bound are ignored.
       In your data these correspond to incomplete schedules.
    4. Only cumulative improvements are retained.
    5. Events after the time budget are ignored.

    The returned trace does NOT explicitly contain the initial
    reference value at t=0. Integration functions initialize
    P(0) = upper_bound.
    """
    raw = parse_solver_trace(trace)

    cleaned = []
    best_primal = float(upper_bound)

    for t, value in raw:

        if t < 0 or t > time_budget:
            continue

        if not math.isfinite(value):
            continue

        if value < lower_bound:
            continue

        if value > upper_bound:
            # Incomplete schedule / invalid incumbent
            continue

        # Only record an actual incumbent improvement.
        if value < best_primal:
            best_primal = value
            cleaned.append((t, best_primal))

    return cleaned


def preprocess_dual_trace(
    trace,
    lower_bound,
    time_budget,
    invalid_dual_threshold=-1e90,
):
    """
    Clean the dual/lower-bound trajectory.

    Rules
    -----
    1. -1e100 / -inf / NaN are treated as "no solver bound".
    2. Analytical lower bound L is always known.
    3. Dual trajectory is cumulative maximum.
    4. Events after time budget are ignored.

    Therefore:

        D(t) = max(L, best solver dual bound observed by t)
    """
    raw = parse_solver_trace(trace)

    cleaned = []
    best_dual = float(lower_bound)

    for t, value in raw:

        if t < 0 or t > time_budget:
            continue

        if not math.isfinite(value):
            continue

        # Gurobi-style "negative infinity" placeholder
        if value <= invalid_dual_threshold:
            continue

        value = max(value, lower_bound)

        if value > best_dual:
            best_dual = value
            cleaned.append((t, best_dual))

    return cleaned


# ============================================================
# Generic step-function integration
# ============================================================

def _integrate_trajectories(
    primal_events,
    dual_events,
    upper_bound,
    lower_bound,
    time_budget,
):
    """
    Simultaneously integrate:

        incumbent improvement:
            ∫ [U - P(t)] dt

        primal-dual gap:
            ∫ [P(t) - D(t)] dt

    using exact stepwise integration.

    P(0) = upper_bound
    D(0) = lower_bound

    Returns
    -------
    improvement_area : float
        ∫ [U - P(t)] dt

    primal_dual_area : float
        ∫ [P(t) - D(t)] dt
    """
    T = float(time_budget)
    U = float(upper_bound)
    L = float(lower_bound)

    if T <= 0:
        raise ValueError("time_budget must be > 0.")

    if U <= L:
        raise ValueError(
            f"upper_bound must exceed lower_bound. Got U={U}, L={L}."
        )

    # --------------------------------------------------------
    # Combine all primal and dual events by timestamp
    # --------------------------------------------------------

    events = {}

    for t, value in primal_events:
        events.setdefault(t, {})["primal"] = value

    for t, value in dual_events:
        events.setdefault(t, {})["dual"] = value

    event_times = sorted(
        t for t in events
        if 0 <= t <= T
    )

    # --------------------------------------------------------
    # Initial evaluation envelope
    # --------------------------------------------------------

    current_primal = U
    current_dual = L
    current_time = 0.0

    improvement_area = 0.0
    primal_dual_area = 0.0

    # --------------------------------------------------------
    # Exact integration over constant-value intervals
    # --------------------------------------------------------

    for event_time in event_times:

        dt = event_time - current_time

        if dt > 0:

            # Area between known feasible reference and incumbent
            improvement_area += (
                U - current_primal
            ) * dt

            # Theoretical gap should be >= 0.
            # max() protects against small numerical inconsistencies.
            gap = max(
                current_primal - current_dual,
                0.0,
            )

            primal_dual_area += gap * dt

        # Event takes effect at event_time
        event = events[event_time]

        if "primal" in event:
            current_primal = min(
                current_primal,
                event["primal"],
            )

        if "dual" in event:
            current_dual = max(
                current_dual,
                event["dual"],
            )

        current_time = event_time

    # --------------------------------------------------------
    # Last interval -> time budget
    # --------------------------------------------------------

    if current_time < T:

        dt = T - current_time

        improvement_area += (
            U - current_primal
        ) * dt

        gap = max(
            current_primal - current_dual,
            0.0,
        )

        primal_dual_area += gap * dt

    return improvement_area, primal_dual_area


def _prepare_row_trajectories(
    row,
    # time_budget,
    primal_col="Primal Data",
    dual_col="Dual Data",
    upper_bound_col="Max Makespan",
    time_budget_col="Model Time Limit",
    lower_bound=0.0,
):
    """
    Shared preprocessing for all metrics.
    """
    U = float(row[upper_bound_col])
    L = float(lower_bound)
    T = float(row[time_budget_col])
    
    primal = preprocess_primal_trace(
        row[primal_col],
        upper_bound=U,
        lower_bound=L,
        time_budget=T,
    )

    dual = preprocess_dual_trace(
        row[dual_col],
        lower_bound=L,
        time_budget=T,
    )

    return primal, dual, U, L, T


# ============================================================
# 1. Normalized Incumbent Improvement
# ============================================================

def normalized_incumbent_improvement(
    row,
    primal_col="Primal Data",
    dual_col="Dual Data",
    upper_bound_col="Max Makespan",
    time_budget_column="Model Time Limit",
    lower_bound=0.0,
):
    """
    Normalized Incumbent Improvement (NII)

        NII = 1/(T * U) * ∫_0^T [U - P(t)] dt

    Interpretation
    --------------
    Time-averaged fractional improvement over the known feasible
    reference schedule.

    Larger is better.

        0.0 -> never improves over reference
        0.2 -> average incumbent improvement is 20% of U
               over the evaluation horizon

    IMPORTANT:
    This is NOT an optimality measure.
    U is a feasible reference, not the optimum.
    """
    primal, dual, U, L, T = _prepare_row_trajectories(
        row,
        primal_col,
        dual_col,
        upper_bound_col,
        time_budget_column,
        lower_bound,
    )

    improvement_area, _ = _integrate_trajectories(
        primal,
        dual,
        upper_bound=U,
        lower_bound=L,
        time_budget=T,
    )

    if U <= 0:
        return np.nan

    return improvement_area / (T * U)


# ============================================================
# 2. Primal-Dual Integral
# ============================================================

def primal_dual_integral(
    row,
    primal_col="Primal Data",
    dual_col="Dual Data",
    upper_bound_col="Max Makespan",
    time_budget_col="Model Time Limit",
    lower_bound=0.0,
):
    """
    Raw Primal-Dual Integral (PDI)

        PDI = ∫_0^T [P(t) - D(t)] dt

    Smaller is better.

    Units:
        makespan * time

    This version is intentionally NOT normalized.
    """
    primal, dual, U, L, T = _prepare_row_trajectories(
        row,
        primal_col,
        dual_col,
        upper_bound_col,
        time_budget_col,
        lower_bound,
    )

    _, pdi = _integrate_trajectories(
        primal,
        dual,
        upper_bound=U,
        lower_bound=L,
        time_budget=T,
    )

    return pdi


# ============================================================
# 3. Range-Normalized Primal-Dual Integral
# ============================================================

def range_normalized_pdi(
    row,
    primal_col="Primal Data",
    dual_col="Dual Data",
    upper_bound_col="Max Makespan",
    time_budget_column="Model Time Limit",
    lower_bound=0.0,
):
    """
    Range-Normalized Primal-Dual Integral (RN-PDI)

                     ∫ [P(t) - D(t)] dt
        RN-PDI = -------------------------
                       T * (U - L)

    Smaller is better.

    Typically approximately in [0, 1] when:
        L <= D(t) <= P(t) <= U.

    IMPORTANT:
    (U - L) is only the known mathematical/reference range.

    It must NOT be interpreted as an optimality range when the
    true optimum is unknown.
    """
    primal, dual, U, L, T = _prepare_row_trajectories(
        row,
        primal_col,
        dual_col,
        upper_bound_col,
        time_budget_column,
        lower_bound,
    )

    _, pdi = _integrate_trajectories(
        primal,
        dual,
        upper_bound=U,
        lower_bound=L,
        time_budget=T,
    )

    denominator = T * (U - L)

    if denominator <= 0:
        return np.nan

    return pdi / denominator

# ============================================================
# Area Over the Primal
# ============================================================

def area_over_primal(
    row,
    primal_col="Primal Data",
    dual_col="Dual Data",
    upper_bound_col="Max Makespan",
    time_budget_column="Model Time Limit",
    lower_bound=0.0,
):
    """
    Area Over the Primal (AOP)

        AOP = ∫_0^T [U - P(t)] dt

    Smaller is better.
    
    This metric is similar to Normalized Incumbent Improvement, but it is not normalized by T * U. It represents the total area between the upper bound and the primal trajectory over the time budget. This approach is useful as while there are no guarantees of finding optimal solutions, the upper bound deadline constraint is known and the area over the primal can be used to compare different solvers or configurations in terms of how quickly they improve upon the initial upper bound.

    Units:
        makespan * time
    """

    primal, dual, U, L, T = _prepare_row_trajectories(
        row,
        primal_col,
        dual_col,
        upper_bound_col,
        time_budget_column,
        lower_bound,
    )

    improvement_area, _ = _integrate_trajectories(
        primal,
        dual,
        upper_bound=U,
        lower_bound=L,
        time_budget=T,
    )
    return improvement_area


def get_last_time(row, time_budget_col="Model Time Limit"):
    """
    Get the last time point in the primal trace or the time budget, whichever is smaller.
    """
    time_budget = float(row[time_budget_col])
    primal_trace = parse_solver_trace(row["Primal Data"])
    
    if not primal_trace:
        return 0.0
    
    last_time = max(t for t, _ in primal_trace)
    
    return min(last_time, time_budget)