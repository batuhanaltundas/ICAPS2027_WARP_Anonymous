"""CP-SAT counterpart of ``milp_solver.get_constraints``, with optional hints.

This module deliberately has no Gurobi dependency. Assignment, sequencing,
integer time, travel, wait and capacity constraints follow the MILP outline.
"""

import heapq
import math
import time
from decimal import Decimal
from functools import reduce
from numbers import Integral

from ortools.sat.python import cp_model


def _dependencies(env, task_id):
    dependencies = env.wait_time_constraints.get(task_id, [])
    return {
        item['prerequisite'] if isinstance(item, dict) else item[0]:
        item['wait_time'] if isinstance(item, dict) else item[1]
        for item in dependencies
    }


def _integer_coefficients(values):
    """Scale finite decimal coefficients exactly, then reduce their gcd."""
    decimals = [Decimal(str(value)) for value in values]
    if any(not value.is_finite() for value in decimals):
        raise ValueError('CP capacity coefficients must be finite')
    places = max([0] + [-value.as_tuple().exponent for value in decimals])
    # as_integer_ratio avoids Decimal context rounding for long coefficients.
    scale = 10 ** places
    integers = [value.as_integer_ratio()[0] *
                (scale // value.as_integer_ratio()[1]) for value in decimals]
    divisor = reduce(math.gcd, integers, 0) or 1
    coefficients = [value // divisor for value in integers]
    if any(abs(value) > cp_model.INT_MAX for value in coefficients):
        raise ValueError('Invalid CP-SAT model: capacity coefficient exceeds signed 64-bit range')
    return coefficients


def _relaxed_lower_bound(model, expression, lower, big_m, literals, minimum):
    """Encode expression >= lower - M * sum(1-literal), without float loss.

    The usual inactive constraints are redundant and can be reified directly.
    An element table preserves the MILP even when an inactive big-M constraint
    can still bind, including when M is fractional.
    """
    bounds = [math.ceil(lower - big_m * count)
              for count in range(len(literals) + 1)]
    if all(bound <= minimum for bound in bounds[1:]):
        model.add(expression >= bounds[0]).only_enforce_if(literals)
    elif float(big_m).is_integer():
        model.add(expression >= bounds[0] - int(big_m) *
                  (len(literals) - sum(literals)))
    else:
        inactive = model.new_int_var(0, len(literals), '')
        model.add(inactive == len(literals) - sum(literals))
        rhs = model.new_int_var(min(bounds), max(bounds), '')
        model.add_element(inactive, bounds, rhs)
        model.add(expression >= rhs)


def get_constraints(env, verbose=False):
    """Build the same makespan problem as milp_solver.get_constraints.

    Keep its 1-based agent/task variables and dummy task zero. Unused tardiness
    and capacity-flow auxiliaries are omitted: the MILP's effective capacity
    constraint is the total assigned cost per agent.
    """
    model = cp_model.CpModel()
    big_m = env.deadline * 5
    if not math.isfinite(big_m) or big_m <= 0:
        raise ValueError('CP requires a positive finite environment deadline')
    horizon = max([0] + [math.floor(task.end_time) for task in env.tasks])
    agents = range(1, env.num_agents + 1)
    tasks = range(1, env.num_tasks + 1)
    all_tasks = range(env.num_tasks + 1)

    # Assignment, sequencing and temporal variables, as in the MILP.
    assignment = {(a, j): model.new_bool_var(f'A{a:03d}{j:03d}')
                  for a in agents for j in all_tasks}
    order = {(j, k): model.new_bool_var(f'X{j:03d}{k:03d}')
             for j in all_tasks for k in all_tasks}
    starts = {j: model.new_int_var(0, horizon, f's{j:03d}') for j in all_tasks}
    finishes = {j: model.new_int_var(0, horizon, f'f{j:03d}') for j in all_tasks}
    makespan = model.new_int_var(0, horizon, 'mk')
    # Zero is without loss of generality for the nonnegative dummy times.
    model.add(starts[0] == 0)
    model.add(finishes[0] == 0)

    # Unique assignment and exactly one ordering for tasks sharing an agent.
    for j in tasks:
        model.add(sum(assignment[a, j] for a in agents) == 1)
        for k in range(j + 1, env.num_tasks + 1):
            pair_order = order[j, k] + order[k, j]
            for a in agents:
                both = [assignment[a, j], assignment[a, k]]
                _relaxed_lower_bound(model, pair_order, 1, big_m, both, 0)
                _relaxed_lower_bound(model, -pair_order, -1, big_m, both, -2)

    # Integer task windows and makespan envelope.
    for k in tasks:
        task = env.tasks[k - 1]
        model.add(starts[k] >= math.ceil(task.start_time))
        model.add(finishes[k] <= math.floor(task.end_time))
        model.add(finishes[k] <= makespan)

    # Dummy start node, agent-specific travel and processing durations.
    for j in all_tasks:
        model.add(order[j, 0] == 0)
        if j:
            model.add(order[0, j] == 1)
    for a in agents:
        model.add(assignment[a, 0] == 1)
        for k in tasks:
            _relaxed_lower_bound(
                model, finishes[k] - starts[k], env._get_duration(a - 1, k - 1),
                big_m, [assignment[a, k]], -horizon,
            )
        for j in all_tasks:
            for k in tasks:
                if j == k:
                    continue
                travel = (env._get_agent_task_travel_time(a - 1, k - 1) if j == 0
                          else env._get_task_task_travel_time(a - 1, j - 1, k - 1))
                _relaxed_lower_bound(
                    model, starts[k] - finishes[j], travel, big_m,
                    [assignment[a, j], assignment[a, k], order[j, k]], -horizon,
                )

        # Cap_Assign in the MILP: total cost must fit the agent's capacity.
        coefficients = _integer_coefficients(
            [env._get_cost(a - 1, j - 1) for j in tasks] +
            [env.agents[a - 1].max_capacity]
        )
        model.add(sum(coefficients[j - 1] * assignment[a, j] for j in tasks)
                  <= coefficients[-1])

    # Cross-agent prerequisite waits (both tuple and dictionary forms).
    for j in tasks:
        for prerequisite, wait in _dependencies(env, j - 1).items():
            if prerequisite != j - 1:
                model.add(starts[j] - finishes[prerequisite + 1] >= math.ceil(wait))

    return model, makespan, assignment, order, starts, finishes


class _SearchHistory(cp_model.CpSolverSolutionCallback):
    def __init__(self):
        super().__init__()
        self.start = None
        self.primal = []
        self.dual = []
        self.solution_count = 0

    def record_primal(self, value, elapsed):
        if math.isfinite(value) and (not self.primal or value < self.primal[-1][1]):
            self.primal.append((elapsed, value))

    def record_bound(self, value):
        self.record_dual(value, time.perf_counter() - self.start)

    def record_dual(self, value, elapsed):
        if math.isfinite(value) and (not self.dual or value > self.dual[-1][1]):
            self.dual.append((elapsed, value))

    def on_solution_callback(self):
        self.solution_count += 1
        elapsed = time.perf_counter() - self.start
        self.record_primal(self.objective_value, elapsed)
        self.record_dual(self.best_objective_bound, elapsed)


def _extract_schedule(env, solver, assignment, order, starts):
    """Topologically merge agent orders and prerequisites, with stable ties."""
    assigned = {j: next(a - 1 for a in range(1, env.num_agents + 1)
                        if solver.value(assignment[a, j]))
                for j in range(1, env.num_tasks + 1)}
    following = {j: set() for j in assigned}
    indegrees = {j: 0 for j in assigned}
    for j in assigned:
        for prerequisite in _dependencies(env, j - 1):
            if prerequisite != j - 1:
                following[prerequisite + 1].add(j)
        for k in assigned:
            if j != k and assigned[j] == assigned[k] and solver.value(order[j, k]):
                following[j].add(k)
    for successors in following.values():
        for k in successors:
            indegrees[k] += 1
    ready = [(solver.value(starts[j]), j) for j, count in indegrees.items() if not count]
    heapq.heapify(ready)
    schedule = []
    while ready:
        _, j = heapq.heappop(ready)
        schedule.append((j - 1, assigned[j]))
        for k in following[j]:
            indegrees[k] -= 1
            if not indegrees[k]:
                heapq.heappush(ready, (solver.value(starts[k]), k))
    if len(schedule) != env.num_tasks:
        raise ValueError('CP incumbent contains cyclic task ordering; cannot serialize schedule')
    return schedule


def _primal_integrals(primal, upper_bound, budget):
    """Integrate the incumbent step function; no incumbent gives zero reward."""
    current, previous, area = upper_bound, 0.0, 0.0
    for elapsed, value in primal:
        elapsed = min(budget, max(previous, elapsed))
        area += (elapsed - previous) * max(0.0, upper_bound - current)
        current = min(current, value)
        previous = elapsed
    area += (budget - previous) * max(0.0, upper_bound - current)
    maximum_area = upper_bound * budget
    return (1000 * area / maximum_area if maximum_area > 0 else 0.0,
            area, maximum_area)


def _validate_hint_schedule(env, schedule):
    """Materialize zero-based task/agent pairs without silently dropping errors."""
    if schedule is None:
        return []
    try:
        schedule = list(schedule)
    except TypeError as error:
        raise ValueError('CP hint_schedule must contain task/agent pairs') from error
    seen = set()
    validated = []
    for action in schedule:
        try:
            task, agent = action
        except (TypeError, ValueError) as error:
            raise ValueError('CP hint_schedule must contain task/agent pairs') from error
        if any(isinstance(value, bool) or not isinstance(value, Integral)
               for value in (task, agent)):
            raise ValueError('CP hint task and agent indices must be integers')
        if not (0 <= task < env.num_tasks and 0 <= agent < env.num_agents):
            raise ValueError('CP hint task or agent index is out of range')
        if task in seen:
            raise ValueError(f'Duplicate task in CP hint_schedule: {task}')
        seen.add(task)
        validated.append((int(task), int(agent)))
    return validated


def _add_schedule_hints(model, assignment, order, schedule):
    """Use the same positive assignment/order hints as warmstart_MILP."""
    previous = {}
    for task, agent in schedule:
        model.add_hint(assignment[agent + 1, task + 1], 1)
        model.add_hint(order[0, task + 1], 1)
        for predecessor in previous.get(agent, []):
            model.add_hint(order[predecessor + 1, task + 1], 1)
        previous.setdefault(agent, []).append(task)


def solve_with_CP(env, verbose=False, time_limit=None, seed=10, *,
                  hint_schedule=None):
    """Minimize makespan, optionally using a partial schedule of soft hints.

    Return (feasible, CP status, objective, schedule, search duration, info).
    Model construction is outside the search budget, as in solve_with_MILP.
    With no hints, use the original cold search. Nonempty hints use CP-SAT's
    default hint search with repair disabled; they never fix variables or
    restrict feasibility. No Gurobi routines are used.
    """
    if time_limit is not None and (not math.isfinite(time_limit) or time_limit < 0):
        raise ValueError('CP time_limit must be finite and nonnegative, or None')
    schedule_hints = _validate_hint_schedule(env, hint_schedule)
    model, makespan, assignment, order, starts, _ = get_constraints(env, verbose)
    model.minimize(makespan)
    _add_schedule_hints(model, assignment, order, schedule_hints)
    validation_error = model.validate()
    if validation_error:
        raise ValueError(f'Invalid CP-SAT model: {validation_error}')
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = seed
    solver.parameters.log_search_progress = verbose
    if schedule_hints:
        solver.parameters.repair_hint = False
        solver.parameters.fix_variables_to_their_hinted_value = False
    if time_limit is not None:
        solver.parameters.max_time_in_seconds = float(time_limit)
    history = _SearchHistory()
    solver.best_bound_callback = history.record_bound
    history.start = time.perf_counter()
    status = solver.solve(model, history)
    duration = time.perf_counter() - history.start
    if status == cp_model.MODEL_INVALID:
        raise ValueError(f'Invalid CP-SAT model: {solver.solution_info()}')
    feasible = status in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    objective = solver.objective_value if feasible else None
    bound = solver.best_objective_bound if status != cp_model.INFEASIBLE else None
    if feasible:
        history.record_primal(objective, duration)
    if bound is not None:
        history.record_dual(bound, duration)
    gap = None
    if feasible and bound is not None:
        gap = (max(0.0, objective - bound) / abs(objective) if objective
               else (0.0 if bound == objective else math.inf))
    found_time = history.primal[-1][0] if history.primal else None
    reward, area, maximum_area = _primal_integrals(
        history.primal, env.deadline, time_limit if time_limit is not None else duration,
    )
    info = {
        'status_name': solver.status_name(status),
        'sol_time': duration,
        'timelimit_hit': time_limit is not None and status in (cp_model.FEASIBLE, cp_model.UNKNOWN),
        'optimal_found_t': found_time,
        'verification_time': (max(0.0, duration - found_time)
                              if status == cp_model.OPTIMAL and found_time is not None else None),
        'ObjVal': objective,
        'ObjBound': bound,
        'MIPGap': gap,
        'SolCount': max(1, history.solution_count) if feasible else 0,
        'NumBranches': solver.num_branches,
        'NumConflicts': solver.num_conflicts,
        'PrimalData': history.primal,
        'DualData': history.dual,
        'PrimalIntegralReward': reward,
        'PrimalIntegralReward_NonNormalized': area,
        'PrimalIntegralUpperBound': maximum_area,
    }
    schedule = _extract_schedule(env, solver, assignment, order, starts) if feasible else None
    return feasible, status, objective, schedule, duration, info
