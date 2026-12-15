"""Prefix selection for a pretrained scheduler's diving evaluation.

This module does not optimize a model or turn a partial MIP start into a dive.
The solver must apply the returned commitments as constraints or bounds.
"""

import math
from numbers import Real
from functools import wraps
import inspect
from numbers import Integral
from types import FunctionType


def select_schedule_prefix(schedule, fraction):
    """Return the first floor(len(schedule) * fraction) actions as a new list.

    Fraction zero selects nothing; fraction one selects the whole schedule.
    Take the prefix before dropping infeasible actions, without backfilling
    from the suffix. Fraction refers to schedule actions, not MILP variables.
    """
    if isinstance(fraction, bool) or not isinstance(fraction, Real):
        raise TypeError("fraction must be a real number in [0, 1]")
    if not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be finite and in [0, 1]")

    actions = list(schedule)
    return actions[:math.floor(len(actions) * fraction)]


def feasible_neural_dive_prefix(environment, schedule, fraction):
    """Replay the selected prefix through the existing feasibility helper.

    Deliberately omit step_penalties: penalties from the original trajectory
    do not certify the feasibility of the trajectory after actions are removed.
    The supplied helper replays and rebuilds a temporary environment as needed.
    """
    prefix = select_schedule_prefix(schedule, fraction)
    return environment.greedy_feasible_subsequence_from_schedule(prefix)



def _with_globals(function, replacements):
    """Bind a Python function to a private copy of its global namespace."""
    namespace = dict(function.__globals__)
    namespace.update(replacements)
    clone = FunctionType(
        function.__code__, namespace, function.__name__,
        function.__defaults__, function.__closure__,
    )
    clone.__kwdefaults__ = function.__kwdefaults__
    return clone


def _validate_actions(environment, prefix):
    seen = set()
    for task, agent in prefix:
        if isinstance(task, bool) or not isinstance(task, Integral):
            raise ValueError("task IDs must be zero-based integers")
        if isinstance(agent, bool) or not isinstance(agent, Integral):
            raise ValueError("agent IDs must be zero-based integers")
        if not 0 <= task < environment.num_tasks:
            raise ValueError(f"task ID out of range: {task}")
        if not 0 <= agent < environment.num_agents:
            raise ValueError(f"agent ID out of range: {agent}")
        if task in seen:
            raise ValueError(f"duplicate task in dive prefix: {task}")
        seen.add(task)


def fix_schedule_prefix(model, environment, prefix):
    """Constrain the same assignment/order decisions used by warmstart_MILP.

    A{agent+1:03d}{task+1:03d} is fixed to one for each prefix action;
    the original assignment constraints exclude other agents. X000{task+1}
    and every same-agent earlier/later pair X{earlier+1}{later+1} are fixed
    to one, matching the positive X values in the supplied warm-start code.

    Equalities preserve existing bounds and constraints, including when a
    commitment conflicts with them. Continuous task times and all decisions
    about suffix tasks remain available to the solver. These are assignment
    and relative-order commitments: suffix tasks may be inserted between
    prefix tasks if the original constraints permit it.
    """
    prefix = list(prefix)
    _validate_actions(environment, prefix)
    model.update()
    values = {}
    agent_tasks = {}
    for task, agent in prefix:
        values[f"A{agent + 1:03d}{task + 1:03d}"] = 1
        values[f"X000{task + 1:03d}"] = 1
        earlier_tasks = agent_tasks.setdefault(agent, [])
        for earlier in earlier_tasks:
            values[f"X{earlier + 1:03d}{task + 1:03d}"] = 1
        earlier_tasks.append(task)

    # Resolve all names before adding constraints; never silently skip a fixing.
    variables = {name: model.getVarByName(name) for name in values}
    missing = [name for name, variable in variables.items() if variable is None]
    if missing:
        raise ValueError("Missing dive variables: " + ", ".join(missing))
    for name, value in values.items():
        model.addConstr(variables[name] == value, name=f"neural_dive_{name}")
    model.update()
    return len(values)


def make_neural_dive_solver(original_solver):
    """Build a dive solver around the user's existing warmstart_MILP function.

    The supplied original must be a Python function that looks up
    get_constraints in its module globals, as in the code provided by the user.
    """
    if not isinstance(original_solver, FunctionType):
        raise TypeError("original_solver must be the Python warmstart_MILP function")
    build_constraints = original_solver.__globals__.get("get_constraints")
    if not callable(build_constraints):
        raise ValueError("warmstart_MILP must reference get_constraints in its globals")

    def neural_dive_MILP(env, schedule, *args, fraction=1.0, **kwargs):
        # Select the raw prefix first, then replay it; do not refill from suffix.
        requested_prefix = select_schedule_prefix(schedule, fraction)
        _validate_actions(env, requested_prefix)
        prefix = env.greedy_feasible_subsequence_from_schedule(requested_prefix)
        _validate_actions(env, prefix)
        counts = []

        def build_dive_constraints(*builder_args, **builder_kwargs):
            model, objective = build_constraints(*builder_args, **builder_kwargs)
            try:
                counts.append(fix_schedule_prefix(model, env, prefix))
            except Exception:
                model.dispose()
                raise
            return model, objective

        solver = _with_globals(
            original_solver, {"get_constraints": build_dive_constraints}
        )
        # Fixings are already part of the model. An empty start schedule avoids
        # executing the original .start assignments or leaking the suffix.
        feasible, status, objective, result_schedule, duration, info = solver(
            env, [], *args, **kwargs
        )
        info = dict(info or {})
        info.update({
            "solver_mode": "neural_dive",
            "neural_dive_fraction": fraction,
            "neural_dive_fixed_task_count": len(prefix),
            "neural_dive_fixed_tasks": list(prefix),
            "neural_dive_fixed_variable_count": sum(counts),
            "optimality_scope": "restricted_subproblem",
            "mip_start_used": False,
        })
        return feasible, status, objective, result_schedule, duration, info

    return neural_dive_MILP


def with_neural_dive(original_evaluator, original_solver=None):
    """Extend get_continuous_score with neural_dive_fraction=None.

    Full-schedule scoring and penalty calculation remain in the original
    evaluator; only its solver dispatch changes for dive calls. Its existing
    skip_warmstart and feasibility/evaluation gates are retained. Use
    evaluation=True for a sweep that should also solve penalized schedules.
    """
    if not isinstance(original_evaluator, FunctionType):
        raise TypeError("original_evaluator must be an unbound Python method")
    if getattr(original_evaluator, "_supports_neural_dive", False):
        return original_evaluator
    if original_solver is None:
        original_solver = original_evaluator.__globals__.get("warmstart_MILP")
    dive_solver = make_neural_dive_solver(original_solver)

    @wraps(original_evaluator)
    def evaluator(self, schedule, *args, neural_dive_fraction=None, **kwargs):
        if neural_dive_fraction is None:
            return original_evaluator(self, schedule, *args, **kwargs)

        # Validate the fraction before the original evaluator changes state.
        schedule = list(schedule)
        requested_prefix = select_schedule_prefix(schedule, neural_dive_fraction)
        _validate_actions(self, requested_prefix)
        results = []

        def dispatch(env, _legacy_filtered_schedule, *solver_args, **solver_kwargs):
            # The original evaluator filters the whole trajectory. Deliberately
            # select our prefix from the RAW schedule instead of that result.
            result = dive_solver(
                env, schedule, *solver_args,
                fraction=neural_dive_fraction, **solver_kwargs,
            )
            results.append(result)
            return result

        score_function = _with_globals(
            original_evaluator, {"warmstart_MILP": dispatch}
        )
        score, penalties, components = score_function(self, schedule, *args, **kwargs)
        components = dict(components)
        info = results[-1][-1] if results else {}
        components.update({
            "Solver Mode": "neural_dive",
            "Neural-Dive Fraction": neural_dive_fraction,
            "Neural-Dive Requested Task Count": len(requested_prefix),
            "Neural-Dive Fixed Task Count": info.get("neural_dive_fixed_task_count", 0),
            "Neural-Dive Fixed Variable Count": info.get("neural_dive_fixed_variable_count", 0),
            "Neural-Dive Fixed Tasks": info.get("neural_dive_fixed_tasks", []),
            "Neural-Dive Solver Called": bool(results),
            "Neural-Dive Optimality Scope": "restricted_subproblem",
            "Neural-Dive Lower Bound": info.get("ObjBound"),
            "Neural-Dive Optimality Gap": info.get("MIPGap"),
            "Neural-Dive Subproblem Verification Time": components.get(
                "Time Taken to Verify Optimality", "-"
            ),
        })
        # Preserve legacy keys, but do not present a restricted certificate as
        # a lower bound or optimality certificate for the original problem.
        components["Warm-Start Accepted"] = False
        components["Lower Bound from Gurobi After Warm-Start"] = "-"
        components["Warm-Start Optimality Gap"] = "-"
        components["Time Taken to Verify Optimality"] = "-"
        return score, penalties, components

    signature = inspect.signature(original_evaluator)
    parameters = list(signature.parameters.values())
    new_parameter = inspect.Parameter(
        "neural_dive_fraction", inspect.Parameter.KEYWORD_ONLY, default=None
    )
    before_kwargs = next(
        (i for i, p in enumerate(parameters) if p.kind == p.VAR_KEYWORD),
        len(parameters),
    )
    parameters.insert(before_kwargs, new_parameter)
    evaluator.__signature__ = signature.replace(parameters=parameters)
    evaluator._supports_neural_dive = True
    return evaluator
