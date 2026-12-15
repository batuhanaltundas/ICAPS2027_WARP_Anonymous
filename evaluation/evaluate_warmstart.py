'''
@author: Anonymous
@date: 2026-05-01
'''
import os
import sys
import inspect
import math
import time
import tempfile
import csv
from types import FunctionType, MethodType
from filelock import FileLock
import pandas as pd

import torch
currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir) 

from scheduling.environment import SchedulingEnvironment
from solvers.milp_solver import solve_with_MILP
from solvers.cp_solver import solve_with_CP, _primal_integrals, _validate_hint_schedule
from solvers.rule_based import EarliestDeadlineFirstAgent, ShortestProcessingTimeAgent, ImprovedEarliestDeadlineFirstAgent
from training.neural_diving import NeuralDivingGNN
from gurobipy import GRB

'''
name,seed,id

'''

score_weights = {
        "makespan": 1.0,
        "tardiness": 1.0,
        "waiting_time": 1.0,
        "capacity_violation": 1.0,
        "solver_time": 0.0,
        "warmstart_solution": 0.0,
        "warmstart_alltimes": 0.0,
        "primal_reward": 0.0,
        "primal_accept_reward": 0.0,
        "primal_feasible_reward": 0.0
    }

NEURAL_DIVE_MODES = {'ws': [0.33, 0.50, 0.67]} # , 'ms': [0.33, 0.67]}
CP_WARMSTART_CONFIGS = {} # 'ws': 'cp_ws', 'ms': 'cp_ms', 'primal_accept': 'cp_primal'}

ENV_640 = 'problem_set_r96_t640_s15_f35_tw15_w25_no_capacity_schedule_first'
TRAINING_ENV_PREFIX = 'paper icaps warm-start problem_set_r6_t20_s15_f35_tw15_w25_no_capacity_schedule_first '
BASELINE_MODELS = {
    name: (name, None) for name in (
        'Gurobi', 'Gurobi_Empty_w_Heuristics', 'Gurobi_Empty_wo_Heuristics',
        'CP-SAT', 'Improved EDF', 'EDF', 'SPT', 'No Warm-Start',
    )
}
BASELINE_MODELS.update({
    f'dive_Improved EDF_{percent}': ('Improved EDF', percent / 100)
    for percent in (33, 67)
})
GNN_VARIANTS = {
    f'dive_{source}_{percent}': (source, percent / 100)
    for source, percentages in (('ws', (33, 50, 67)), ('ms', (33, 67)))
    for percent in percentages
}

model_configs = [
    # 'tr+wt+cp',
    # 'ms+tr+wt+cp',
    # 'ws+tr+wt+cp',
    # 'ms+ws+tr+wt+cp',
    # 'ws+wsr+tr+wt+cp',
    # 'ms+ws+wsr+tr+wt+cp',
    'ms',
    'ws',
    # 'ms+ws',
    # 'ms+ws+wsr',
    # 'wsr',
    # 'ws+wsr',
    # 'primal',
    # 'primal_feasible',
    'primal_accept',
    # 'neural_diving_c33',
    # 'neural_diving_c50',
    # 'neural_diving_c67',
]

setting = {
    'seeds': [10, 11, 12, 13, 14], # FIXME: Temporary Measure: Only Run it for Seed 10 for DEBUGGING PURPOSES.
    'env_ids': [
        'paper icaps warm-start problem_set_r6_t20_s15_f35_tw15_w25_no_capacity_schedule_first ' + configuration for configuration in model_configs if configuration not in ['Gurobi']
    ],
    'head': 1,
    'layers': 4,
    'model_name': 'hgt_edge_resnet_v3',
    'run_name': 'pg_simultaneous',
    'project_name': "Task Allocation and Scheduling with Path Planning using GNNs",
    'env_folder': "new_data",
    # 'env': "problem_set_r6_t20_s15_f35_tw15_w25_no_capacity_gurobi",
    # 'env_eval_start_index': 201,
    'env': "problem_set_r6_t20_s15_f35_tw15_w25_no_capacity_schedule_first",
    'env_eval_start_index': 1,
    'envs_data': {
        # 'problem_set_r6_t20_s15_f35_tw15_w25_no_capacity_schedule_first': {
        #     'number_of_problems_to_evaluate': [50],
        #     'start_indices': [1],
        #     'checkpoints': [2000],
        #     'warm-start_time_limit': [30],
        #     'parallelize_every': 10,
        #     'suffix': ['training']
        # },
        'problem_set_r6_t20_s15_f35_tw15_w25_no_capacity_schedule_first': {
            'number_of_problems_to_evaluate': [50],
            'start_indices': [201],
            'checkpoints': [2000],
            'warm-start_time_limit': [30],
            'parallelize_every': 10,
            'suffix': [None]
        },
        'problem_set_r6_t40_s15_f35_tw15_w25_no_capacity_schedule_first': {
            'number_of_problems_to_evaluate': [50],
            'start_indices': [1],
            'checkpoints': [2000],
            'warm-start_time_limit': [30],
            'parallelize_every': 10,
            'suffix': [None]
        },
        'problem_set_r12_t80_s15_f35_tw15_w25_no_capacity_schedule_first': {
            'number_of_problems_to_evaluate': [50],
            'start_indices': [1],
            'checkpoints': [2000],
            'warm-start_time_limit': [30],
            'parallelize_every': 5,
            'suffix': [None]
        },
        'problem_set_r24_t160_s15_f35_tw15_w25_no_capacity_schedule_first': {
            'number_of_problems_to_evaluate': [50],
            'start_indices': [1],
            'checkpoints': [2000],
            'warm-start_time_limit': [600],
            'parallelize_every': 5,
            'suffix': [None]
        },
        'problem_set_r48_t160_s15_f35_tw15_w25_no_capacity_schedule_first': {
            'number_of_problems_to_evaluate': [50],
            'start_indices': [1],
            'checkpoints': [2000],
            'warm-start_time_limit': [600],
            'parallelize_every': 5,
            'suffix': [None]
        },
        'problem_set_r48_t320_s15_f35_tw15_w25_no_capacity_schedule_first': {
            'number_of_problems_to_evaluate': [50],
            'start_indices': [1],
            'checkpoints': [2000],
            'warm-start_time_limit': [3600],
            'parallelize_every': 1,
            'suffix': [None]
        },
        # 'problem_set_r96_t640_s15_f35_tw15_w25_no_capacity_schedule_first': {
        #     'number_of_problems_to_evaluate': [4],
        #     'start_indices': [1],
        #     'checkpoints': [2000],
        #     'warm-start_time_limit': [3600 * 12], # 12 hours
        #     'parallelize_every': 1,
        #     'suffix': [None]
        # },
    },
    'store_location_prefix': "evaluation_results/warmstart_eval_",
    'gurobi_time_limit': [10], # set a time limit of 10 seconds for Gurobi during evaluation, which is a reasonable time limit for evaluating the warmstart performance of the model, and can be adjusted based on the actual time taken by Gurobi during evaluation. Later, we can change this.
    
}

csv_data = [
            "Environment", # the Problem Set Being Evaluated
            "Model Name", # the name of the model being evaluated, which can be used to identify the model configuration, such as whether it is a warmstart model or not, and what kind of warmstart it is using, etc.
            "Configuration", # Model Configuration
            "Seed", # Model Start Seed
            "Wandb Hash", # Wandb Hash for cross-referencing
            "Checkpoint", # The checkpoint evaluated
            "Problem Index", # the environment index being evaluated
            "Model Time Limit", # The Time Limit set to Anytime Models, such as Gurobi, during evaluation, which is for general reference. For models that are not anytime, this column can be set to '-'
            # Results from the model evaluation
            "Feasible Task Count", # Number of feasible tasks that can be accomplished given the constraints
            "Total Task Count", # Total number of tasks, just for reference and computing the percentage of feasible tasks later
            "Makespan", # Makespan of the schedule, which is the total time taken to complete all the tasks, or '-' if the model's solution is infeasible (Feasible Task Count < Total Task Count)
            "Max Makespan", # The maximum makespan among the feasible solutions found during the evaluation, which can be used to analyze the performance of the model in terms of finding good solutions even if it cannot find a feasible solution that completes all tasks, and can also be compared to the Makespan to analyze how much improvement the model can achieve in terms of makespan among the feasible solutions found during evaluation, or '-' if no feasible solution is found (Feasible Task Count = 0)
            "Model Run Time", # Time taken by the model to run
            "Time Limit Hit", # Actual Time Limit for Gurobi during evaluation, '-' if the model is not Gurobi, else it is 1 if the model hit the time limit during evaluation, else 0
            # Warm-Start Specific Results
            "Warm-Start Accepted", # Whether warmstart was accepted
            "Post Warm-Start Feasible Task Count", # Number of feasible tasks that can be accomplished after warmstarting Gurobi with the model's solution
            "Post Warm-Start Makespan", # Makespan of the schedule after warmstarting Gurobi with the model's solution, or '-' if the warmstarted solution is infeasible (Post Warm-Start Feasible Task Count < Total Task Count)
            "Warm-Start Model Run Time", # Time taken by Gurobi to run with the model's solution as a warmstart
            "Warm-Start Max Time Limit", # Time Limit for the Gurobi post-warm-start.
            "Warm-Start Max Time Limit Hit", # Whether the model hit the time limit during evaluation. It is 1 if the model hit the time limit during warm-start, else 0
            "Root Time", # Time spent in Gurobi before starting the branch and bound process, which includes the time taken to process the warmstart solution and set up the optimization problem, and can be used to analyze how much time was spent on processing the warmstart solution and setting up the optimization problem vs the actual branch and bound process
            "Branch and Bound Time", # Time spent in the branch and bound process in Gurobi, which can be used to analyze the efficiency of the branch and bound process with the warmstart solution compared to without warmstart, and can also be compared to the Model Run Time to analyze the overall time taken by Gurobi with the warmstart solution compared to the time taken by the model to find the solution
            "Number of Branch and Bound Nodes Explored",
            "Solution Find Time", # Time taken to find the final solution, compared to the total time taken during branch and bound to verify the optimality of the solution, which can be used to analyze how much time was spent on finding the solution vs verifying its optimality
            "Time Taken to Verify Optimality", # Time taken to verify the optimality of the solution, which can be compared to the total time taken during branch and bound to analyze how much time was spent on finding the solution vs verifying its optimality
            "Upper Bound from Gurobi After Warm-Start", # Upper Bound from Gurobi after warmstarting with the model's solution, or '-' if the warmstarted solution is infeasible (Post Warm-Start Feasible Task Count < Total Task Count)
            "Lower Bound from Gurobi After Warm-Start", # Lower Bound from Gurobi after warmstarting with the model's solution, or '-' if the warmstarted solution is infeasible (Post Warm-Start Feasible Task Count < Total Task Count)
            "Warm-Start Optimality Gap", # Optimality Gap from Gurobi after warmstarting with the model's solution, which is computed as (Upper Bound - Lower Bound) / Upper Bound, or '-' if the warmstarted solution is infeasible (Post Warm-Start Feasible Task Count < Total Task Count)
            "Warm-Start Solution Count", # Number of solutions found by Gurobi after warmstarting with the model's solution, which can be used to analyze how many solutions Gurobi can find with the warmstart solution within the time limit, and can also be compared to the number of solutions found by Gurobi without warmstart to analyze the impact of the warmstart solution on the solution space explored by Gurobi
            "Pre-Warmstart Schedule", # The schedule generated by the model before warmstarting Gurobi, which can be used to analyze the quality of the model's solution and its impact on the warmstart performance of Gurobi
            "Post-Warmstart Schedule", # The schedule generated by Gurobi after warmstarting with the model's solution, which can be used to analyze the improvement achieved by Gurobi with the warmstart solution compared to the model's solution, and can also be compared to the Pre-Warmstart Schedule to analyze the changes made by Gurobi during the optimization process with the warmstart solution
            "Primal Integral Reward", # The primal integral reward computed based on the solutions found by Gurobi during the optimization process with the warmstart solution, which can be used to analyze the quality of the solutions found by Gurobi over time with the warmstart solution, and can also be compared to the primal integral reward computed for Gurobi without warmstart to analyze the impact of the warmstart solution on the quality of solutions found by Gurobi over time
            "Primal Integral Upper Bound", # The upper bound used to compute the primal integral reward, which is typically the objective value of the initial solution provided to Gurobi for warmstarting, and can be used to analyze the quality of the initial solution provided by the model for warmstarting, and its impact on the primal integral reward computed for Gurobi with the warmstart solution
            "Primal Integral Reward Non-Normalized", # The non-normalized primal integral reward computed based on the solutions found by Gurobi during the optimization process with the warmstart solution, which is the actual area under the curve of the objective values of the solutions found by Gurobi over time, without normalizing it based on the upper bound and time limit, and can be used to analyze the absolute quality of the solutions found by Gurobi over time with the warmstart solution, and can also be compared to the non-normalized primal integral reward computed for Gurobi without warmstart to analyze the impact of the warmstart solution on the absolute quality of solutions found by Gurobi over time
            "Primal Data", # The primal data recorded during the optimization process with the warmstart solution, which typically includes the objective values of the solutions found by Gurobi over time, and can be used to analyze the convergence behavior of Gurobi with the warmstart solution, and can also be compared to the primal data recorded for Gurobi without warmstart to analyze the impact of the warmstart solution on the convergence behavior of Gurobi
            "Dual Data", # The dual data recorded during the optimization process with the warmstart solution, which typically includes the lower bounds of the solutions found by Gurobi over time, and can be used to analyze the convergence behavior of Gurobi with the warmstart solution, and can also be compared to the dual data recorded for Gurobi without warmstart to analyze the impact of the warmstart solution on the convergence behavior of Gurobi
            ]

OVERHEAD_COLUMNS = [
    'Overhead Time', 'Overhead Feasibility Simulation Time',
    'Overhead Feasibility Filter Time', 'Overhead Warm-Start Setting Time',
    'Overhead Observation Preparation Time', 'Overhead Status', 'Overhead Error',
]
csv_data.extend(OVERHEAD_COLUMNS)


def _overhead_values(status, error=''):
    values = dict.fromkeys(OVERHEAD_COLUMNS, '')
    if status == 'baseline_zero':
        values.update(dict.fromkeys(OVERHEAD_COLUMNS[:5], 0.0))
    values.update({'Overhead Status': status, 'Overhead Error': error})
    return values


def _bind_globals(function, replacements):
    namespace = dict(function.__globals__, **replacements)
    result = FunctionType(function.__code__, namespace, function.__name__,
                          function.__defaults__, function.__closure__)
    result.__kwdefaults__ = function.__kwdefaults__
    return result


def score_with_overhead(env, schedule, *, scorer=None, overhead_status='measured', **kwargs):
    """Measure the real post-schedule phase once, while the solver actually runs.

    Simulation stops at solver entry; the solver separately reports setup before
    optimize(), excluding its model builder. Search, model construction, and
    result extraction never enter the additional overhead. Instance-local
    wrappers are restored even when scoring raises; no process globals change.
    """
    bound = env.get_continuous_score
    function = scorer if scorer is not None else getattr(bound, '__func__', None)

    def original_call():
        return scorer(env, schedule, **kwargs) if scorer is not None else bound(schedule, **kwargs)

    def attach(result, values):
        reward, penalties, components = result
        components = dict(components)
        components.update(values)
        return reward, penalties, components

    if overhead_status != 'measured' or kwargs.get('neural_dive_fraction') is not None:
        status = 'not_selected' if kwargs.get('neural_dive_fraction') is not None else overhead_status
        return attach(original_call(), _overhead_values(status))
    if not isinstance(function, FunctionType) or 'warmstart_MILP' not in function.__globals__:
        return attach(original_call(), _overhead_values('unavailable', 'Scorer has no instrumentable MILP backend'))

    solver = function.__globals__['warmstart_MILP']
    elapsed = {'observation': 0.0, 'filter': 0.0}
    restored = []
    started = None

    def timed_solver(*args, **solver_kwargs):
        elapsed['simulation'] = max(0.0, time.perf_counter() - started
                                    - elapsed['observation'] - elapsed['filter'])
        result = solver(*args, **solver_kwargs)
        elapsed['setup'] = result[-1].get('WarmStartSetupTime')
        return result

    def instrument_method(name, phase):
        previous = env.__dict__.get(name)
        existed = name in env.__dict__
        original = getattr(env, name)
        def timed(self, *args, **method_kwargs):
            start = time.perf_counter()
            try:
                return original(*args, **method_kwargs)
            finally:
                elapsed[phase] += time.perf_counter() - start
        setattr(env, name, MethodType(timed, env))
        restored.append((name, existed, previous))

    timed_score = _bind_globals(function, {'warmstart_MILP': timed_solver})
    try:
        instrument_method('get_observation', 'observation')
        instrument_method('greedy_feasible_subsequence_from_schedule', 'filter')
        started = time.perf_counter()
        result = timed_score(env, schedule, **kwargs)
    finally:
        for name, existed, previous in reversed(restored):
            if existed:
                setattr(env, name, previous)
            else:
                delattr(env, name)

    setup = elapsed.get('setup')
    if setup is None or not math.isfinite(setup) or setup < 0:
        values = _overhead_values('unavailable', 'MILP backend did not report WarmStartSetupTime')
    else:
        values = dict(zip(OVERHEAD_COLUMNS[:5], [
            elapsed['simulation'] + elapsed['filter'] + setup + elapsed['observation'],
            elapsed['simulation'], elapsed['filter'], setup, elapsed['observation'],
        ]))
        values.update({'Overhead Status': 'measured', 'Overhead Error': ''})
        print(f"\t\tOverhead: {values['Overhead Time']:.6f}s "
              f"(simulation={elapsed['simulation']:.6f}, filter={elapsed['filter']:.6f}, "
              f"observation={elapsed['observation']:.6f}, setup={setup:.6f})")
    return attach(result, values)

def schedule_to_string(schedule):
    # This is needed since using comma in the schedule messes the csv format
    if not schedule or len(schedule) == 0:
        return '-'
    return ';'.join([f"{task[0]}@{task[1]}" for task in schedule])

def string_to_schedule(schedule_string):
    schedule = []
    if schedule_string == '-' or schedule_string == '':
        return schedule
    for task_str in schedule_string.split(';'):
        task_id, agent_id = task_str.split('@')
        schedule.append((int(task_id), int(agent_id)))
    return schedule

def load_model_from_checkpoint(checkpoint_name, setting):
    # Cold baselines and trained neural diving do not need the scheduler model.
    from solvers.hetgat_solver_simultaneous import HetGatSolverSimultaneous
    layer_data = None
    temperature = 1.
    actor = HetGatSolverSimultaneous(setting['model_name'], setting['head'], setting['layers'], layer_data, temperature)
    checkpoint_path = os.path.join("final_checkpoints", checkpoint_name)
    print(f"\tLoading model from checkpoint: {checkpoint_path}")
    actor.load_state_dict(torch.load(checkpoint_path))
    return actor


def load_environment(env_folder, env_name, problem_index):
    env_location = os.path.join(env_folder, env_name, f"problem_{str(problem_index).zfill(5)}.json")
    env = SchedulingEnvironment(env_location, mode='euclidean', reward_mode='base')
    return env


def cp_baseline_row(setting, env, problem_index, seed, time_limit, solver_time_limit):
    """Report a cold CP solve in the existing post-solver CSV columns.

    The warm-start/Gurobi column names are retained for analysis compatibility;
    every post-solver value here belongs to CP-SAT, with no preceding schedule.
    """
    feasible, status, objective, schedule, duration, info = solve_with_CP(
        env, time_limit=solver_time_limit, seed=seed,
    )
    row = _cp_result_row(setting, env, problem_index, seed, time_limit,
                         solver_time_limit,
                         (feasible, status, objective, schedule, duration, info))
    return [row[column] for column in csv_data]


def _cp_result_row(setting, env, problem_index, seed, time_limit,
                   solver_time_limit, result):
    """Map CP results to the common CSV schema without Gurobi statistics."""
    feasible, status, objective, schedule, duration, info = result
    print(f"\t\tCP-SAT: {info['status_name']}; objective={objective}; "
          f"bound={info['ObjBound']}; duration={duration:.3f}s")

    def present(value):
        return '-' if value is None else value

    def trace(points):
        return '_'.join(f'{elapsed}:{value}' for elapsed, value in points) or '-'

    row = dict.fromkeys(csv_data, '-')
    row.update({
        'Environment': setting['env'],
        'Model Name': 'CP-SAT',
        'Configuration': time_limit,
        'Seed': seed,
        'Problem Index': problem_index,
        'Model Time Limit': solver_time_limit,
        'Feasible Task Count': 0,
        'Total Task Count': env.num_tasks,
        'Max Makespan': env.deadline,
        'Model Run Time': 0,
        'Time Limit Hit': int(info['timelimit_hit']),
        'Post Warm-Start Feasible Task Count': env.num_tasks if feasible else 0,
        'Post Warm-Start Makespan': present(objective),
        'Warm-Start Model Run Time': duration,
        'Warm-Start Max Time Limit': solver_time_limit,
        'Warm-Start Max Time Limit Hit': int(info['timelimit_hit']),
        'Solution Find Time': present(info['optimal_found_t']),
        'Time Taken to Verify Optimality': present(info['verification_time']),
        'Upper Bound from Gurobi After Warm-Start': present(info['ObjVal']),
        'Lower Bound from Gurobi After Warm-Start': present(info['ObjBound']),
        'Warm-Start Optimality Gap': present(info['MIPGap']),
        'Warm-Start Solution Count': info['SolCount'],
        'Post-Warmstart Schedule': schedule_to_string(schedule),
        'Primal Integral Reward': info['PrimalIntegralReward'],
        'Primal Integral Upper Bound': info['PrimalIntegralUpperBound'],
        'Primal Integral Reward Non-Normalized': info['PrimalIntegralReward_NonNormalized'],
        'Primal Data': trace(info['PrimalData']),
        'Dual Data': trace(info['DualData']),
    })
    row.update(_overhead_values('baseline_zero'))
    return row


def cp_warmstart_row(model, setting, env, problem_index, seed, checkpoint,
                     model_config, wandb_code, time_limit):
    """Evaluate the same filtered GNN start as Gurobi using CP soft hints."""
    if model_config not in CP_WARMSTART_CONFIGS.values():
        raise ValueError(f'Unknown CP warm-start configuration: {model_config}')
    if not math.isfinite(time_limit) or time_limit < 0:
        raise ValueError('CP evaluation time_limit must be finite and nonnegative')
    obs = env.reset()[0]
    start = time.perf_counter()
    with torch.no_grad():
        schedule = model.get_action_and_memory(obs, greedy=True)[0]
    model_run_time = time.perf_counter() - start
    # Match GNN+Gurobi: charge inference and solver search, while leaving
    # environment scoring and feasible-subsequence selection outside the budget.
    # Validate before scoring/filtering so invalid model output cannot disappear
    # behind a feasibility filter. Preserve the raw schedule in the result row.
    schedule = _validate_hint_schedule(env, schedule)
    _, penalty_batches, comps = env.get_continuous_score(
        schedule, score_weights=score_weights, skip_warmstart=True,
    )
    # The public scorer wraps its per-task penalties in one batch. The MILP
    # path calls the filter internally with the unwrapped penalties.
    step_penalties = penalty_batches[0]
    kept = env.greedy_feasible_subsequence_from_schedule(
        schedule, step_penalties=step_penalties,
    )
    remaining = max(0.0, time_limit - model_run_time)
    feasible, status, objective, post_schedule, duration, info = solve_with_CP(
        env, time_limit=remaining, seed=seed, hint_schedule=kept,
    )
    # Histories and solution-find times include inference exactly once. Scoring,
    # filtering and model construction remain outside the measured solve budget.
    info = dict(info)
    for key in ('PrimalData', 'DualData'):
        info[key] = [(elapsed + model_run_time, value)
                     for elapsed, value in info[key]]
    if info['optimal_found_t'] is not None:
        info['optimal_found_t'] += model_run_time
    reward, area, maximum_area = _primal_integrals(
        info['PrimalData'], env.deadline, time_limit,
    )
    info.update(PrimalIntegralReward=reward,
                PrimalIntegralReward_NonNormalized=area,
                PrimalIntegralUpperBound=maximum_area)
    row = _cp_result_row(
        setting, env, problem_index, seed, time_limit, remaining,
        (feasible, status, objective, post_schedule, duration, info),
    )
    row.update({
        'Model Name': setting['model_name'],
        'Configuration': model_config,
        'Wandb Hash': wandb_code,
        'Checkpoint': checkpoint,
        'Model Time Limit': time_limit,
        'Feasible Task Count': comps['Feasible Task Count'],
        'Makespan': comps['Makespan'],
        'Model Run Time': model_run_time,
        'Pre-Warmstart Schedule': schedule_to_string(schedule),
    })
    row.update(_overhead_values('not_selected'))
    print(f"\t\t{model_config}: {len(kept)}/{len(schedule)} tasks retained; "
          f"inference={model_run_time:.3f}s; CP budget={remaining:.3f}s")
    return [row[column] for column in csv_data]


def run_cp_warmstart_evaluation(model, setting, checkpoint, seed, model_config,
                                wandb_code, eval_file_name, *, time_limit):
    """Resume CP variants using exact metadata and the total solve budget."""
    identity = {
        'Environment': str(setting['env']),
        'Model Name': str(setting['model_name']),
        'Configuration': model_config,
        'Seed': str(seed),
        'Wandb Hash': str(wandb_code),
        'Checkpoint': str(checkpoint),
    }
    lock = FileLock(eval_file_name + '.lock', timeout=10)
    with lock, open(eval_file_name, newline='') as stream:
        completed = {
            int(row['Problem Index']) for row in csv.DictReader(stream)
            if all(row[key] == value for key, value in identity.items())
            and float(row['Model Time Limit']) == time_limit
        }
    for problem_index in range(
            setting['env_eval_start_index'],
            setting['env_eval_start_index'] + setting['number_of_problems_to_evaluate']):
        if problem_index in completed:
            print(f'\t\tSkipping {model_config}, problem {problem_index}: results exist')
            continue
        env = load_environment(setting['env_folder'], setting['env'], problem_index)
        row = cp_warmstart_row(
            model, setting, env, problem_index, seed, checkpoint, model_config,
            wandb_code, time_limit,
        )
        with lock, open(eval_file_name, 'a', newline='') as stream:
            csv.writer(stream).writerow(row)


def _active_config(setting):
    if '_evaluation_config' in setting:
        return setting['_evaluation_config']
    return config  # Compatibility with existing callers of individual helpers.


def completed_problem_indices(eval_file_name, identity, *, allow_legacy_gnn_budget=False):
    """Read complete experiment identities under the same lock as CSV writers."""
    numeric_fields = {'Configuration', 'Seed', 'Checkpoint', 'Model Time Limit'}

    def matches(row):
        for key, expected in identity.items():
            actual = row.get(key)
            if key in numeric_fields:
                try:
                    if float(actual) == float(expected):
                        continue
                    # Older GNN rows wrote the placeholder 10 in this column.
                    # Their actual solve budget was recorded separately. Accept
                    # that evidence without ignoring budgets or model metadata.
                    if (key == 'Model Time Limit' and allow_legacy_gnn_budget
                            and float(actual) == 10
                            and math.isfinite(float(expected))
                            and float(row.get('Warm-Start Max Time Limit')) == float(expected)):
                        continue
                except (TypeError, ValueError):
                    pass
            if str(actual) != str(expected):
                return False
        return True

    with FileLock(eval_file_name + '.lock', timeout=10):
        with open(eval_file_name, newline='') as stream:
            return {int(row['Problem Index']) for row in csv.DictReader(stream)
                    if matches(row)}


def run_baseline(setting, eval_file_name, model_name='Gurobi', time_limit='-', *,
                 neural_dive_fraction=None):
    if model_name == 'CP-SAT' and neural_dive_fraction is not None:
        raise ValueError('CP-SAT is a cold baseline and does not accept a neural dive')
    result_name = model_name
    if neural_dive_fraction is not None:
        result_name = f"dive_{model_name}_{neural_dive_fraction:.0%}".rstrip('%')
    solver_time_limit = _active_config(setting)['time_limit'] if time_limit == '-' else time_limit
    for seed in setting['seeds']:
        already_evaluated_problem_indices = completed_problem_indices(
            eval_file_name, {
                'Environment': setting['env'], 'Model Name': result_name,
                'Configuration': time_limit, 'Seed': seed,
                'Wandb Hash': '-', 'Checkpoint': '-',
                'Model Time Limit': solver_time_limit,
            },
        )

        for problem_index in range(setting['env_eval_start_index'], setting['env_eval_start_index'] + setting['number_of_problems_to_evaluate']):
            print(f"\tEvaluating problem index {problem_index}...")
            # check if the results for this problem index already exist in the csv file, and if so, skip the evaluation for this problem index
            if problem_index in already_evaluated_problem_indices:
                print(f"\t\tResults for problem index {problem_index} already exist in the csv file, skipping evaluation... {eval_file_name}")
                continue
            # else, run the evaluation for this problem index and write the results to the csv file
            env = load_environment(setting['env_folder'], setting['env'], problem_index)

            if model_name == 'CP-SAT':
                evaluation_results = cp_baseline_row(
                    setting, env, problem_index, seed, time_limit, solver_time_limit,
                )
                with FileLock(f"{eval_file_name}.lock", timeout=10):
                    with open(eval_file_name, 'a', newline='') as f:
                        csv.writer(f).writerow(evaluation_results)
                continue
            
            start_time = time.perf_counter()
            if model_name == 'No Warm-Start':
                # do nothing, schedule is empty, and we will evaluate the empty schedule with the environment to get the reward and other metrics, which will serve as the baseline for the warmstart models to compare against.
                schedule = []
            elif model_name in ['Gurobi_Empty_w_Heuristics', 'Gurobi_Empty_wo_Heuristics']:
                schedule = [] # we will provide an empty schedule as a warmstart to Gurobi, which is effectively the same as not providing any warmstart, but we will explicitly turn off heuristics in Gurobi to see how it performs without heuristics, and this can serve as another baseline for comparing the performance of our warmstart models, especially in terms of the quality of the initial solution provided to Gurobi for warm-starting, since providing an empty schedule as a warmstart is effectively not providing any useful information to Gurobi, and we can analyze how much improvement Gurobi can achieve with the empty schedule as a warmstart compared to without warmstart, and also compared to the solutions provided by our warmstart models.
            elif model_name == 'Gurobi':
                gurobi_time_limit = 3600
                feasible, status, reward, schedule, duration, info = solve_with_MILP(env, time_limit=gurobi_time_limit, seed=seed) # set a time limit of 1 hour for the MILP solver
            elif model_name in ['EDF', 'SPT', 'Improved EDF']:
                if model_name == 'EDF':
                    scheduler = EarliestDeadlineFirstAgent()
                elif model_name == 'SPT':
                    scheduler = ShortestProcessingTimeAgent()
                elif model_name == 'Improved EDF':
                    scheduler = ImprovedEarliestDeadlineFirstAgent()
                obs = env.reset()[0]
                done = False
                schedule = []
                while not done:
                    action = scheduler.get_action(obs)[0]
                    schedule.append(action)
                    if len(schedule) >= len(env.tasks):
                        break # no need to run last one.
                    obs, reward, trunc, done, info = env.step(action)
            else:
                raise ValueError(f"Invalid model name: {model_name}")        
            end_time = time.perf_counter()
            model_run_time = end_time - start_time
            if schedule is None:
                schedule = [] # if Gurobi fails to find a solution

            remaining_time_limit = max(0.0, solver_time_limit - model_run_time)
            start_time = time.perf_counter()
            reward, step_penalties, comps = score_with_overhead(
                env, schedule, score_weights=score_weights, time_limit=remaining_time_limit,
                overhead_status=('baseline_zero' if model_name.startswith('Gurobi')
                                 or model_name == 'No Warm-Start' else 'measured'),
                use_heuristics=0 if model_name == 'Gurobi_Empty_w_Heuristics' else 2,
                evaluation=True, milp_seeds=[seed], neural_dive_fraction=neural_dive_fraction,
            )
            end_time = time.perf_counter()
            
            # now, we have a schedule from Gurobi Solver to evaluate. The problem is this has to be fully feasible or it would not have returned a schedule. We also know the optimality of this value.
            # it is however a good practice to store the solutions at the end of csv for future reference.


            evaluation_results = [
                setting['env'], # Environment # Index: 0
                result_name, # Model Name # Index: 1
                time_limit, # Model Time Limit # Index: 2
                seed, # Seed # Index: 3
                '-', # Wandb Hash # Index: 4 # (not applicable for the Gurobi baseline, since we are not using any model for the Gurobi baseline, so we can just put '-' here, and for the warmstart models, we will put the actual wandb hash of the model being evaluated)
                '-', # Checkpoint # Index: 5 # (not applicable for the Gurobi baseline, since we are not using any model for the Gurobi baseline, so we can just put '-' here, and for the warmstart models, we will put the actual checkpoint being evaluated)
                problem_index, # Problem Index # Index: 6
                solver_time_limit, # Time Limit for Gurobi during evaluation
                comps['Feasible Task Count'], # Feasible Task Count
                comps['Total Task Count'], # Total Task Count
                comps['Makespan'],
                comps['Max Makespan'], # Max Makespan
                model_run_time, # Model Run Time
                1 if model_name == 'Gurobi' and info["timelimit_hit"] else 0, # Time Limit Hit for Gurobi, which is 1 if the model hit the time limit during evaluation, else 0. For models that are not Gurobi, this column can be set to 0 or '-'
                comps['Warm-Start Accepted'] if 'Warm-Start Accepted' in comps else '-', # Warm-Start Accepted
                '-', # TODO: Post Warm-Start Feasible Task Count # This is either 20 or 0 for 20 task scale. Gurobi is tricky unless we have slack compute.
                comps['Warm-Start Objective'] if 'Warm-Start Objective' in comps else '-', #Post Warm-Start Makespan
                comps['Warm-Start Model Run Time'] if 'Warm-Start Model Run Time' in comps else '-', # Warm-Start Model Run Time
                comps['Warm-Start Max Time Limit'] if 'Warm-Start Max Time Limit' in comps else '-', # Warm-Start Max Time Limit
                comps['Warm-Start Max Time Limit Hit'] if 'Warm-Start Max Time Limit Hit' in comps else '-', # Warm-Start Max Time Limit Hit
                comps['Root Time'] if 'Root Time' in comps else '-', # Root Time
                comps['Branch and Bound Time'] if 'Branch and Bound Time' in comps else '-', # Branch and Bound Time
                comps['Number of Branch and Bound Nodes Explored'] if 'Number of Branch and Bound Nodes Explored' in comps else '-', # Number of Branch and Bound Nodes Explored
                comps['Solution Find Time'] if 'Solution Find Time' in comps else '-', # Solution Find Time
                comps['Time Taken to Verify Optimality'] if 'Time Taken to Verify Optimality' in comps else '-', # Time Taken to Verify Optimality
                comps['Upper Bound from Gurobi After Warm-Start'] if 'Upper Bound from Gurobi After Warm-Start' in comps else '-', # Upper Bound from Gurobi After Warm-Start
                comps['Lower Bound from Gurobi After Warm-Start'] if 'Lower Bound from Gurobi After Warm-Start' in comps else '-', # Lower Bound from Gurobi After Warm-Start
                comps['Warm-Start Optimality Gap'] if 'Warm-Start Optimality Gap' in comps else '-', # Warm-Start Optimality Gap
                comps['Warm-Start Solution Count'] if 'Warm-Start Solution Count' in comps else '-', # Warm-Start Solution Count
                schedule_to_string(schedule), # Pre-Warmstart Schedule
                schedule_to_string(comps['Post-Warmstart Schedule']) if 'Post-Warmstart Schedule' in comps else '-', # Post-Warmstart Schedule
                
                # "Primal Integral Reward": 
                comps['Primal Integral Reward'] if 'Primal Integral Reward' in comps else '-', # the primal integral of the warm-start optimization, which measures the quality of solutions found over time and can provide insight into how quickly good solutions were found during the optimization process.
                # "Primal Integral Non-Normalized": 
                comps['Primal Integral Non-Normalized'] if 'Primal Integral Non-Normalized' in comps else '-',
                # "Primal Integral Upper Bound":
                comps['Primal Integral Upper Bound'] if 'Primal Integral Upper Bound' in comps else '-',
                # "Primal Data":
                comps['PrimalData'] if 'PrimalData' in comps else '-', # PrimalData can also be added if needed for further analysis of the optimization process, such as understanding the convergence behavior and the quality of the bounds over time.
                # "Dual Data":
                comps['DualData'] if 'DualData' in comps else '-', # DualData can also be added if needed for further analysis of the optimization process, such as understanding the convergence behavior and the quality of the bounds over time.
            ]
            # append the results to the csv file
            evaluation_results.extend(comps.get(column, '') for column in OVERHEAD_COLUMNS)
            lock = FileLock(f"{eval_file_name}.lock", timeout=10)
            with lock:
                with open(eval_file_name, 'a') as f:
                    f.write(','.join(map(str, evaluation_results)) + '\n')
                lock.release()  # Release the lock after writing to the CSV file


class NeuralDivingEvaluation:
    """Evaluate a trained binary-variable policy separately from prefix dives."""

    def __init__(self, checkpoint_path, coverage=0.5):
        """Load the last checkpoint and its actual iteration and W&B run ID."""
        self.coverage = coverage
        self.network = NeuralDivingGNN.load(checkpoint_path, device="cpu")
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.checkpoint = saved.get("iteration") or saved["epoch"]
        self.wandb_code = saved.get("wandb_run_id") or "-"
        print(f"\tLoaded Neural Diving checkpoint: {checkpoint_path}")

    @staticmethod
    def _with_globals(function, replacements):
        """Reuse solver code with private bindings, without patching globals."""
        namespace = dict(function.__globals__)
        namespace.update(replacements)
        clone = FunctionType(
            function.__code__, namespace, function.__name__,
            function.__defaults__, function.__closure__,
        )
        clone.__kwdefaults__ = function.__kwdefaults__
        return clone

    def evaluate(self, env, time_limit, seed, problem_index):
        """Greedily fix the configured fraction of A/X binaries and reuse scoring/logs."""
        # Unwrap the optional prefix-dive decorator; this is a separate policy.
        scorer = inspect.unwrap(env.get_continuous_score.__func__)
        original_solver = scorer.__globals__["warmstart_MILP"]
        build_constraints = original_solver.__globals__["get_constraints"]
        start = time.perf_counter()
        model, objective = build_constraints(env, verbose=False)
        try:
            # Encode the same unrestricted makespan MILP used in training.
            model.setObjective(objective, GRB.MINIMIZE)
            model.update()
            fixings = self.network.greedy_fixings(model, env, coverage=self.coverage)
            assignment_count = sum(name.startswith("A") for name in fixings)
            order_count = sum(name.startswith("X") for name in fixings)
            print(
                f"\t\tNeural Diving c{round(self.coverage * 100)} greedy acceptance, problem {problem_index}: "
                f"fixing {assignment_count}/{env.num_agents * env.num_tasks} "
                f"assignment binaries and "
                f"{order_count}/{env.num_tasks * (env.num_tasks - 1)} "
                "ordering binaries (including zero fixings)."
            )
            for name, value in fixings.items():
                var = model.getVarByName(name)
                if var is None:
                    raise ValueError(f"Unknown variable in neural fixing: {name}")
                if value not in (0, 1):
                    raise ValueError(f"Non-binary fixing for {name}: {value}")
                if not (var.LB <= value <= var.UB):
                    raise ValueError(
                        f"Fixing {name}={value} conflicts with "
                        f"existing bounds [{var.LB}, {var.UB}]"
                    )

                var.LB = value
                var.UB = value

            model.update()

            def fixed_model(*args, **kwargs):
                """Give the original solver this already constructed sub-MILP."""
                return model, objective

            solver = self._with_globals(
                original_solver, {"get_constraints": fixed_model}
            )
            scorer = self._with_globals(scorer, {"warmstart_MILP": solver})
            model_run_time = time.perf_counter() - start
            time_remaining = time_limit - model_run_time
            # An empty schedule supplies no MIP start. evaluation=True ensures
            # the solver is called even though there is no complete schedule.
            _, _, comps = score_with_overhead(
                env, [], scorer=scorer, score_weights=score_weights, time_limit=time_remaining,
                use_heuristics=2, evaluation=True, milp_seeds=[seed],
            )
        finally:
            model.dispose()

        # Keep the CSV schema: completion results occupy the post-solver fields.
        comps["Post Warm-Start Feasible Task Count"] = (
            env.num_tasks if comps.get("Warm-Start Solution Count", 0) else 0
        )
        comps["Warm-Start Accepted"] = "-"
        comps["Solution Find Time"] = comps.get("Solution Found Time", "-")
        # Restricted bounds and optimality certificates are not global ones.
        for key in (
            "Lower Bound from Gurobi After Warm-Start",
            "Warm-Start Optimality Gap",
            "Time Taken to Verify Optimality",
            "DualData",
        ):
            comps[key] = "-"
        return [], model_run_time, comps


def run_evaluation_on_warmstart_models(setting, eval_file_name, time_limit=10, *, selected_model=None):
    # lookup_table = {
    #     'ms+ws+wsr+tr+wt+cp, 14': '91jvyra3',
    #     'ws+wsr+tr+wt+cp, 14': '15l53e47',
    #     'ms+tr+wt+cp, 14': '9ytzem9s',
    #     'tr+wt+cp, 14': 'lhbxlgv4',
    #     'ws+tr+wt+cp, 14': '9eq126in',
    #     'ms+ws+tr+wt+cp, 14': 'pfr1f965',
    #     'ws+wsr+tr+wt+cp, 13': 'dac0g99w',
    #     'ms+ws+wsr+tr+wt+cp, 13': '6d6qtusb',
    #     'tr+wt+cp, 13': '9pkecixv',
    #     'ms+ws+tr+wt+cp, 13': 'iij057c5',
    #     'ms+tr+wt+cp, 13': 'pkys3er9',
    #     'ws+tr+wt+cp, 13': '74ivbges',
    #     'ws+wsr+tr+wt+cp, 12': '0m8s3pse',
    #     'ms+ws+wsr+tr+wt+cp, 12': 'w6e1x9fs',
    #     'tr+wt+cp, 12': '67atqqq0',
    #     'ms+ws+tr+wt+cp, 12': 'yjo44d3d',
    #     'ms+tr+wt+cp, 12': 'ho9bbtgf',
    #     'ws+tr+wt+cp, 12': 'lhd32kyl',
    #     'ws+wsr+tr+wt+cp, 11': 'gc38h6a0',
    #     'tr+wt+cp, 11': 'drza1zsj',
    #     'ms+ws+tr+wt+cp, 11': '2su72q56',
    #     'ws+tr+wt+cp, 11': 'yxnu8pi0',
    #     'ms+tr+wt+cp, 11': '60dh5zlc',
    #     'ms+ws+wsr+tr+wt+cp, 11': 'hzyadn5z',
    #     'ms+ws+wsr+tr+wt+cp, 10': 'q1jut5oc',
    #     'ms+ws+tr+wt+cp, 10': 'fn5eswlt',
    #     'ws+wsr+tr+wt+cp, 10': 'fg1d6553',
    #     'ws+tr+wt+cp, 10': 'dhkbt9i1',
    #     'ms+tr+wt+cp, 10': 'pqtxm3me',
    #     'tr+wt+cp, 10': 'fwx3bvmj'
    # }
    # api = wandb.Api()

    
    # get model, evaluate model, write results to csv file
    seed = _active_config(setting)['seed']
    model_pairs = list(zip(setting['env_ids'], model_configs))
    if selected_model is not None:
        cp_sources = {target: source for source, target in CP_WARMSTART_CONFIGS.items()}
        source = cp_sources.get(selected_model,
                                GNN_VARIANTS.get(selected_model, (selected_model, None))[0])
        training_env = next((env for env, name in model_pairs if name == source),
                            TRAINING_ENV_PREFIX + source)
        model_pairs = [(training_env, source)]
    for env_id, model_config in model_pairs:
        if model_config == 'Gurobi':
            continue # skip the Gurobi baseline, since we are only evaluating the warmstart models here
        print(f"Evaluating model with seed {seed} and env_id {env_id}...")
        if 'neural_diving' in model_config:
            coverage = int(model_config.rsplit('c', 1)[1]) / 100
            checkpoint_path = os.path.join(
                "final_checkpoints",
                f"neural_diving__{'_'.join(env_id.split())}__{seed}"
                f"__bipartite_c{coverage:g}__last.pt",
            )
            model = NeuralDivingEvaluation(checkpoint_path, coverage=coverage)
            run_evaluation(
                model,
                {**setting, 'model_name': 'neural_diving',
                 'gurobi_time_limit': [time_limit]},
                model.checkpoint, seed, f'c{round(coverage * 100)}_greedy', model.wandb_code,
                eval_file_name,
            )
            continue
        file_name = f"{setting['run_name']}__{env_id.replace(' ', '_')}__{setting['head']}__{setting['layers']}__{setting['model_name']}_s{seed}_code.txt"

        # FIXME: Temporary Suspended:
        print(f"Wandb code is in file: {file_name}")
        # read the wandb code from the file
        file_name = os.path.join("final_checkpoints/wandb_access_codes", file_name)
        try:
            with open(file_name, 'r') as f:
                wandb_code = f.read().strip() or '-'
        except FileNotFoundError:
            wandb_code = '-'

        # # FIXME: Replaced with: This allows rerun once the latest run is complete, using the new wandb code in the local file to run it again. This is because the warm-start time reward used to train these models was inaccurate.
        # wandb_code = lookup_table.get(f"{model_config}, {seed}", None)
        # if wandb_code is None:
        #     print(f"\tNo wandb code found for model_config {model_config} and seed {seed}, skipping evaluation for this model configuration and seed...")
        #     continue
        print(f"\tWandb code: {wandb_code}")
        checkpoint = _active_config(setting)['checkpoint']
    
        print(f"\tEvaluating checkpoint {checkpoint}...")
        # load the model from the checkpoint
        model = load_model_from_checkpoint(f"{setting['run_name']}__{env_id.replace(' ', '_')}__{seed}__{setting['model_name']}__{checkpoint:05d}.pt", setting)

        # evaluate the model on the test set and store the results in a csv file
        if selected_model is None or selected_model == model_config:
            run_evaluation(model, setting, checkpoint, seed, model_config, wandb_code, eval_file_name)
        if (model_config in CP_WARMSTART_CONFIGS
                and selected_model in (None, CP_WARMSTART_CONFIGS[model_config])):
            run_cp_warmstart_evaluation(
                model, setting, checkpoint, seed, CP_WARMSTART_CONFIGS[model_config],
                wandb_code, eval_file_name, time_limit=time_limit,
            )
        if setting['model_name'] == 'hgt_edge_resnet_v3':
            fractions = NEURAL_DIVE_MODES.get(model_config, []) if selected_model is None else []
            if selected_model in GNN_VARIANTS:
                fractions = [GNN_VARIANTS[selected_model][1]]
            for fraction in fractions:
                run_evaluation(
                    model, setting, checkpoint, seed,
                    f"dive_{model_config}_{round(fraction * 100):02d}",
                    wandb_code, eval_file_name, neural_dive_fraction=fraction,
                )
            

def run_evaluation(model, setting, checkpoint, seed, model_config, wandb_code, eval_file_name, *, neural_dive_fraction=None):
    time_limit = _active_config(setting)['time_limit']
    already_run_problem_indices = completed_problem_indices(
        eval_file_name, {
            'Environment': setting['env'], 'Model Name': setting['model_name'],
            'Configuration': model_config, 'Seed': seed, 'Wandb Hash': wandb_code,
            'Checkpoint': checkpoint, 'Model Time Limit': time_limit,
        },
        allow_legacy_gnn_budget=True,
    )

    # Run evaluation on the test set and store the results in a csv file
    for problem_index in range(setting['env_eval_start_index'], setting['env_eval_start_index'] + setting['number_of_problems_to_evaluate']):
        print(f"\t\tEvaluating problem index {problem_index}...")
        # Check if the results for this problem index already exist in the csv file, and if so, skip the evaluation for this 
        if problem_index in already_run_problem_indices:
            
            print(f"\t\tSkipping {model_config}, problem {problem_index}: matching checkpoint/seed/time-limit results already exist in {eval_file_name}")
            continue

        env = load_environment(setting['env_folder'], setting['env'], problem_index)

        obs = env.reset()[0]

        if isinstance(model, NeuralDivingEvaluation):
            schedule, model_run_time, comps = model.evaluate(
                env, time_limit, seed, problem_index,
            )
        else:
            start = time.perf_counter()
            with torch.no_grad():
                schedule = model.get_action_and_memory(obs, greedy=True)[0]
            end = time.perf_counter()
            model_run_time = end - start

            time_remaining = max(0.0, time_limit - model_run_time)
            start_time = time.perf_counter()
            reward, step_penalties, comps = score_with_overhead(env, schedule, score_weights=score_weights, time_limit=time_remaining, use_heuristics=2, evaluation=True, neural_dive_fraction=neural_dive_fraction)
            end_time = time.perf_counter()

        evaluation_results = [
            setting['env'], # Environment # Index: 0
            setting['model_name'], # Model Name # Index: 1
            model_config, # Model Configuration # Index: 2
            seed, # Seed # Index: 3
            wandb_code, # Wandb Hash # Index: 4
            checkpoint, # Checkpoint # Index: 5
            problem_index, # Problem Index # Index: 6
            time_limit, # Full evaluation budget, used to identify resumable results.
            comps['Feasible Task Count'], # Feasible Task Count
            comps['Total Task Count'], # Total Task Count
            comps['Makespan'], # Makespan
            comps['Max Makespan'], # Max Makespan
            model_run_time, # Model Run Time
            '-', # Time Limit Hit for Gurobi, which is 1 if the model hit the time limit during evaluation, else 0. For models that are not Gurobi, this column can be set to 0 or '-'
            comps['Warm-Start Accepted'] if 'Warm-Start Accepted' in comps else '-', # Warm-Start Accepted
            comps.get('Post Warm-Start Feasible Task Count', '-'),
            comps['Warm-Start Objective'] if 'Warm-Start Objective' in comps else '-', #Post Warm-Start Makespan
            comps['Warm-Start Model Run Time'] if 'Warm-Start Model Run Time' in comps else '-', # Warm-Start Model Run Time
            comps['Warm-Start Max Time Limit'] if 'Warm-Start Max Time Limit' in comps else '-', # Warm-Start Max Time Limit
            comps['Warm-Start Max Time Limit Hit'] if 'Warm-Start Max Time Limit Hit' in comps else '-', # Warm-Start Max Time Limit Hit
            comps['Root Time'] if 'Root Time' in comps else '-', # Root Time
            comps['Branch and Bound Time'] if 'Branch and Bound Time' in comps else '-', # Branch and Bound Time
            comps['Number of Branch and Bound Nodes Explored'] if 'Number of Branch and Bound Nodes Explored' in comps else '-', # Number of Branch and Bound Nodes Explored
            comps['Solution Find Time'] if 'Solution Find Time' in comps else '-', # Solution Find Time
            comps['Time Taken to Verify Optimality'] if 'Time Taken to Verify Optimality' in comps else '-', # Time Taken to Verify Optimality
            comps['Upper Bound from Gurobi After Warm-Start'] if 'Upper Bound from Gurobi After Warm-Start' in comps else '-', # Upper Bound from Gurobi After Warm-Start
            comps['Lower Bound from Gurobi After Warm-Start'] if 'Lower Bound from Gurobi After Warm-Start' in comps else '-', # Lower Bound from Gurobi After Warm-Start
            comps['Warm-Start Optimality Gap'] if 'Warm-Start Optimality Gap' in comps else '-', # Warm-Start Optimality Gap
            comps['Warm-Start Solution Count'] if 'Warm-Start Solution Count' in comps else '-', # Warm-Start Solution Count
            schedule_to_string(schedule), # Pre-Warmstart Schedule
            schedule_to_string(comps['Post-Warmstart Schedule']) if 'Post-Warmstart Schedule' in comps else '-', # Post-Warmstart Schedule
            
            # "Primal Integral Reward": info['PrimalIntegral'] if info is not None and 'PrimalIntegral' in info and info['PrimalIntegral'] is not None else '-' # the primal integral of the warm-start optimization, which measures the quality of solutions found over time and can provide insight into how quickly good solutions were found during the optimization process.

            # # info["PrimalIntegralReward_NonNormalized"] = primal_integral_reward_non_normalized
            # # info["PrimalIntegralUpperBound"] = primal_integral_upper_bound
            # "Primal Integral Non-Normalized": info['PrimalIntegral'] if info is not None and 'PrimalIntegral' in info and info['PrimalIntegral'] is not None else '-',
            # "Primal Integral Upper Bound": info["ObjBound"] if info is not None and "ObjBound" in info and info['ObjBound'] is not None else '-'


            # # PrimalData and DualData can also be added if needed for further analysis of the optimization process, such as understanding the convergence behavior and the quality of the bounds over time.
            # "PrimalData": list_of_tuples_to_string(info['PrimalData']) if info is not None and 'PrimalData' in info and info['PrimalData'] is not None else '-',
            # "DualData": list_of_tuples_to_string(info['DualData']) if info is not None and 'DualData' in info and info['DualData'] is not None else '-'

            # "Primal Integral Reward": 
            comps['Primal Integral Reward'] if 'Primal Integral Reward' in comps else '-', # the primal integral of the warm-start optimization, which measures the quality of solutions found over time and can provide insight into how quickly good solutions were found during the optimization process.
            # "Primal Integral Non-Normalized": 
            comps['Primal Integral Non-Normalized'] if 'Primal Integral Non-Normalized' in comps else '-',
            # "Primal Integral Upper Bound":
            comps['Primal Integral Upper Bound'] if 'Primal Integral Upper Bound' in comps else '-',
            # "Primal Data":
            comps['PrimalData'] if 'PrimalData' in comps else '-', # PrimalData can also be added if needed for further analysis of the optimization process, such as understanding the convergence behavior and the quality of the bounds over time.
            # "Dual Data":
            comps['DualData'] if 'DualData' in comps else '-', # DualData can also be added if needed for further analysis of the optimization process, such as understanding the convergence behavior and the quality of the bounds over time.
        ]
        # append the results to the csv file
        evaluation_results.extend(comps.get(column, '') for column in OVERHEAD_COLUMNS)
        lock = FileLock(f"{eval_file_name}.lock", timeout=10)
        with lock:
            with open(eval_file_name, 'a') as f:
                f.write(','.join(map(str, evaluation_results)) + '\n')
            lock.release()  # Release the lock after writing to the CSV file

def validate_and_fix_header(file_path, expected_header):
    temp_file = file_path + ".tmp"
    needs_update = False

    # lock = FileLock(f"{file_path}.lock")  # Create a lock file for the CSV file
    # with lock:  # Acquire the lock before reading/writing to the CSV file
    with open(file_path, 'r', newline='', encoding='utf-8') as fin:
        reader = csv.reader(fin)
        try:
            actual_header = next(reader)
        except StopIteration:
            # File is empty, just write the header
            actual_header = []

        if actual_header != expected_header:
            unknown = [column for column in actual_header if column not in expected_header]
            if unknown:
                raise ValueError(f'Cannot rewrite CSV with unknown columns: {unknown}')
            needs_update = True
            
            with open(temp_file, 'w', newline='', encoding='utf-8') as fout:
                writer = csv.writer(fout)
                writer.writerow(expected_header)
                # Copy the rest of the original file
                for row in reader:
                    saved = dict(zip(actual_header, row))
                    writer.writerow(saved.get(column, '') for column in expected_header)
    if needs_update:
        os.replace(temp_file, file_path)
        print("Header updated.")
    else:
        if os.path.exists(temp_file):
            os.remove(temp_file)
        print("Header is correct.")
    # lock.release()  # Release the lock after updating the header

import argparse


def _positive_time_limit(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError('time limit must be finite and positive')
    return value


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description='Evaluate scheduling models and save CSV results.')
    parser.add_argument('--setting', default='default', help='Retained for command compatibility.')
    target = parser.add_mutually_exclusive_group()
    target.add_argument('--index', type=int, help='Existing configuration index; 0 lists configurations.')
    target.add_argument('--problem-index', type=int, help='Evaluate one instance directly, with --env.')
    parser.add_argument('--env', choices=[*setting['envs_data'], ENV_640],
                        help='Direct evaluation environment; does not change legacy indices.')
    choices = sorted(set(BASELINE_MODELS) | set(model_configs) | set(GNN_VARIANTS)
                     | set(CP_WARMSTART_CONFIGS.values())
                     | {'neural_diving_c33', 'neural_diving_c50', 'neural_diving_c67'})
    parser.add_argument('--model', choices=choices,
                        help='Run exactly this model, without automatic companion variants.')
    parser.add_argument('--seed', type=int, help='Override the selected configuration/model seed.')
    parser.add_argument('--time-limit', type=_positive_time_limit,
                        help='Override the full solve budget in seconds (640 default: 43200).')
    args = parser.parse_args(argv)
    if args.index is not None and args.index < 0:
        parser.error('--index must be nonnegative')
    if args.seed is not None and args.seed < 0:
        parser.error('--seed must be nonnegative')
    if args.env is not None or args.problem_index is not None:
        if args.env is None or args.problem_index is None:
            parser.error('direct evaluation requires both --env and --problem-index')
        if args.index is not None:
            parser.error('--env cannot be combined with --index')
        if args.problem_index < 1:
            parser.error('--problem-index must be positive')
        if args.model is None or args.seed is None:
            parser.error('direct evaluation requires --model and --seed')
    elif any(value is not None for value in (args.model, args.seed, args.time_limit)):
        if args.index is None or args.index == 0:
            parser.error('overrides require a positive --index or direct --env/--problem-index')
    return args


def build_configurations(setting):
    """Keep the original environment/chunk/seed ordering and index numbers."""
    configurations = []
    for env_name, env_config in setting['envs_data'].items():
        for start_index, number_of_problems, suffix in zip(
                env_config['start_indices'], env_config['number_of_problems_to_evaluate'],
                env_config['suffix']):
            for time_limit in env_config['warm-start_time_limit']:
                for checkpoint in env_config['checkpoints']:
                    for i in range(0, number_of_problems, env_config['parallelize_every']):
                        for seed in setting['seeds']:
                            configurations.append({
                                'env': env_name,
                                'start_index': start_index + i,
                                'number_of_problems_to_evaluate': min(
                                    env_config['parallelize_every'], number_of_problems - i),
                                'checkpoint': checkpoint,
                                'seed': seed,
                                'suffix': suffix,
                                'time_limit': time_limit,
                            })
    return configurations


def select_configuration(arguments, setting):
    if arguments.env is not None:
        env_config = setting['envs_data'].get(arguments.env)
        selected = {
            'env': arguments.env, 'start_index': arguments.problem_index,
            'number_of_problems_to_evaluate': 1,
            'checkpoint': env_config['checkpoints'][0] if env_config else 2000,
            'seed': arguments.seed, 'suffix': None,
            'time_limit': (env_config['warm-start_time_limit'][0]
                           if env_config else 43200),
        }
    else:
        configurations = build_configurations(setting)
        if not 1 <= arguments.index <= len(configurations):
            raise ValueError(f'--index must be between 1 and {len(configurations)}')
        selected = dict(configurations[arguments.index - 1])
    if arguments.seed is not None:
        selected['seed'] = arguments.seed
    if arguments.time_limit is not None:
        selected['time_limit'] = arguments.time_limit
    return selected


def run_eval_all(setting, env_id, i, config, *, selected_model=None):
    # Copy runtime overrides so a targeted job cannot alter default settings.
    setting = dict(setting)
    setting.update({
        'number_of_problems_to_evaluate': config['number_of_problems_to_evaluate'],
        'env': env_id, 'env_eval_start_index': config['start_index'],
        'seeds': [config['seed']], '_evaluation_config': dict(config),
    })
    eval_file_name = f"{setting['store_location_prefix']}{env_id}"
    if config['suffix']:
        eval_file_name += f"_{config['suffix']}"
    eval_file_name += '.csv'
    os.makedirs(os.path.dirname(eval_file_name) or '.', exist_ok=True)
    with FileLock(f'{eval_file_name}.lock', timeout=10):
        if not os.path.exists(eval_file_name) or os.stat(eval_file_name).st_size == 0:
            with open(eval_file_name, 'w', newline='') as stream:
                csv.writer(stream).writerow(csv_data)
        else:
            validate_and_fix_header(eval_file_name, csv_data)

    if selected_model is not None:
        print(f"Evaluating only {selected_model}, seed {config['seed']}, "
              f"environment {env_id}, budget {config['time_limit']}s")
        if selected_model in BASELINE_MODELS:
            baseline, fraction = BASELINE_MODELS[selected_model]
            kwargs = {} if fraction is None else {'neural_dive_fraction': fraction}
            run_baseline(setting, eval_file_name, baseline,
                         time_limit=config['time_limit'], **kwargs)
        else:
            run_evaluation_on_warmstart_models(
                setting, eval_file_name, time_limit=config['time_limit'],
                selected_model=selected_model,
            )
    else:
        # Preserve the legacy default suite and its order.
        for baseline in ('Gurobi', 'Gurobi_Empty_w_Heuristics',
                         'Gurobi_Empty_wo_Heuristics', 'CP-SAT', 'Improved EDF'):
            run_baseline(setting, eval_file_name, baseline, time_limit=config['time_limit'])
        for fraction in (0.33, 0.67):
            run_baseline(setting, eval_file_name, 'Improved EDF',
                         time_limit=config['time_limit'], neural_dive_fraction=fraction)
        run_evaluation_on_warmstart_models(setting, eval_file_name, time_limit=config['time_limit'])
    return eval_file_name


def sort_evaluation_results(eval_file_name):
    with FileLock(f'{eval_file_name}.lock', timeout=10):
        df = pd.read_csv(eval_file_name)
        df.sort_values(by=df.columns.tolist(), inplace=True)
        df.drop_duplicates(subset=[
            'Environment', 'Model Name', 'Configuration', 'Seed', 'Wandb Hash',
            'Checkpoint', 'Problem Index', 'Model Time Limit',
        ], keep='last', inplace=True)
        # Stopping a worker while sorting must not truncate already saved rows.
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                    mode='w', dir=os.path.dirname(eval_file_name) or '.',
                    prefix='.warmstart-results-', suffix='.csv', delete=False) as stream:
                temp_path = stream.name
                df.to_csv(stream, index=False)
            os.replace(temp_path, eval_file_name)
        finally:
            if temp_path is not None and os.path.exists(temp_path):
                os.remove(temp_path)


def main(argv=None):
    arguments = parse_arguments(argv)
    if arguments.env is None and arguments.index in (None, 0):
        configurations = build_configurations(setting)
        os.makedirs('evaluation_results', exist_ok=True)
        with open('evaluation_results/evaluation_configurations.txt', 'w') as stream:
            for i, item in enumerate(configurations, 1):
                stream.write(f'Configuration {i}: {item}\n')
        print(f'Listed {len(configurations)} configurations; use --index to evaluate one.')
        return 0
    try:
        selected = select_configuration(arguments, setting)
    except ValueError as error:
        print(str(error), file=sys.stderr)
        return 2
    eval_file_name = run_eval_all(
        setting, selected['env'], arguments.index, selected,
        selected_model=arguments.model,
    )
    sort_evaluation_results(eval_file_name)
    return 0


if __name__ == '__main__':
    sys.exit(main())
