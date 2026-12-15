"""Run with: python -m unittest unit_tests.test_cp_solver -v.

Solver checks use only OR-Tools. MILP parity and full evaluation integration
checks additionally require the project's normal evaluation dependencies.
"""

import contextlib
import csv
import importlib
import io
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, mock_open, patch

from ortools.sat.python import cp_model

from solvers.cp_solver import (
    _add_schedule_hints,
    _integer_coefficients,
    _primal_integrals,
    get_constraints,
    solve_with_CP,
)


def problem():
    return SimpleNamespace(
        deadline=100.25, num_agents=2, num_tasks=3,
        tasks=[SimpleNamespace(start_time=start, end_time=90.8)
               for start in (0, 1.3, 0)],
        agents=[SimpleNamespace(max_capacity=2.5) for _ in range(2)],
        wait_time_constraints={2: [(0, 2.1)]},
        _get_duration=lambda a, j: [[3.2, 4, 2], [4, 2.3, 5]][a][j],
        _get_cost=lambda a, j: 1.2,
        _get_agent_task_travel_time=lambda a, j: [[1.2, 2.2, 3.1], [2, 1, .2]][a][j],
        _get_task_task_travel_time=lambda a, j, k: abs(j - k) + .1,
    )


class CPSolverTests(unittest.TestCase):
    def test_partial_hint_encoding_matches_milp_start(self):
        model, _, assignment, order, starts, finishes = get_constraints(problem())
        constraint_count = len(model.proto.constraints)
        _add_schedule_hints(model, assignment, order, [(2, 1), (1, 0), (0, 1)])
        hints = dict(zip(model.proto.solution_hint.vars, model.proto.solution_hint.values))
        self.assertEqual({model.proto.variables[i].name: value for i, value in hints.items()}, {
            'A002003': 1, 'X000003': 1,
            'A001002': 1, 'X000002': 1,
            'A002001': 1, 'X000001': 1, 'X003001': 1,
        })
        self.assertEqual(len(model.proto.constraints), constraint_count)
        self.assertFalse(set(hints) & {v.index for v in (*starts.values(), *finishes.values())})
        self.assertEqual(model.validate(), '')

    def test_soft_hints_can_change_infeasible_assignments_and_orders_without_repair(self):
        cold = solve_with_CP(problem(), time_limit=2)
        # All three tasks on agent zero exceed capacity; the reverse order also
        # conflicts with task 2's prerequisite. Neither prediction may be fixed.
        hints = [(2, 0), (1, 0), (0, 0)]
        solver = cp_model.CpSolver()
        default_conflict_limit = solver.parameters.hint_conflict_limit
        with patch('solvers.cp_solver.cp_model.CpSolver', return_value=solver):
            result = solve_with_CP(problem(), time_limit=2, seed=12,
                                   hint_schedule=hints)
        self.assertFalse(solver.parameters.repair_hint)
        self.assertFalse(solver.parameters.fix_variables_to_their_hinted_value)
        self.assertEqual(solver.parameters.hint_conflict_limit, default_conflict_limit)
        self.assertEqual(solver.parameters.random_seed, 12)
        self.assertEqual(solver.parameters.num_search_workers, 1)
        self.assertEqual(result[1], cp_model.OPTIMAL)
        self.assertEqual(result[2], cold[2])
        self.assertTrue(any(agent != 0 for _, agent in result[3]))
        tasks = [task for task, _ in result[3]]
        self.assertLess(tasks.index(0), tasks.index(2))

    def test_empty_and_partial_hints(self):
        for hints in (None, [], [(0, 0)]):
            with self.subTest(hints=hints):
                solver = cp_model.CpSolver()
                with patch('solvers.cp_solver.cp_model.CpSolver', return_value=solver):
                    result = solve_with_CP(problem(), time_limit=2, hint_schedule=hints)
                self.assertFalse(solver.parameters.repair_hint)
                self.assertTrue(result[0])
                self.assertEqual(result[2], 11)

    def test_invalid_hints_fail_before_model_construction(self):
        for hints in (1, [1], [(0,)], [(0, 0, 0)], [(0.0, 0)], [(0, True)],
                      [(-1, 0)], [(3, 0)], [(0, 2)], [(0, 0), (0, 1)]):
            with self.subTest(hints=hints), \
                 patch('solvers.cp_solver.get_constraints') as build, \
                 self.assertRaises(ValueError):
                try:
                    solve_with_CP(problem(), hint_schedule=hints)
                finally:
                    build.assert_not_called()

    def test_hinted_timeout_and_infeasible_problem(self):
        result = solve_with_CP(problem(), time_limit=0, hint_schedule=[(0, 0)])
        self.assertFalse(result[0])
        self.assertEqual(result[1], cp_model.UNKNOWN)
        self.assertIsNone(result[3])
        self.assertTrue(result[5]['timelimit_hit'])
        self.assertEqual(result[5]['PrimalData'], [])
        env = problem()
        env.agents = [SimpleNamespace(max_capacity=0) for _ in range(2)]
        self.assertEqual(solve_with_CP(env, time_limit=2, hint_schedule=[(0, 0)])[1],
                         cp_model.INFEASIBLE)
        solver = cp_model.CpSolver()
        solver.parameters.cp_model_presolve = False
        solver.parameters.stop_after_first_solution = True
        with patch('solvers.cp_solver.cp_model.CpSolver', return_value=solver):
            result = solve_with_CP(problem(), time_limit=2, hint_schedule=[(0, 0)])
        self.assertTrue(result[0])
        self.assertEqual(len(result[3]), 3)
        self.assertGreaterEqual(result[5]['SolCount'], 1)

    def test_optimal_cold_solve_and_histories(self):
        env = problem()
        model = get_constraints(env)[0]
        self.assertFalse(model.proto.solution_hint.vars)
        feasible, status, objective, schedule, duration, info = solve_with_CP(env, time_limit=2)
        self.assertTrue(feasible)
        self.assertEqual(status, cp_model.OPTIMAL)
        self.assertEqual({task for task, _ in schedule}, set(range(env.num_tasks)))
        self.assertLess([j for j, _ in schedule].index(0), [j for j, _ in schedule].index(2))
        for agent in range(env.num_agents):
            self.assertLessEqual(sum(env._get_cost(agent, j) for j, a in schedule if a == agent),
                                 env.agents[agent].max_capacity)
        self.assertEqual(info['ObjBound'], objective)
        self.assertEqual(info['MIPGap'], 0)
        self.assertFalse(info['timelimit_hit'])
        self.assertGreaterEqual(info['SolCount'], 1)
        for key in ('PrimalData', 'DualData'):
            self.assertTrue(info[key])
            self.assertTrue(all(0 <= t <= duration for t, _ in info[key]))
            self.assertEqual(info[key], sorted(info[key]))
        self.assertEqual(info['PrimalData'][-1][1], objective)
        self.assertEqual(info['DualData'][-1][1], objective)
        self.assertAlmostEqual(info['verification_time'] + info['optimal_found_t'], duration)

    def test_fractional_time_and_capacity(self):
        env = problem()
        env.num_agents = env.num_tasks = 1
        env.agents = [SimpleNamespace(max_capacity=1.19)]
        env.tasks = [SimpleNamespace(start_time=1.1, end_time=6.1)]
        env.wait_time_constraints = {}
        # Integer start >= 2, integer finish >= start + ceil(3.2) = 6.
        self.assertEqual(solve_with_CP(env, time_limit=2)[1], cp_model.INFEASIBLE)
        env.agents[0].max_capacity = 1.2
        self.assertEqual(solve_with_CP(env, time_limit=2)[2], 6)
        env.tasks[0].end_time = 5.9
        self.assertEqual(solve_with_CP(env, time_limit=2)[1], cp_model.INFEASIBLE)
        self.assertEqual(_integer_coefficients([1.25, .5, 2.5]), [5, 2, 10])

    def test_dictionary_waits_and_tied_starts(self):
        env = problem()
        env.wait_time_constraints = {2: [{'prerequisite': 0, 'wait_time': 2.1}]}
        tuple_result = solve_with_CP(problem(), time_limit=2)
        self.assertEqual(solve_with_CP(env, time_limit=2)[2], tuple_result[2])
        env.num_agents = env.num_tasks = 2
        env.agents = [SimpleNamespace(max_capacity=1) for _ in range(2)]
        env.tasks = env.tasks[:2]
        env.wait_time_constraints = {0: [(1, 0)]}
        env._get_duration = lambda a, j: 0
        env._get_cost = lambda a, j: 1
        env._get_agent_task_travel_time = lambda a, j: 0
        env._get_task_task_travel_time = lambda a, j, k: 0
        self.assertEqual([j for j, _ in solve_with_CP(env, time_limit=2)[3]], [1, 0])

    def test_timeout_without_incumbent_and_infeasibility(self):
        feasible, status, objective, schedule, _, info = solve_with_CP(problem(), time_limit=0)
        self.assertFalse(feasible)
        self.assertEqual(status, cp_model.UNKNOWN)
        self.assertIsNone(objective)
        self.assertIsNone(schedule)
        self.assertTrue(info['timelimit_hit'])
        self.assertIsNone(info['verification_time'])
        self.assertEqual(info['PrimalData'], [])
        self.assertEqual(info['PrimalIntegralReward'], 0)
        env = problem()
        env.wait_time_constraints = {0: [(1, 1)], 1: [(0, 1)]}
        feasible, status, _, _, _, info = solve_with_CP(env, time_limit=2)
        self.assertFalse(feasible)
        self.assertEqual(status, cp_model.INFEASIBLE)
        self.assertFalse(info['timelimit_hit'])

    def test_timeout_with_incumbent_preserves_solution(self):
        real_solver = cp_model.CpSolver

        def first_solution_solver():
            solver = real_solver()
            solver.parameters.cp_model_presolve = False
            solver.parameters.stop_after_first_solution = True
            return solver

        with patch('solvers.cp_solver.cp_model.CpSolver', side_effect=first_solution_solver):
            feasible, status, _, schedule, _, info = solve_with_CP(problem(), time_limit=2)
        self.assertTrue(feasible)
        self.assertEqual(status, cp_model.FEASIBLE)
        self.assertEqual(len(schedule), 3)
        self.assertIsNone(info['verification_time'])

    def test_invalid_model_and_budget_are_errors(self):
        for budget in (-1, math.inf, math.nan):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                solve_with_CP(problem(), time_limit=budget)
        env = problem()
        env._get_cost = lambda a, j: 10**20
        with self.assertRaisesRegex(ValueError, 'Invalid CP-SAT model'):
            solve_with_CP(env, time_limit=1)

    def test_integrals_use_previous_incumbent_until_improvement(self):
        normalized, area, maximum = _primal_integrals([(2, 90), (5, 70)], 100, 10)
        self.assertEqual(area, 3 * 10 + 5 * 30)
        self.assertEqual(normalized, 180)
        self.assertEqual(maximum, 1000)
        self.assertEqual(_primal_integrals([], 100, 10), (0, 0, 1000))


class MILPParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import gurobipy as gp
        except ImportError as error:
            raise unittest.SkipTest(f'Gurobi parity unavailable: {error}')
        try:
            cls.gp = gp
            cls.environment = gp.Env(empty=True)
            cls.environment.setParam('OutputFlag', 0)
            cls.environment.start()
            cls.milp = importlib.import_module('solvers.milp_solver')
        except gp.GurobiError as error:
            raise unittest.SkipTest(f'Gurobi parity unavailable: {error}')

    @classmethod
    def tearDownClass(cls):
        cls.environment.dispose()

    def test_constraint_parity(self):
        envs = [problem(), problem(), problem(), problem()]
        envs[1].wait_time_constraints = {2: [{'prerequisite': 0, 'wait_time': 2.1}]}
        envs[2].agents = [SimpleNamespace(max_capacity=.5) for _ in range(2)]
        # Here inactive fractional big-M constraints can still bind.
        envs[3].deadline = .5
        envs[3].num_tasks = 1
        envs[3].tasks = [SimpleNamespace(start_time=0, end_time=12)]
        envs[3].wait_time_constraints = {}
        envs[3]._get_duration = lambda a, j: 1 if a == 0 else 10
        for env in envs:
            with self.subTest(deadline=env.deadline, waits=env.wait_time_constraints):
                model, objective = self.milp.get_constraints(env, e1=self.environment)
                try:
                    model.setObjective(objective, self.gp.GRB.MINIMIZE)
                    model.Params.Threads = 1
                    model.optimize()
                    feasible, status, cp_objective, _, _, _ = solve_with_CP(env, time_limit=2)
                    self.assertEqual(feasible, model.SolCount > 0)
                    if feasible:
                        self.assertEqual(status, cp_model.OPTIMAL)
                        self.assertAlmostEqual(cp_objective, model.ObjVal)
                finally:
                    model.dispose()


class CPEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.evaluation = importlib.import_module('evaluation.evaluate_warmstart')

    def setUp(self):
        # These tests explicitly enable the variants they exercise, independently
        # of which variants are enabled for the user's current experiment.
        variants = patch.object(self.evaluation, 'CP_WARMSTART_CONFIGS',
                                {'ws': 'cp_ws', 'ms': 'cp_ms', 'primal_accept': 'cp_primal'})
        variants.start()
        self.addCleanup(variants.stop)

    def warmstart_fixture(self):
        env = problem()
        raw = [(0, 0), (1, 0), (2, 0)]
        penalties = [0, 1, 0]
        env.reset = Mock(return_value=({'observation': True}, {}))
        env.get_continuous_score = Mock(return_value=(0, [penalties], {
            'Feasible Task Count': 2, 'Makespan': '-',
        }))
        env.greedy_feasible_subsequence_from_schedule = Mock(return_value=[raw[0], raw[2]])
        model = Mock()
        model.get_action_and_memory.return_value = (raw, None)
        setting = {'env': 'cp_test', 'env_folder': '-', 'model_name': 'hgt_edge_resnet_v3',
                   'env_eval_start_index': 1, 'number_of_problems_to_evaluate': 1}
        return env, model, setting, raw, penalties

    def test_warmstart_filter_is_excluded_from_budget_and_trace_offsets(self):
        evaluation = self.evaluation
        env, model, setting, raw, penalties = self.warmstart_fixture()
        result = list(solve_with_CP(problem(), time_limit=2))
        result[2], result[4] = 70, 5
        result[5].update(ObjVal=70, ObjBound=70, optimal_found_t=4, verification_time=1,
                         PrimalData=[(1, 90), (4, 70)], DualData=[(0, 0), (4, 70)])
        clock = [100.0]

        def advance(seconds, result):
            clock[0] += seconds
            return result

        model.get_action_and_memory.side_effect = lambda *args, **kwargs: advance(2, (raw, None))
        scoring_result = env.get_continuous_score.return_value
        env.get_continuous_score.side_effect = lambda *args, **kwargs: advance(20, scoring_result)
        kept = env.greedy_feasible_subsequence_from_schedule.return_value
        env.greedy_feasible_subsequence_from_schedule.side_effect = lambda *args, **kwargs: advance(30, kept)
        with patch.object(evaluation.time, 'perf_counter', side_effect=lambda: clock[0]), \
             patch.object(evaluation, 'solve_with_CP', return_value=result) as solve, \
             patch('scheduling.environment.warmstart_MILP', side_effect=AssertionError('No Gurobi')), \
             contextlib.redirect_stdout(io.StringIO()):
            row = dict(zip(evaluation.csv_data, evaluation.cp_warmstart_row(
                model, setting, env, 1, 12, 2000, 'cp_ws', 'run-id', 10)))
        env.get_continuous_score.assert_called_once_with(
            raw, score_weights=evaluation.score_weights, skip_warmstart=True)
        env.greedy_feasible_subsequence_from_schedule.assert_called_once_with(
            raw, step_penalties=penalties)
        # Fifty seconds of simulated scoring/filtering cannot reduce CP's
        # budget, inflate Model Run Time, or shift its incumbent/bound traces.
        self.assertEqual(clock[0], 152)
        solve.assert_called_once_with(env, time_limit=8, seed=12,
                                      hint_schedule=[raw[0], raw[2]])
        self.assertEqual(row['Configuration'], 'cp_ws')
        self.assertEqual(row['Model Name'], setting['model_name'])
        self.assertEqual(row['Wandb Hash'], 'run-id')
        self.assertEqual(row['Checkpoint'], 2000)
        self.assertEqual(row['Model Time Limit'], 10)
        self.assertEqual(row['Model Run Time'], 2)
        self.assertEqual(row['Warm-Start Model Run Time'], 5)
        self.assertEqual(row['Warm-Start Max Time Limit'], 8)
        self.assertEqual(row['Feasible Task Count'], 2)
        self.assertEqual(row['Post Warm-Start Feasible Task Count'], 3)
        self.assertEqual(row['Pre-Warmstart Schedule'], '0@0;1@0;2@0')
        self.assertEqual(row['Post Warm-Start Makespan'], 70)
        self.assertEqual(row['Solution Find Time'], 6)
        self.assertEqual(row['Time Taken to Verify Optimality'], 1)
        self.assertEqual(row['Primal Data'], '3.0:90_6.0:70')
        self.assertEqual(row['Dual Data'], '2.0:0_6.0:70')
        for key in ('Warm-Start Accepted', 'Root Time', 'Branch and Bound Time',
                    'Number of Branch and Bound Nodes Explored'):
            self.assertEqual(row[key], '-')
        self.assertAlmostEqual(row['Primal Integral Reward Non-Normalized'],
                               3 * (env.deadline - 90) + 4 * (env.deadline - 70))
        from evaluation_results.metrics import normalized_incumbent_improvement, primal_dual_integral
        import pandas as pd
        series = pd.Series(row)
        self.assertAlmostEqual(normalized_incumbent_improvement(series) * 1000,
                               row['Primal Integral Reward'])
        self.assertGreaterEqual(primal_dual_integral(series), 0)

    def test_exhausted_inference_budget_never_starts_unlimited_search(self):
        evaluation = self.evaluation
        env, model, setting, _, _ = self.warmstart_fixture()
        result = solve_with_CP(problem(), time_limit=0)
        with patch.object(evaluation.time, 'perf_counter', side_effect=[100, 112]), \
             patch.object(evaluation, 'solve_with_CP', return_value=result) as solve, \
             contextlib.redirect_stdout(io.StringIO()):
            row = dict(zip(evaluation.csv_data, evaluation.cp_warmstart_row(
                model, setting, env, 1, 10, 2000, 'cp_ms', '-', 10)))
        self.assertEqual(solve.call_args.kwargs['time_limit'], 0)
        self.assertEqual(row['Post Warm-Start Feasible Task Count'], 0)
        self.assertEqual(row['Post-Warmstart Schedule'], '-')
        self.assertEqual(row['Time Limit Hit'], 1)
        self.assertEqual(row['Primal Integral Reward'], 0)
        self.assertEqual(row['Primal Integral Upper Bound'], env.deadline * 10)

    def test_warmstart_resume_exact_metadata_and_budget(self):
        evaluation = self.evaluation
        env, model, setting, _, _ = self.warmstart_fixture()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'results.csv'
            with path.open('w', newline='') as stream:
                csv.writer(stream).writerow(evaluation.csv_data)
            with patch.object(evaluation, 'load_environment', return_value=env), \
                 patch.object(evaluation, 'solve_with_CP', wraps=solve_with_CP) as solve, \
                 patch('scheduling.environment.warmstart_MILP', side_effect=AssertionError('No Gurobi')), \
                 contextlib.redirect_stdout(io.StringIO()):
                for budget, mode, code, checkpoint, seed, architecture, environment in (
                        (2, 'cp_ws', 'id', 2000, 10, 'hgt', 'cp_test'),
                        (2, 'cp_ws', 'id', 2000, 10, 'hgt', 'cp_test'),
                        (3, 'cp_ws', 'id', 2000, 10, 'hgt', 'cp_test'),
                        (2, 'cp_ms', 'id', 2000, 10, 'hgt', 'cp_test'),
                        (2, 'cp_ws', 'id-extra', 2000, 10, 'hgt', 'cp_test'),
                        (2, 'cp_ws', 'id', 200, 10, 'hgt', 'cp_test'),
                        (2, 'cp_ws', 'id', 2000, 11, 'hgt', 'cp_test'),
                        (2, 'cp_ws', 'id', 2000, 10, 'hgt-other', 'cp_test'),
                        (2, 'cp_ws', 'id', 2000, 10, 'hgt', 'cp_test-other')):
                    evaluation.run_cp_warmstart_evaluation(
                        model, {**setting, 'model_name': architecture, 'env': environment},
                        checkpoint, seed, mode, code, str(path), time_limit=budget)
                self.assertEqual(solve.call_count, 8)
            with path.open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 8)
            self.assertTrue(all(None not in row and None not in row.values() for row in rows))
            self.assertTrue(all(row['Post Warm-Start Feasible Task Count'] == '3' for row in rows))

    def test_registers_cp_variants_with_source_checkpoint_metadata(self):
        evaluation = self.evaluation
        sources = ['ws', 'ms', 'primal_accept']
        setting = {'env_ids': sources, 'run_name': 'pg', 'head': 1, 'layers': 4,
                   'model_name': 'hgt_edge_resnet_v3'}
        with patch.object(evaluation, 'model_configs', sources), \
             patch.object(evaluation, 'config', {'seed': 12, 'checkpoint': 2000}, create=True), \
             patch('builtins.open', mock_open(read_data='source-wandb-id')), \
             patch.object(evaluation, 'load_model_from_checkpoint') as load, \
             patch.object(evaluation, 'run_evaluation'), \
             patch.object(evaluation, 'run_cp_warmstart_evaluation') as run, \
             contextlib.redirect_stdout(io.StringIO()):
            evaluation.run_evaluation_on_warmstart_models(setting, 'unused.csv', time_limit=30)
        self.assertEqual(load.call_count, 3)
        self.assertEqual([call.args[4] for call in run.call_args_list],
                         ['cp_ws', 'cp_ms', 'cp_primal'])
        for source, loaded, called in zip(sources, load.call_args_list, run.call_args_list):
            self.assertIn(f'__{source}__12__', loaded.args[0])
            self.assertEqual(called.args[2:4], (2000, 12))
            self.assertEqual(called.args[5], 'source-wandb-id')
            self.assertEqual(called.kwargs, {'time_limit': 30})

    def test_rows_metrics_and_resume_without_warmstart(self):
        evaluation = self.evaluation
        setting = {'env': 'cp_test', 'env_folder': '-', 'seeds': [10],
                   'env_eval_start_index': 1, 'number_of_problems_to_evaluate': 1}
        env = problem()
        env.get_continuous_score = Mock(side_effect=AssertionError('CP must not warm-start'))
        from evaluation_results.metrics import normalized_incumbent_improvement, primal_dual_integral
        import pandas as pd

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'results.csv'
            with path.open('w', newline='') as stream:
                csv.writer(stream).writerow(evaluation.csv_data)
            with patch.object(evaluation, 'load_environment', return_value=env), \
                 patch.object(evaluation, 'solve_with_MILP', side_effect=AssertionError('No Gurobi')), \
                 patch.object(evaluation, 'solve_with_CP', wraps=solve_with_CP) as solve, \
                 contextlib.redirect_stdout(io.StringIO()):
                for budget in (2, 2, 0):
                    evaluation.run_baseline(setting, str(path), 'CP-SAT', time_limit=budget)
                self.assertEqual(solve.call_count, 2)
                env.get_continuous_score.assert_not_called()
            with path.open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 2)
            row = rows[0]
            self.assertEqual(row['Model Run Time'], '0')
            self.assertEqual(row['Pre-Warmstart Schedule'], '-')
            self.assertEqual(row['Warm-Start Accepted'], '-')
            self.assertEqual(row['Post Warm-Start Feasible Task Count'], '3')
            self.assertNotEqual(row['Post-Warmstart Schedule'], '-')
            self.assertEqual(float(row['Warm-Start Optimality Gap']), 0)
            self.assertEqual(float(row['Primal Integral Upper Bound']), env.deadline * 2)
            series = pd.Series(row)
            nii = normalized_incumbent_improvement(series)
            self.assertAlmostEqual(nii * 1000, float(row['Primal Integral Reward']))
            self.assertGreaterEqual(primal_dual_integral(series), 0)
            self.assertEqual(rows[1]['Post Warm-Start Feasible Task Count'], '0')
            self.assertEqual(rows[1]['Post-Warmstart Schedule'], '-')
            self.assertEqual(rows[1]['Time Limit Hit'], '1')
            self.assertEqual(rows[1]['Primal Data'], '-')

    def test_run_eval_all_registers_cold_cp_with_shared_budget(self):
        evaluation = self.evaluation
        with tempfile.TemporaryDirectory() as directory:
            setting = {'store_location_prefix': f'{directory}/eval_'}
            config = {'number_of_problems_to_evaluate': 1, 'start_index': 1,
                      'seed': 10, 'suffix': None, 'time_limit': 2}
            with patch.object(evaluation, 'run_baseline') as run, \
                 patch.object(evaluation, 'run_evaluation_on_warmstart_models'), \
                 contextlib.redirect_stdout(io.StringIO()):
                evaluation.run_eval_all(setting, 'cp_test', 0, config)
            calls = [call for call in run.call_args_list if call.args[2] == 'CP-SAT']
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0].kwargs, {'time_limit': 2})


if __name__ == '__main__':
    unittest.main()
