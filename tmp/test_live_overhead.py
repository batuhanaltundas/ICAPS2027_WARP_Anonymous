"""Live-timing checks. Deterministic clocks separate prep, build and search."""
import contextlib
import csv
import io
import time
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tmp'))
sys.dont_write_bytecode = True
from evaluation import evaluate_warmstart as evaluation
import replay_schedule_overhead as replay


class LiveOverheadTests(unittest.TestCase):
    def setUp(self):
        self.clock = SimpleNamespace(value=0.)
        clock = self.clock

        def build(*args, **kwargs):
            clock.value += 100.
            return model, 0

        model = Mock()
        model.setObjective.side_effect = lambda *a: advance(2.)
        model.update.side_effect = lambda: advance(2.)

        def advance(value):
            clock.value += value

        def backend(env, schedule, **kwargs):
            get_constraints(env)  # Privately bound below, as in the real solver.
            advance(7. + 200. + 300.)  # Setup, optimization, result extraction.
            return True, 2, 3., [], 200., {'WarmStartSetupTime': 7.}

        def scorer(env, schedule, **kwargs):
            env.get_observation()
            advance(2.)
            env.greedy_feasible_subsequence_from_schedule(schedule, step_penalties=[])
            result = warmstart_MILP(env, schedule, **kwargs)
            advance(400.)  # Scoring after the solve must not enter overhead.
            return 9., [], {'Warm-Start Model Run Time': result[4],
                            'Warm-Start Solution Count': 1,
                            'Feasible Task Count': 2, 'Total Task Count': 2,
                            'Makespan': 3., 'Max Makespan': 100.}

        class Environment:
            num_tasks = 2
            num_agents = 1
            def reset(self):
                return self.get_observation(), {}
            def get_observation(self):
                advance(3.)
                return {}
            def greedy_feasible_subsequence_from_schedule(self, schedule, **kwargs):
                advance(5.)
                return list(schedule)

        self.builder = Mock(side_effect=build)
        self.backend = evaluation._bind_globals(backend, {'get_constraints': self.builder})
        Environment.get_continuous_score = evaluation._bind_globals(
            scorer, {'warmstart_MILP': self.backend})
        self.env = Environment()
        self.model = model
        self.advance = advance
        self.output = contextlib.redirect_stdout(io.StringIO())
        self.output.__enter__()
        self.addCleanup(self.output.__exit__, None, None, None)

    def test_same_columns_and_exact_component_sum_without_build_or_search(self):
        self.assertEqual(evaluation.OVERHEAD_COLUMNS, replay.COLUMNS)
        with patch.object(evaluation.time, 'perf_counter', side_effect=lambda: self.clock.value):
            reward, _, components = evaluation.score_with_overhead(self.env, [(0, 0)])
        self.assertEqual(reward, 9.)
        self.assertEqual(components['Overhead Time'], 17.)
        self.assertEqual(components['Overhead Feasibility Simulation Time'], 2.)
        self.assertEqual(components['Overhead Feasibility Filter Time'], 5.)
        self.assertEqual(components['Overhead Warm-Start Setting Time'], 7.)
        self.assertEqual(components['Overhead Observation Preparation Time'], 3.)
        self.assertEqual(components['Warm-Start Model Run Time'], 200.)
        self.assertEqual(components['Overhead Status'], 'measured')
        self.builder.assert_called_once()
        self.assertEqual(vars(self.env), {})
        self.assertIs(self.env.get_continuous_score.__func__.__globals__['warmstart_MILP'], self.backend)

    def test_baseline_zero_and_prefix_exclusion(self):
        for kwargs, status in (({'overhead_status': 'baseline_zero'}, 'baseline_zero'),
                               ({'neural_dive_fraction': .33}, 'not_selected')):
            with self.subTest(status=status):
                _, _, components = evaluation.score_with_overhead(self.env, [], **kwargs)
                self.assertEqual(components['Overhead Status'], status)
                expected = 0. if status == 'baseline_zero' else ''
                self.assertTrue(all(components[column] == expected
                                    for column in evaluation.OVERHEAD_COLUMNS[:5]))

    def test_restores_instance_methods_if_scoring_raises(self):
        self.builder.side_effect = RuntimeError('test failure')
        with self.assertRaisesRegex(RuntimeError, 'test failure'):
            evaluation.score_with_overhead(self.env, [])
        self.assertEqual(vars(self.env), {})

    def test_missing_backend_telemetry_is_not_reported_as_zero(self):
        scorer = self.env.get_continuous_score.__func__
        original = scorer.__globals__['warmstart_MILP']
        fake = lambda *a, **k: (True, 2, 3., [], 200., {})
        copied = evaluation._bind_globals(scorer, {'warmstart_MILP': fake})
        _, _, components = evaluation.score_with_overhead(self.env, [], scorer=copied)
        self.assertEqual(components['Overhead Status'], 'unavailable')
        self.assertEqual(components['Overhead Time'], '')
        self.assertIs(scorer.__globals__['warmstart_MILP'], original)

    def test_trained_neural_diving_keeps_build_and_network_in_generation_time(self):
        agent = evaluation.NeuralDivingEvaluation.__new__(evaluation.NeuralDivingEvaluation)
        agent.coverage = .33
        def fixings(*args, **kwargs):
            self.advance(40.)
            return {}
        agent.network = SimpleNamespace(greedy_fixings=Mock(side_effect=fixings))
        with patch.object(evaluation.time, 'perf_counter', side_effect=lambda: self.clock.value):
            schedule, generation, components = agent.evaluate(self.env, 600., 10, 1)
        self.assertEqual(schedule, [])
        self.assertEqual(generation, 146.)  # Build + objective/update + NN + update.
        self.assertEqual(components['Overhead Time'], 17.)
        self.assertEqual(components['Warm-Start Model Run Time'], 200.)
        self.builder.assert_called_once()  # The fixed model is reused by the solve.
        agent.network.greedy_fixings.assert_called_once()
        self.model.dispose.assert_called_once()

    def test_header_upgrade_preserves_values_and_leaves_historical_timings_blank(self):
        columns = evaluation.csv_data[:-len(evaluation.OVERHEAD_COLUMNS)]
        values = [f'value-{index}' for index in range(len(columns))]
        with tempfile.TemporaryDirectory(dir=ROOT / 'tmp') as directory:
            path = Path(directory) / 'results.csv'
            with path.open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(columns)
                writer.writerow(values)
            evaluation.validate_and_fix_header(str(path), evaluation.csv_data)
            with path.open() as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual([row[column] for column in columns], values)
            self.assertTrue(all(row[column] == '' for column in evaluation.OVERHEAD_COLUMNS))
            saved = path.read_bytes()
            evaluation.validate_and_fix_header(str(path), evaluation.csv_data)
            self.assertEqual(saved, path.read_bytes())

    def test_unknown_header_columns_never_get_silently_discarded(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tmp') as directory:
            path = Path(directory) / 'results.csv'
            path.write_text('Environment,My Custom Data\nexample,retain-me\n')
            saved = path.read_bytes()
            with self.assertRaisesRegex(ValueError, 'unknown columns'):
                evaluation.validate_and_fix_header(str(path), evaluation.csv_data)
            self.assertEqual(saved, path.read_bytes())

    def test_gnn_row_writes_overhead_during_the_single_actual_scoring_call(self):
        def action(*args, **kwargs):
            self.advance(10.)
            return [(0, 0)], None
        agent = SimpleNamespace(get_action_and_memory=Mock(side_effect=action))
        settings = {**evaluation.setting, 'env': 'mock', 'env_eval_start_index': 1,
                    'number_of_problems_to_evaluate': 1,
                    '_evaluation_config': {'time_limit': 600.}}
        with tempfile.TemporaryDirectory(dir=ROOT / 'tmp') as directory:
            path = Path(directory) / 'results.csv'
            with path.open('w', newline='') as stream:
                csv.writer(stream).writerow(evaluation.csv_data)
            with patch.object(evaluation, 'load_environment', return_value=self.env), \
                    patch.object(evaluation.time, 'perf_counter', side_effect=lambda: self.clock.value):
                evaluation.run_evaluation(agent, settings, 2000, 10, 'ws', 'test', str(path))
            with path.open() as stream:
                row = next(csv.DictReader(stream))
        self.assertEqual(float(row['Model Run Time']), 10.)
        self.assertEqual(float(row['Warm-Start Model Run Time']), 200.)
        self.assertEqual(float(row['Overhead Time']), 17.)
        self.assertEqual(row['Overhead Status'], 'measured')
        self.assertIsNone(row.get(None))
        self.builder.assert_called_once()
        agent.get_action_and_memory.assert_called_once()

    def test_live_measurement_with_one_short_real_milp_solve(self):
        source = ROOT / 'evaluation_results' / 'warmstart_eval_problem_set_r6_t20_s15_f35_tw15_w25_no_capacity_schedule_first.csv'
        with source.open() as stream:
            saved = next(row for row in csv.DictReader(stream)
                         if row['Model Name'] == 'hgt_edge_resnet_v3' and row['Configuration'] == 'ws')
        path = ROOT / 'new_data' / saved['Environment'] / f"problem_{int(saved['Problem Index']):05d}.json"
        env = evaluation.SchedulingEnvironment(str(path), mode='euclidean', reward_mode='base')
        schedule = evaluation.string_to_schedule(saved['Pre-Warmstart Schedule'])
        function = env.get_continuous_score.__func__
        backend = function.__globals__['warmstart_MILP']
        captured = {}
        def capture(*args, **kwargs):
            result = backend(*args, **kwargs)
            captured.update(result[-1])
            return result
        scorer = evaluation._bind_globals(function, {'warmstart_MILP': capture})
        started = time.perf_counter()
        _, _, components = evaluation.score_with_overhead(
            env, schedule, scorer=scorer, score_weights=evaluation.score_weights,
            time_limit=.05, use_heuristics=2, evaluation=True)
        wall = time.perf_counter() - started
        self.assertGreater(captured['ModelConstructionTime'], 0.)
        self.assertGreater(captured['WarmStartSetupTime'], 0.)
        self.assertEqual(components['Overhead Warm-Start Setting Time'], captured['WarmStartSetupTime'])
        self.assertEqual(components['Warm-Start Model Run Time'], captured['sol_time'])
        self.assertEqual(components['Overhead Status'], 'measured')
        self.assertAlmostEqual(components['Overhead Time'],
                               sum(components[column] for column in evaluation.OVERHEAD_COLUMNS[1:5]))
        self.assertLessEqual(components['Overhead Time'] + captured['ModelConstructionTime']
                             + captured['sol_time'], wall + .001)


if __name__ == '__main__':
    unittest.main(verbosity=2)
