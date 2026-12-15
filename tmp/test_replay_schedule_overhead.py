"""Checks for the saved-schedule overhead replay; no optimization is run."""
import contextlib
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay_schedule_overhead as replay
from replay_schedule_overhead import Prepared, preparation_only


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import gurobipy
        import scheduling.environment as environment
        import solvers.milp_solver as milp
        cls.milp = milp
        cls.grb = gurobipy.GRB
        source = replay.ROOT / 'evaluation_results' / 'warmstart_eval_problem_set_r6_t20_s15_f35_tw15_w25_no_capacity_schedule_first.csv'
        with source.open() as stream:
            cls.row = next(row for row in csv.DictReader(stream)
                           if row['Model Name'] == 'hgt_edge_resnet_v3' and row['Configuration'] == 'ws')
        path = replay.ROOT / 'new_data' / cls.row['Environment'] / f"problem_{int(cls.row['Problem Index']):05d}.json"
        with contextlib.redirect_stdout(io.StringIO()):
            cls.env = environment.SchedulingEnvironment(str(path), mode='euclidean', reward_mode='base')
        cls.schedule = replay.parse_schedule(cls.row['Pre-Warmstart Schedule'], cls.env)

    def test_real_variables_and_mip_starts_match_complete_model(self):
        with contextlib.redirect_stdout(io.StringIO()):
            full, full_objective = self.milp.get_constraints(self.env, verbose=False)
            scaffold, scaffold_objective = replay.variable_scaffold_builder(self.milp.get_constraints)(self.env, verbose=False)
            full.update()
        try:
            def signatures(model):
                return [(var.VarName, var.VType, var.LB, var.UB) for var in model.getVars()]
            self.assertEqual(signatures(full), signatures(scaffold))
            self.assertGreater(full.NumConstrs, 0)
            self.assertEqual(scaffold.NumConstrs, 0)
            values = []
            for model, objective in ((full, full_objective), (scaffold, scaffold_objective)):
                solver = replay.clone(self.milp.warmstart_MILP,
                                      {'get_constraints': lambda *a, **k: (model, objective)})
                prepared = preparation_only(solver, 'optimize', {})
                with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(Prepared):
                    prepared(self.env, self.schedule, time_limit=30., use_heuristics=2)
                model.update()
                values.append({v.VarName: v.Start for v in model.getVars() if v.Start != self.grb.UNDEFINED})
            self.assertTrue(values[0])
            self.assertEqual(values[0], values[1])
        finally:
            full.dispose()
            scaffold.dispose()

    def test_measurement_components_and_baselines(self):
        from types import SimpleNamespace
        with contextlib.redirect_stdout(io.StringIO()):
            scaffold, objective = replay.variable_scaffold_builder(self.milp.get_constraints)(self.env, verbose=False)
        try:
            result = replay.measure(self.env, self.schedule, scaffold, objective,
                                    SimpleNamespace(current_seed=10), self.milp, self.grb)
            components = sum(result[key] for key in replay.COLUMNS[1:4])
            self.assertAlmostEqual(result['Overhead Time'], components, places=10)
            self.assertGreater(result['Overhead Warm-Start Setting Time'], 0.)
            self.assertGreater(result['Overhead Feasibility Filter Time'], 0.)
            args = SimpleNamespace(include_legacy=False, configurations='ws,ms,primal_accept')
            for model in ('CP-SAT', 'Gurobi', 'Gurobi_Empty_w_Heuristics', 'Gurobi_Empty_wo_Heuristics'):
                self.assertEqual(replay.row_kind({'Model Name': model, 'Configuration': '30'}, args), 'baseline_zero')
            self.assertEqual(replay.row_kind(self.row, args), 'replay')
            scaffold.update()
            direct_starts = {v.VarName: v.Start for v in scaffold.getVars()}
            simulated_state = [(t.expected_completion_time, t.assigned_agent,
                                t.task_will_complete) for t in self.env.tasks]
            cached = replay.measure(self.env, self.schedule, scaffold, objective,
                                    SimpleNamespace(current_seed=10), self.milp, self.grb,
                                    observation_s=.0123)
            self.assertAlmostEqual(cached['Overhead Time'], sum(cached[key] for key in replay.COLUMNS[1:5]), places=10)
            self.assertEqual(cached['Overhead Observation Preparation Time'], .0123)
            scaffold.update()
            self.assertEqual(direct_starts, {v.VarName: v.Start for v in scaffold.getVars()})
            cached_state = [(t.expected_completion_time, t.assigned_agent,
                             t.task_will_complete) for t in self.env.tasks]
            self.assertEqual(simulated_state, cached_state)
        finally:
            scaffold.dispose()

    def test_augmented_smoke_preserves_every_original_value(self):
        name = 'warmstart_eval_problem_set_r6_t20_s15_f35_tw15_w25_no_capacity_schedule_first.csv'
        with (replay.ROOT / 'evaluation_results' / name).open() as stream:
            reader = csv.DictReader(stream)
            columns = reader.fieldnames
            original = list(reader)
        with tempfile.TemporaryDirectory(prefix='overhead-test-', dir=replay.ROOT / 'tmp') as temporary:
            subprocess.run([sys.executable, str(replay.ROOT / 'tmp' / 'replay_schedule_overhead.py'),
                            '--input', str(replay.ROOT / 'evaluation_results' / name),
                            '--limit', '2', '--seeds', '10', '--problems', '201',
                            '--output-dir', temporary],
                           check=True, capture_output=True,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
            with (Path(temporary) / name).open() as stream:
                augmented = list(csv.DictReader(stream))
        self.assertEqual(len(original), len(augmented))
        self.assertEqual(original, [{key: row[key] for key in columns} for row in augmented])
        self.assertEqual(sum(row['Overhead Status'] == 'measured_shared_observation' for row in augmented), 2)
        for row in augmented:
            if row['Overhead Status'] == 'baseline_zero':
                self.assertEqual(float(row['Overhead Time']), 0.)
            elif row['Overhead Status'] == 'not_selected':
                self.assertEqual(row['Overhead Time'], '')

    def test_missing_prerequisite_remains_a_replay_error(self):
        from types import SimpleNamespace
        prerequisite = next(dependencies[0][0] for dependencies in self.env.wait_time_constraints.values()
                            if dependencies)
        partial = [action for action in self.schedule if action[0] != prerequisite]
        with contextlib.redirect_stdout(io.StringIO()):
            scaffold, objective = replay.variable_scaffold_builder(self.milp.get_constraints)(self.env, verbose=False)
        try:
            with self.assertRaisesRegex(Exception, '^Prerequisite Task is not in the schedule$'):
                replay.measure(self.env, partial, scaffold, objective,
                               SimpleNamespace(current_seed=10), self.milp, self.grb,
                               observation_s=.001)
            self.assertNotIn('get_observation', vars(self.env))
        finally:
            scaffold.dispose()

    def test_parallel_csv_workers_preserve_original_values(self):
        names = ['warmstart_eval_problem_set_r6_t20_s15_f35_tw15_w25_no_capacity_schedule_first.csv',
                 'warmstart_eval_problem_set_r6_t40_s15_f35_tw15_w25_no_capacity_schedule_first.csv']
        with tempfile.TemporaryDirectory(prefix='overhead-parallel-test-', dir=replay.ROOT / 'tmp') as temporary:
            subprocess.run([sys.executable, str(replay.ROOT / 'tmp' / 'replay_schedule_overhead.py'),
                            '--input', *[str(replay.ROOT / 'evaluation_results' / name) for name in names],
                            '--workers', '2', '--limit', '1', '--models', 'neural_diving', '--force',
                            '--output-dir', temporary],
                           check=True, capture_output=True,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
            metadata = json.loads((Path(temporary) / 'metadata.json').read_text())
            self.assertEqual(metadata['workers'], 2)
            self.assertTrue((Path(temporary) / 'overhead_summary.csv').is_file())
            for name in names:
                with (replay.ROOT / 'evaluation_results' / name).open() as stream:
                    reader = csv.DictReader(stream)
                    columns = reader.fieldnames
                    original = list(reader)
                with (Path(temporary) / name).open() as stream:
                    augmented = list(csv.DictReader(stream))
                self.assertEqual(original, [{column: row[column] for column in columns} for row in augmented])
                self.assertEqual(sum(row['Overhead Status'] == 'measured_shared_observation'
                                     for row in augmented), 1)
                self.assertEqual({row['Model Name'] for row in augmented
                                  if row['Overhead Status'] == 'measured_shared_observation'}, {'neural_diving'})
                self.assertTrue((Path(temporary) / '_workers' / Path(name).stem / 'measurements.jsonl').is_file())
                worker = json.loads((Path(temporary) / '_workers' / Path(name).stem / 'metadata.json').read_text())
                self.assertEqual(worker['arguments']['models'], ['neural_diving'])
                self.assertTrue(worker['arguments']['force'])

    def test_inputs_are_restricted_to_evaluation_results(self):
        with tempfile.TemporaryDirectory(prefix='overhead-input-test-', dir=replay.ROOT / 'tmp') as temporary:
            process = subprocess.run([sys.executable, str(replay.ROOT / 'tmp' / 'replay_schedule_overhead.py'),
                                      '--input', str(Path(temporary) / 'snapshot.csv'),
                                      '--output-dir', temporary], capture_output=True, text=True)
            self.assertEqual(process.returncode, 2)
            self.assertIn('Inputs must be original CSVs inside evaluation_results/', process.stderr)

    def test_trained_neural_diving_uses_no_mip_start(self):
        from types import SimpleNamespace
        args = SimpleNamespace(include_legacy=False, configurations='ws,ms,primal_accept',
                               current_seed=10)
        for configuration in ('c33_greedy', 'c50_greedy', 'c67_greedy'):
            self.assertEqual(replay.row_kind({'Model Name': 'neural_diving',
                                             'Configuration': configuration}, args), 'replay')
        for model, configuration in (('hgt_edge_resnet_v3', 'dive_ws_33'),
                                      ('hgt_edge_resnet_v3', 'dive_ms_67'),
                                      ('dive_Improved EDF_33', '30')):
            self.assertEqual(replay.row_kind({'Model Name': model,
                                             'Configuration': configuration}, args), 'not_selected')
        with contextlib.redirect_stdout(io.StringIO()):
            scaffold, objective = replay.variable_scaffold_builder(self.milp.get_constraints)(self.env, verbose=False)
        try:
            result = replay.measure(self.env, [], scaffold, objective, args,
                                    self.milp, self.grb, observation_s=.001,
                                    trained_neural_diving=True)
            scaffold.update()
            self.assertTrue(all(variable.Start == self.grb.UNDEFINED for variable in scaffold.getVars()))
            self.assertAlmostEqual(result['Overhead Time'], sum(result[column] for column in replay.COLUMNS[1:5]))
            with self.assertRaisesRegex(ValueError, 'empty Pre-Warmstart Schedule'):
                replay.measure(self.env, self.schedule, scaffold, objective, args,
                               self.milp, self.grb, trained_neural_diving=True)
        finally:
            scaffold.dispose()

    def test_trained_neural_diving_csv_preserves_recorded_generation_time(self):
        name = 'warmstart_eval_problem_set_r6_t20_s15_f35_tw15_w25_no_capacity_schedule_first.csv'
        with (replay.ROOT / 'evaluation_results' / name).open() as stream:
            reader = csv.DictReader(stream)
            columns = reader.fieldnames
            original = list(reader)
        with tempfile.TemporaryDirectory(prefix='overhead-neural-test-', dir=replay.ROOT / 'tmp') as temporary:
            command = [sys.executable, str(replay.ROOT / 'tmp' / 'replay_schedule_overhead.py'),
                       '--input', str(replay.ROOT / 'evaluation_results' / name),
                       '--seeds', '10', '--problems', '201', '--output-dir', temporary]
            subprocess.run(command + ['--limit', '4'], check=True, capture_output=True,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
            with (Path(temporary) / name).open() as stream:
                before_extension = list(csv.DictReader(stream))
            subprocess.run(command + ['--limit', '5'], check=True, capture_output=True,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
            with (Path(temporary) / name).open() as stream:
                augmented = list(csv.DictReader(stream))
            journal = Path(temporary) / 'measurements.jsonl'
            previous_records = journal.read_text().splitlines()
            subprocess.run(command + ['--models', 'Improved EDF', '--force'], check=True, capture_output=True,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
            with (Path(temporary) / name).open() as stream:
                after_force = list(csv.DictReader(stream))
            records = journal.read_text().splitlines()
            self.assertEqual(records[:-1], previous_records)
            self.assertEqual(len(records), len(previous_records) + 1)
            for before, after in zip(augmented, after_force):
                if before['Model Name'] != 'Improved EDF':
                    self.assertEqual(before, after)
        self.assertEqual(original, [{column: row[column] for column in columns} for row in augmented])
        measured_neural = [row for row in augmented if row['Model Name'] == 'neural_diving'
                           and row['Overhead Status'] == 'measured_shared_observation']
        self.assertEqual(len(measured_neural), 1)
        self.assertGreater(float(measured_neural[0]['Overhead Time']), 0.)
        cached = [row for row in before_extension
                  if row['Overhead Status'] == 'measured_shared_observation']
        self.assertEqual(len(cached), 4)
        self.assertEqual(measured_neural[0]['Overhead Observation Preparation Time'],
                         cached[0]['Overhead Observation Preparation Time'])
        for before, after in zip(before_extension, augmented):
            if before['Overhead Status'] == 'measured_shared_observation':
                self.assertEqual(before, after)

    def test_improved_edf_partial_fallback_is_feasible_and_installs_only_retained_actions(self):
        from types import SimpleNamespace
        prerequisite = next(dependencies[0][0] for dependencies in self.env.wait_time_constraints.values()
                            if dependencies)
        partial = [action for action in self.schedule if action[0] != prerequisite]
        original = list(partial)
        with contextlib.redirect_stdout(io.StringIO()):
            expected = self.env.greedy_feasible_subsequence_from_schedule(partial)
            scaffold, objective = replay.variable_scaffold_builder(self.milp.get_constraints)(self.env, verbose=False)
        try:
            details = {}
            values = replay.measure(self.env, partial, scaffold, objective,
                                    SimpleNamespace(current_seed=10), self.milp, self.grb,
                                    observation_s=.001, allow_partial_start=True,
                                    fallback_details=details)
            self.assertEqual(partial, original)
            self.assertEqual(details['partial_start'], expected)
            self.assertGreater(len(expected), 0)
            self.assertLess(len(expected), len(partial))
            self.assertEqual(values['Overhead Status'], 'measured_partial_fallback')
            self.assertIn('Prerequisite Task is not in the schedule', values['Overhead Error'])
            self.assertGreater(values['Overhead Feasibility Simulation Time'], 0.)
            self.assertGreater(values['Overhead Feasibility Filter Time'], 0.)
            self.assertGreater(values['Overhead Warm-Start Setting Time'], 0.)
            self.assertAlmostEqual(values['Overhead Time'], sum(values[column] for column in replay.COLUMNS[1:5]))
            scaffold.update()
            actual = {variable.VarName for variable in scaffold.getVars() if variable.Start == 1}
            starts = set()
            by_agent = {}
            for task, agent in expected:
                starts.update((f'A{agent+1:03d}{task+1:03d}', f'X000{task+1:03d}'))
                for earlier in by_agent.setdefault(agent, []):
                    starts.add(f'X{earlier+1:03d}{task+1:03d}')
                by_agent[agent].append(task)
            self.assertEqual(actual, starts)
            self.assertEqual(scaffold.Status, self.grb.LOADED)
            self.assertNotIn('get_observation', vars(self.env))
            self.assertNotIn('greedy_feasible_subsequence_from_schedule', vars(self.env))
            with tempfile.TemporaryDirectory(dir=replay.ROOT / 'tmp') as directory:
                output = Path(directory)
                row = dict(values, Environment='test', **{'Model Name': 'Improved EDF', 'Configuration': '30'})
                with (output / 'warmstart_eval_test.csv').open('w', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                    writer.writerow(row)
                replay.write_summary(output)
                with (output / 'overhead_summary.csv').open() as stream:
                    summary = next(csv.DictReader(stream))
                self.assertEqual(summary['Rows'], '1')
                self.assertEqual(float(summary['Mean Overhead Time']), values['Overhead Time'])
        finally:
            scaffold.dispose()

    def test_cached_improved_edf_failure_is_retried_without_deleting_history(self):
        source = replay.ROOT / 'evaluation_results' / 'warmstart_eval_problem_set_r6_t20_s15_f35_tw15_w25_no_capacity_schedule_first.csv'
        with source.open() as stream:
            rows = list(csv.DictReader(stream))
        index, row = next((index, row) for index, row in enumerate(rows)
                          if row['Model Name'] == 'Improved EDF' and row['Problem Index'] == '201'
                          and row['Seed'] == '10')
        old = dict.fromkeys(replay.COLUMNS, '')
        old.update({'Overhead Status': 'replay_error',
                    'Overhead Error': 'Prerequisite Task is not in the schedule'})
        with tempfile.TemporaryDirectory(prefix='overhead-retry-test-', dir=replay.ROOT / 'tmp') as directory:
            output = Path(directory)
            journal = output / 'measurements.jsonl'
            journal.write_text(json.dumps({'key': replay.row_key(source, row, index), 'values': old}) + '\n')
            subprocess.run([sys.executable, str(replay.ROOT / 'tmp' / 'replay_schedule_overhead.py'),
                            '--input', str(source), '--limit', '1', '--seeds', '10', '--problems', '201',
                            '--output-dir', str(output)], check=True, capture_output=True,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
            records = [json.loads(line) for line in journal.read_text().splitlines()]
            self.assertEqual(len(records), 2)
            self.assertEqual(records[0]['values'], old)
            self.assertEqual(records[1]['values']['Overhead Status'], 'measured_shared_observation')

    def test_model_filter_keeps_published_measurements_without_a_journal(self):
        name = 'warmstart_eval_problem_set_r6_t20_s15_f35_tw15_w25_no_capacity_schedule_first.csv'
        source = replay.ROOT / 'evaluation_results' / name
        with source.open() as stream:
            reader = csv.DictReader(stream)
            columns = reader.fieldnames
            rows = list(reader)
        saved = next(row for row in rows if row['Model Name'] == 'neural_diving'
                     and row['Seed'] == '10' and row['Problem Index'] == '201')
        previous = dict(zip(replay.COLUMNS, ['1.0', '.2', '.3', '.4', '.1', 'measured', '']))
        with tempfile.TemporaryDirectory(prefix='overhead-published-test-', dir=replay.ROOT / 'tmp') as directory:
            output = Path(directory)
            with (output / name).open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=columns + replay.COLUMNS)
                writer.writeheader()
                writer.writerow(dict(saved, **previous))
            subprocess.run([sys.executable, str(replay.ROOT / 'tmp' / 'replay_schedule_overhead.py'),
                            '--input', str(source), '--models', 'Improved EDF', '--force', '--limit', '1',
                            '--seeds', '10', '--problems', '201', '--output-dir', directory],
                           check=True, capture_output=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
            with (output / name).open() as stream:
                result = next(row for row in csv.DictReader(stream)
                              if row['Model Name'] == 'neural_diving' and row['Configuration'] == saved['Configuration']
                              and row['Seed'] == '10' and row['Problem Index'] == '201')
            self.assertEqual({column: result[column] for column in replay.COLUMNS}, previous)
            self.assertEqual(len((output / 'measurements.jsonl').read_text().splitlines()), 1)

    def test_live_input_columns_are_separated_without_changing_cache_identity(self):
        original = {'Environment': 'test', 'Model Name': 'Improved EDF'}
        overhead = dict(zip(replay.COLUMNS, ['1.0', '.2', '.3', '.4', '.1', 'measured', '']))
        with tempfile.TemporaryDirectory(dir=replay.ROOT / 'tmp') as directory:
            path = Path(directory) / 'native.csv'
            with path.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(original) + replay.COLUMNS)
                writer.writeheader()
                writer.writerow(dict(original, **overhead))
            columns, rows, stored = replay.load_csv(path)
            self.assertEqual(columns, list(original))
            self.assertEqual(rows, [original])
            self.assertEqual(stored[replay.row_signature(original)], overhead)
            self.assertEqual(replay.row_key(path, original, 0),
                             replay.row_key(path, dict(original, **overhead), 0))

    def test_force_requires_explicit_model_selection(self):
        with tempfile.TemporaryDirectory(dir=replay.ROOT / 'tmp') as directory:
            result = subprocess.run([sys.executable, str(replay.ROOT / 'tmp' / 'replay_schedule_overhead.py'),
                                     '--force', '--output-dir', directory], capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn('--force requires --models', result.stderr)



if __name__ == '__main__':
    unittest.main(verbosity=2)
