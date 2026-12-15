"""CLI/CSV and server-runner checks. All evaluation solves are mocked."""
import contextlib
import csv
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, mock_open, patch

from evaluation import evaluate_warmstart as evaluation


class EvaluationCLITests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        for solver in ('solve_with_MILP', 'solve_with_CP'):
            self.stack.enter_context(patch.object(
                evaluation, solver, side_effect=AssertionError('No real solver in CLI tests')))
        self.stack.enter_context(contextlib.redirect_stdout(io.StringIO()))

    def test_legacy_numbering_and_seed_override(self):
        configurations = evaluation.build_configurations(evaluation.setting)
        self.assertEqual(len(configurations), 450)
        self.assertEqual(configurations[0]['start_index'], 201)
        self.assertEqual(configurations[0]['number_of_problems_to_evaluate'], 10)
        self.assertEqual(configurations[200]['seed'], 10)
        self.assertIn('_r48_t320_', configurations[200]['env'])
        self.assertEqual(configurations[-1]['start_index'], 50)
        self.assertEqual(configurations[-1]['seed'], 14)
        args = evaluation.parse_arguments(['--index', '201', '--seed', '14', '--model', 'ws'])
        selected = evaluation.select_configuration(args, evaluation.setting)
        self.assertEqual(selected, {**configurations[200], 'seed': 14})
        self.assertNotIn(evaluation.ENV_640, {c['env'] for c in configurations})

    def test_direct_640_defaults_and_optional_budget(self):
        argv = ['--env', evaluation.ENV_640, '--problem-index', '250',
                '--model', 'CP-SAT', '--seed', '13']
        selected = evaluation.select_configuration(evaluation.parse_arguments(argv), evaluation.setting)
        self.assertEqual(selected['time_limit'], 43200)
        self.assertEqual(selected['checkpoint'], 2000)
        self.assertEqual(selected['start_index'], 250)
        self.assertEqual(selected['number_of_problems_to_evaluate'], 1)
        selected = evaluation.select_configuration(
            evaluation.parse_arguments(argv + ['--time-limit', '120']), evaluation.setting)
        self.assertEqual(selected['time_limit'], 120)

    def test_rejects_incomplete_or_invalid_targets(self):
        for argv in (
                ['--model', 'ws'], ['--seed', '11'], ['--index', '-1'],
                ['--index', '1', '--seed', '-1'],
                ['--env', evaluation.ENV_640],
                ['--env', evaluation.ENV_640, '--problem-index', '1'],
                ['--index', '1', '--problem-index', '1'],
                ['--index', '1', '--env', evaluation.ENV_640],
                ['--index', '1', '--time-limit', '0'],
                ['--index', '1', '--time-limit', 'nan'],
                ['--index', '1', '--time-limit', 'inf'],
                ['--index', '1', '--model', 'unknown']):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    evaluation.parse_arguments(argv)
                self.assertEqual(error.exception.code, 2)
        with self.assertRaises(ValueError):
            evaluation.select_configuration(evaluation.parse_arguments(['--index', '451']),
                                            evaluation.setting)

    def test_exact_baseline_selection_and_legacy_suite(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = {**evaluation.setting, 'store_location_prefix': directory + '/eval_'}
            config = evaluation.build_configurations(settings)[0]
            for model in ('CP-SAT', 'Gurobi_Empty_w_Heuristics', 'Improved EDF', 'EDF'):
                with self.subTest(model=model), patch.object(evaluation, 'run_baseline') as baseline, \
                        patch.object(evaluation, 'run_evaluation_on_warmstart_models') as gnn:
                    evaluation.run_eval_all(settings, config['env'], 1, config, selected_model=model)
                    self.assertEqual(baseline.call_count, 1)
                    self.assertEqual(baseline.call_args.args[2], model)
                    self.assertEqual(baseline.call_args.args[0]['seeds'], [10])
                    self.assertEqual(baseline.call_args.kwargs, {'time_limit': 30})
                    gnn.assert_not_called()
            with patch.object(evaluation, 'run_baseline') as baseline, \
                    patch.object(evaluation, 'run_evaluation_on_warmstart_models') as gnn:
                evaluation.run_eval_all(settings, config['env'], 1, config)
                self.assertEqual([c.args[2] for c in baseline.call_args_list], [
                    'Gurobi', 'Gurobi_Empty_w_Heuristics', 'Gurobi_Empty_wo_Heuristics',
                    'CP-SAT', 'Improved EDF', 'Improved EDF', 'Improved EDF'])
                gnn.assert_called_once()
            self.assertNotIn('_evaluation_config', settings)

    def test_untracked_checkpoint_evaluates_without_run_id_file(self):
        settings = {**evaluation.setting,
                    '_evaluation_config': {'seed': 11, 'checkpoint': 2000, 'time_limit': 30}}
        with patch('builtins.open', side_effect=FileNotFoundError), \
                patch.object(evaluation, 'load_model_from_checkpoint') as load, \
                patch.object(evaluation, 'run_evaluation') as run:
            evaluation.run_evaluation_on_warmstart_models(
                settings, 'unused.csv', time_limit=30, selected_model='ws')
        load.assert_called_once()
        run.assert_called_once()
        self.assertEqual(run.call_args.args[2:6], (2000, 11, 'ws', '-'))

    def test_selected_gnn_loads_only_requested_checkpoint_without_companions(self):
        for model, seed in (('ms', 14), ('ws', 11), ('primal_accept', 14)):
            settings = {**evaluation.setting,
                        '_evaluation_config': {'seed': seed, 'checkpoint': 2000, 'time_limit': 43200}}
            with self.subTest(model=model), patch('builtins.open', mock_open(read_data='wandb-id')), \
                    patch.object(evaluation, 'load_model_from_checkpoint') as load, \
                    patch.object(evaluation, 'run_evaluation') as run, \
                    patch.object(evaluation, 'run_cp_warmstart_evaluation') as cp:
                evaluation.run_evaluation_on_warmstart_models(
                    settings, 'unused.csv', time_limit=43200, selected_model=model)
                load.assert_called_once()
                self.assertIn(f'_{model}__{seed}__hgt_edge_resnet_v3__02000.pt', load.call_args.args[0])
                run.assert_called_once()
                self.assertEqual(run.call_args.args[2:6], (2000, seed, model, 'wandb-id'))
                self.assertEqual(run.call_args.kwargs, {})
                cp.assert_not_called()

    def test_gnn_writes_each_problem_and_resumes_by_full_budget_identity(self):
        env = SimpleNamespace(reset=Mock(return_value=({}, {})))
        comps = {'Feasible Task Count': 1, 'Total Task Count': 1, 'Makespan': 3, 'Max Makespan': 100}
        env.get_continuous_score = Mock(return_value=(0, [], comps))
        model = Mock()
        model.get_action_and_memory.return_value = ([(0, 0)], None)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'results.csv'
            with path.open('w', newline='') as stream:
                csv.writer(stream).writerow(evaluation.csv_data)
            settings = {**evaluation.setting, 'env': 'mock', 'env_eval_start_index': 1,
                        'number_of_problems_to_evaluate': 2,
                        '_evaluation_config': {'time_limit': 30}}

            def load_environment(*args):
                # The previous problem must already be persisted before the next starts.
                if args[-1] == 2:
                    with path.open(newline='') as stream:
                        self.assertEqual(len(list(csv.DictReader(stream))), 1)
                return env

            with patch.object(evaluation, 'load_environment', side_effect=load_environment) as load:
                evaluation.run_evaluation(model, settings, 2000, 11, 'ws', 'wandb-id', str(path))
                self.assertEqual(load.call_count, 2)
                load.reset_mock()
                evaluation.run_evaluation(model, settings, 2000, 11, 'ws', 'wandb-id', str(path))
                load.assert_not_called()
                settings['number_of_problems_to_evaluate'] = 1
                settings['_evaluation_config']['time_limit'] = 60
                evaluation.run_evaluation(model, settings, 2000, 11, 'ws', 'wandb-id', str(path))
                self.assertEqual(load.call_count, 1)
            with path.open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([float(row['Model Time Limit']) for row in rows], [30, 30, 60])
            identity = {key: rows[0][key] for key in (
                'Environment', 'Model Name', 'Configuration', 'Seed', 'Wandb Hash',
                'Checkpoint', 'Model Time Limit')}
            for field, changed in (('Checkpoint', 200), ('Wandb Hash', 'wandb-id-extra'),
                                   ('Seed', 12), ('Environment', 'other'), ('Model Time Limit', 120)):
                self.assertEqual(evaluation.completed_problem_indices(
                    str(path), {**identity, field: changed}), set())

    def test_legacy_640_gnn_rows_resume_without_loading_any_problem(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'results.csv'
            selections = [('ms', 14, 'r1taueyy'), ('ws', 11, 'g7dtqpln'),
                          ('primal_accept', 14, 'bb181obm')]
            with path.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=evaluation.csv_data)
                writer.writeheader()
                for model, seed, code in selections:
                    for index in range(1, 5):
                        row = dict.fromkeys(evaluation.csv_data, '-')
                        row.update({'Environment': evaluation.ENV_640,
                                    'Model Name': 'hgt_edge_resnet_v3',
                                    'Configuration': model, 'Seed': seed, 'Wandb Hash': code,
                                    'Checkpoint': 2000, 'Problem Index': index,
                                    'Model Time Limit': 10, 'Warm-Start Max Time Limit': 43200.0})
                        writer.writerow(row)
            settings = {**evaluation.setting, 'env': evaluation.ENV_640,
                        'env_eval_start_index': 1, 'number_of_problems_to_evaluate': 4,
                        '_evaluation_config': {'time_limit': 43200}}
            with patch.object(evaluation, 'load_environment') as load:
                for model, seed, code in selections:
                    evaluation.run_evaluation(Mock(), settings, 2000, seed, model, code, str(path))
                load.assert_not_called()
            identity = {'Environment': evaluation.ENV_640, 'Model Name': 'hgt_edge_resnet_v3',
                        'Configuration': 'ws', 'Seed': 11, 'Wandb Hash': 'g7dtqpln',
                        'Checkpoint': 2000, 'Model Time Limit': 43200}
            self.assertEqual(evaluation.completed_problem_indices(
                str(path), identity, allow_legacy_gnn_budget=True), {1, 2, 3, 4})
            for key, value in (('Model Time Limit', 3600), ('Seed', 14), ('Checkpoint', 200),
                               ('Wandb Hash', 'g7dtqpln-extra'), ('Model Name', 'hgt_edge_resnet')):
                self.assertEqual(evaluation.completed_problem_indices(
                    str(path), {**identity, key: value}, allow_legacy_gnn_budget=True), set())

    def test_legacy_budget_fallback_requires_placeholder_and_matching_solve_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'results.csv'
            with path.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=evaluation.csv_data)
                writer.writeheader()
                for index, budget, solver_budget in ((1, 10, 10), (2, 3600, 43200),
                                                     (3, 10, '-'), (4, 10, 'nan')):
                    row = dict.fromkeys(evaluation.csv_data, '-')
                    row.update({'Problem Index': index, 'Model Time Limit': budget,
                                'Warm-Start Max Time Limit': solver_budget})
                    writer.writerow(row)
            self.assertEqual(evaluation.completed_problem_indices(
                str(path), {'Model Time Limit': 43200}, allow_legacy_gnn_budget=True), set())

    def test_concurrent_cp_rows_survive_sorting_and_resume(self):
        def row(settings, env, index, seed, time_limit, solver_budget):
            result = dict.fromkeys(evaluation.csv_data, '-')
            result.update({'Environment': settings['env'], 'Model Name': 'CP-SAT',
                           'Configuration': time_limit, 'Seed': seed, 'Problem Index': index,
                           'Model Time Limit': solver_budget})
            return [result[key] for key in evaluation.csv_data]

        with tempfile.TemporaryDirectory() as directory:
            settings = {**evaluation.setting, 'store_location_prefix': directory + '/eval_'}

            def run(seed):
                config = {'seed': seed, 'start_index': 1, 'number_of_problems_to_evaluate': 1,
                          'checkpoint': 2000, 'suffix': None, 'time_limit': 43200}
                path = evaluation.run_eval_all(settings, 'mock_640', None, config,
                                               selected_model='CP-SAT')
                evaluation.sort_evaluation_results(path)
                return path

            with patch.object(evaluation, 'load_environment', return_value=Mock()), \
                    patch.object(evaluation, 'cp_baseline_row', side_effect=row) as solve:
                for _ in range(2):
                    with ThreadPoolExecutor(max_workers=6) as pool:
                        paths = list(pool.map(run, range(10, 16)))
                self.assertEqual(solve.call_count, 6)
            with open(paths[0], newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 6)
            self.assertEqual({int(r['Seed']) for r in rows}, set(range(10, 16)))
            self.assertTrue(all(None not in r and None not in r.values() for r in rows))

    def test_failed_sort_preserves_saved_results(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'results.csv'
            with path.open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(evaluation.csv_data)
                writer.writerow(['-'] * len(evaluation.csv_data))
            saved = path.read_bytes()
            with patch.object(evaluation.os, 'replace', side_effect=OSError('interrupted sort')):
                with self.assertRaises(OSError):
                    evaluation.sort_evaluation_results(str(path))
            self.assertEqual(path.read_bytes(), saved)
            self.assertEqual(list(Path(directory).glob('.warmstart-results-*')), [])


class ServerRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='warmstart runner ')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.script = self.root / 'evaluate_warmstart_640.sh'
        shutil.copyfile(Path(__file__).resolve().parents[1] / self.script.name, self.script)
        (self.root / '.venv/bin').mkdir(parents=True)
        (self.root / '.venv/bin/activate').write_text('export WARMSTART_TEST_ACTIVATED=1\n')
        (self.root / 'evaluation').mkdir()
        (self.root / 'evaluation/evaluate_warmstart.py').touch()
        instances = self.root / 'new_data' / evaluation.ENV_640
        instances.mkdir(parents=True)
        for index in range(1, 4):
            (instances / f'problem_{index:05d}.json').write_text('{}')
        self.bin = self.root / 'bin'
        self.bin.mkdir()
        # Record tmux requests without opening a real session or executing workers.
        self.stub('tmux', '''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
root = Path(os.environ['RUNNER_TEST_ROOT'])
with (root / 'tmux.jsonl').open('a') as stream:
    stream.write(json.dumps(sys.argv[1:]) + '\\n')
if sys.argv[1] == 'has-session':
    sys.exit(1)
if sys.argv[1] in ('new-session', 'split-window'):
    print('%1')
''')
        self.env = {**os.environ, 'PATH': str(self.bin) + os.pathsep + os.environ['PATH'],
                    'RUNNER_TEST_ROOT': str(self.root), 'FIRST_INDEX': '1', 'LAST_INDEX': '3',
                    'SESSION_NAME': 'mock_640', 'TMUX': ''}

    def stub(self, name, source):
        path = self.bin / name
        path.write_text(source)
        path.chmod(0o755)

    def test_launches_attached_model_selection_with_persistent_panes(self):
        subprocess.run(['bash', str(self.script)], cwd='/', env=self.env,
                       check=True, capture_output=True, text=True, timeout=15)
        calls = [json.loads(line) for line in (self.root / 'tmux.jsonl').read_text().splitlines()]
        commands = [shlex.split(call[-1]) for call in calls
                    if call[0] in ('new-session', 'split-window') and '--pane' in call[-1]]
        self.assertEqual(len(commands), 3)
        self.assertEqual({(c[5], c[6]) for c in commands}, {
            ('Gurobi_Empty_w_Heuristics', '12'), ('CP-SAT', '13'), ('ws', '11')})
        self.assertTrue(all('--time-limit' not in c and c[7:9] == ['1', '3'] for c in commands))
        self.assertFalse(any(c[0] in ('respawn-pane', 'kill-pane', 'kill-session') for c in calls))
        self.assertEqual(sum(c[0] == 'set-option' and '-p' in c
                             and c[-2:] == ['remain-on-exit', 'on'] for c in calls), 4)

    def test_failed_worker_stops_while_other_workers_continue(self):
        # The fake evaluator's first calls wait for both models to start. This
        # fails if one model blocks the other from launching; no real data loads.
        self.stub('python', '''#!/usr/bin/env python3
import json, os, sys, time
from pathlib import Path
args = sys.argv[2:]
model = args[args.index('--model') + 1]
index = int(args[args.index('--problem-index') + 1])
root = Path(os.environ['RUNNER_TEST_ROOT'])
assert os.environ['WARMSTART_TEST_ACTIVATED'] == '1'
assert os.environ['OMP_NUM_THREADS'] == '1'
assert '--time-limit' not in args
(root / f'{model}_{index}.json').write_text(json.dumps(args))
if index == 1:
    deadline = time.monotonic() + 5
    while not all((root / f'{name}_1.json').exists() for name in ('ws', 'CP-SAT')):
        if time.monotonic() > deadline:
            sys.exit(99)
        time.sleep(0.02)
sys.exit(7 if model == 'ws' and index == 2 else 0)
''')
        workers = []
        for worker_id, model, seed in ((1, 'ws', 11), (2, 'CP-SAT', 13)):
            workers.append(subprocess.Popen([
                'bash', str(self.script), '--worker', 'mock_640', str(worker_id), model,
                str(seed), '1', '3', evaluation.ENV_640, '.venv'],
                cwd='/', env=self.env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        try:
            self.assertEqual(workers[0].wait(timeout=15), 7)
            self.assertEqual(workers[1].wait(timeout=15), 0)
        finally:
            for process in workers:
                if process.poll() is None:
                    process.kill()
                    process.wait()
        for model, count in (('ws', 2), ('CP-SAT', 3)):
            for index in range(1, count + 1):
                self.assertTrue((self.root / f'{model}_{index}.json').exists())
        self.assertFalse((self.root / 'ws_3.json').exists())
        calls = [json.loads(line) for line in (self.root / 'tmux.jsonl').read_text().splitlines()]
        statuses = [c[-1] for c in calls if c[0] == 'set-option']
        self.assertIn('ws | seed 11 | Failed problem 2 (exit 7) | Completed: 1 | Failed: 1', statuses)
        self.assertIn('CP-SAT | seed 13 | Finished | Completed: 3 | Failed: 0', statuses)

    def test_failure_leaves_traceback_retry_command_and_activated_debug_shell(self):
        self.stub('python', '#!/bin/sh\necho "Traceback: simulated evaluation failure" >&2\nexit 7\n')
        result = subprocess.run([
            'bash', str(self.script), '--pane', 'mock_640', '1', 'ws', '11',
            '1', '3', evaluation.ENV_640, '.venv', str(self.root / 'worker_1.log')],
            cwd='/', env={**self.env, 'TMUX_PANE': '%42'},
            input='printf "DEBUG_SHELL_READY %s\\n" "$WARMSTART_TEST_ACTIVATED"\nexit\n',
            text=True, capture_output=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Traceback: simulated evaluation failure', result.stderr)
        self.assertIn('Worker exited with status 7', result.stdout)
        self.assertIn('Retry this problem in the debug shell: python -u', result.stdout)
        self.assertIn('--problem-index 1 --model ws --seed 11', result.stdout)
        self.assertIn('DEBUG_SHELL_READY 1', result.stdout)
        self.assertNotIn('Starting ws, seed 11, problem 2', result.stdout)
        calls = [json.loads(line) for line in (self.root / 'tmux.jsonl').read_text().splitlines()]
        self.assertTrue(any(c[:4] == ['pipe-pane', '-o', '-t', '%42'] for c in calls))

    def test_unexpected_worker_exit_also_keeps_debug_shell(self):
        (self.root / '.venv/bin/activate').unlink()
        result = subprocess.run([
            'bash', str(self.script), '--pane', 'mock_640', '1', 'ws', '11',
            '1', '3', evaluation.ENV_640, '.venv', str(self.root / 'worker_1.log')],
            cwd='/', env=self.env, input='echo UNEXPECTED_ERROR_DEBUG_SHELL\nexit\n',
            text=True, capture_output=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Worker exited with status 1', result.stdout)
        self.assertIn('UNEXPECTED_ERROR_DEBUG_SHELL', result.stdout)

    def test_launcher_failure_never_deletes_existing_session(self):
        self.stub('tmux', '''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
with (Path(os.environ['RUNNER_TEST_ROOT']) / 'tmux.jsonl').open('a') as stream:
    stream.write(json.dumps(sys.argv[1:]) + '\\n')
if sys.argv[1] == 'has-session':
    sys.exit(1)
if sys.argv[1] == 'split-window':
    sys.exit(9)
if sys.argv[1] == 'new-session':
    print('%1')
''')
        result = subprocess.run(['bash', str(self.script)], cwd='/', env=self.env,
                                capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 9)
        self.assertIn('Existing panes and logs have been preserved', result.stderr)
        calls = [json.loads(line) for line in (self.root / 'tmux.jsonl').read_text().splitlines()]
        self.assertFalse(any(c[0] == 'kill-session' for c in calls))

    def test_stopping_worker_terminates_inflight_evaluation(self):
        self.stub('python', '''#!/usr/bin/env python3
import os, signal, sys, time
from pathlib import Path
root = Path(os.environ['RUNNER_TEST_ROOT'])
def stop(signum, frame):
    (root / 'terminated').touch()
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
(root / 'started').touch()
while True:
    time.sleep(0.02)
''')
        process = subprocess.Popen([
            'bash', str(self.script), '--worker', 'mock_640', '1', 'ws', '11',
            '1', '3', evaluation.ENV_640, '.venv'], cwd='/', env=self.env,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 5
            while not (self.root / 'started').exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue((self.root / 'started').exists())
            process.send_signal(signal.SIGHUP)
            self.assertEqual(process.wait(timeout=5), 129)
            self.assertTrue((self.root / 'terminated').exists())
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


if __name__ == '__main__':
    unittest.main()
