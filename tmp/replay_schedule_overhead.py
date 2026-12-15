"""Append independently measured schedule overhead to copies of evaluation CSVs.

Times the real feasibility-scoring/filtering path and Gurobi start/solver setup.
Trained neural diving replays its unrecorded empty-schedule phase; inference and
binary fixing already included in Model Run Time are not charged again.
MILP construction, inference, search, startup, and initial environment loading
are excluded. A real Gurobi variable-only scaffold has exactly the original
variables, but no constraints; it is built and cleared OUTSIDE the timer.
Cold CP-SAT/Gurobi rows get zero by convention, not by measurement.
No input CSV or repository implementation is changed. Measurements resume from
an append-only journal; use a separate --output-dir for a fresh measurement run.
"""
import argparse
import ast
import contextlib
import csv
import gc
import hashlib
import inspect
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
from types import FunctionType, MethodType

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'tmp' / 'mplconfig'))

VERSION = 'schedule-replay-v2'
COLUMNS = ['Overhead Time', 'Overhead Feasibility Simulation Time',
           'Overhead Feasibility Filter Time', 'Overhead Warm-Start Setting Time',
           'Overhead Observation Preparation Time', 'Overhead Status', 'Overhead Error']
WEIGHTS = dict(makespan=1., tardiness=1., waiting_time=1., capacity_violation=1.,
               solver_time=0., warmstart_solution=0., warmstart_alltimes=0.,
               primal_reward=0., primal_accept_reward=0., primal_feasible_reward=0.)


class Prepared(Exception):
    pass


def preparation_only(function, method, timings):
    """Copy the original solver and stop immediately before optimizer search."""
    tree = ast.parse(inspect.getsource(function))
    replacements = 0
    class StopSearch(ast.NodeTransformer):
        def visit_Call(self, node):
            nonlocal replacements
            if isinstance(node.func, ast.Attribute) and node.func.attr == method:
                replacements += 1
                return ast.copy_location(ast.Call(
                    func=ast.Name(id='_stop_before_search', ctx=ast.Load()),
                    args=[node.func.value], keywords=[]), node)
            return self.generic_visit(node)
    tree = ast.fix_missing_locations(StopSearch().visit(tree))
    if replacements != 1:
        raise RuntimeError(f'Unexpected search boundary in {function.__name__}: {replacements}')
    namespace = function.__globals__.copy()
    original_builder = namespace['get_constraints']
    def timed_builder(*positional, **keyword):
        start = time.perf_counter()
        result = original_builder(*positional, **keyword)
        timings['model_build_s'] = time.perf_counter() - start
        return result
    def stop_before_search(model):
        raise Prepared(model)
    namespace.update(get_constraints=timed_builder,
                     _stop_before_search=stop_before_search)
    exec(compile(tree, '<preparation_only>', 'exec'), namespace)
    return namespace[function.__name__]


def clone(function, replacements):
    namespace = dict(function.__globals__, **replacements)
    result = FunctionType(function.__code__, namespace, function.__name__,
                          function.__defaults__, function.__closure__)
    result.__kwdefaults__ = function.__kwdefaults__
    return result


def variable_scaffold_builder(builder):
    """Keep original variable declarations through first update; omit constraints."""
    tree = ast.parse(inspect.getsource(builder))
    function = tree.body[0]
    for index, statement in enumerate(function.body):
        if (isinstance(statement, ast.Expr)
                and isinstance(statement.value, ast.Call)
                and isinstance(statement.value.func, ast.Attribute)
                and isinstance(statement.value.func.value, ast.Name)
                and statement.value.func.value.id == 'm'
                and statement.value.func.attr == 'update'):
            function.body = function.body[:index + 1] + ast.parse(
                'return m, m.getVarByName("mk")').body
            break
    else:
        raise RuntimeError('Original variable declaration boundary changed')
    namespace = builder.__globals__.copy()
    exec(compile(ast.fix_missing_locations(tree), '<variable_scaffold>', 'exec'), namespace)
    return namespace[builder.__name__]


def parse_schedule(value, env):
    if value in ('', '-'):
        return []
    schedule = [tuple(map(int, action.split('@'))) for action in value.split(';')]
    seen = set()
    for task, agent in schedule:
        if not (0 <= task < env.num_tasks and 0 <= agent < env.num_agents):
            raise ValueError('Saved schedule has out-of-range task/agent')
        if task in seen:
            raise ValueError('Saved schedule repeats a task')
        seen.add(task)
    return schedule


def row_kind(row, args):
    model = row['Model Name']
    config = row['Configuration']
    if model == 'CP-SAT' or model.startswith('Gurobi') or model == 'No Warm-Start':
        return 'baseline_zero'
    if model in ('Improved EDF', 'EDF', 'SPT'):
        return 'replay'
    if model == 'neural_diving' and re.fullmatch(r'c(?:33|50|67)_greedy', config):
        return 'replay'
    allowed = ('hgt_edge_resnet_v3', 'hgt_resnet_v3')
    if args.include_legacy:
        allowed += ('hgt_edge_resnet',)
    if model in allowed and config in args.configurations.split(','):
        return 'replay'
    return 'not_selected'


def row_key(source, row, index, direct_observation=False):
    original = {key: value for key, value in row.items() if key not in COLUMNS}
    encoded = json.dumps([VERSION, direct_observation, source.name, index, original], sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def row_signature(row):
    return json.dumps({key: value for key, value in row.items() if key not in COLUMNS}, sort_keys=True)


def load_csv(path):
    """Read original data separately from any existing live/replayed timings."""
    rows, measurements = [], {}
    with path.open() as stream:
        reader = csv.DictReader(stream)
        columns = [column for column in reader.fieldnames if column not in COLUMNS]
        for index, saved in enumerate(reader):
            original = {column: saved[column] for column in columns}
            rows.append(original)
            values = {column: saved.get(column, '') for column in COLUMNS}
            if any(value not in ('', '-', None) for value in values.values()):
                measurements[row_signature(original)] = values
                measurements[index, row_signature(original)] = values
    return columns, rows, measurements


def feasible_partial_start(env, schedule):
    """Use the original feasibility/rollback helper without unused graph outputs."""
    bound = env.greedy_feasible_subsequence_from_schedule
    function = getattr(bound, '__func__', None)
    if not isinstance(function, FunctionType) or 'SchedulingEnvironment' not in function.__globals__:
        return bound(schedule)
    environment_type = function.__globals__['SchedulingEnvironment']
    def simulator(*args, **kwargs):
        temporary = environment_type(*args, **kwargs)
        temporary.get_observation = lambda: {}
        return temporary
    filtered = clone(function, {'SchedulingEnvironment': simulator})
    return filtered(env, schedule)


def measure(env, schedule, scaffold, objective, args, milp, grb, observation_s=None,
            trained_neural_diving=False, allow_partial_start=False, fallback_details=None):
    if trained_neural_diving and schedule:
        raise ValueError('Trained neural diving must have an empty Pre-Warmstart Schedule')
    spans = {}
    # Clear previous row's starts outside the timer to emulate a new model.
    variables = scaffold.getVars()
    scaffold.setAttr('Start', variables, [grb.UNDEFINED] * len(variables))
    scaffold.update()
    def existing_variables(*positional, **keyword):
        return scaffold, objective
    solver = clone(milp.warmstart_MILP, {'get_constraints': existing_variables})
    prepared = preparation_only(solver, 'optimize', spans)
    original_filter = env.greedy_feasible_subsequence_from_schedule
    def timed_filter(self, *positional, **keyword):
        start = time.perf_counter()
        kept = original_filter(*positional, **keyword)
        spans['filter_s'] = time.perf_counter() - start
        return kept
    env.greedy_feasible_subsequence_from_schedule = MethodType(timed_filter, env)
    if observation_s is not None:
        # get_continuous_score discards reset()'s observation. Keep the actual
        # state reset and replay; charge the separately measured identical graph.
        env.get_observation = lambda: {}
    def timed_solver(*positional, **keyword):
        start = time.perf_counter()
        try:
            prepared(*positional, **keyword)
        finally:
            spans['setting_s'] = time.perf_counter() - start
    scorer = clone(inspect.unwrap(env.get_continuous_score.__func__),
                   {'warmstart_MILP': timed_solver})
    failure = None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            start = time.perf_counter()
            try:
                scorer(env, schedule, score_weights=WEIGHTS,
                       time_limit=getattr(args, 'current_time_limit', 30.),
                       use_heuristics=2, evaluation=True, milp_seeds=[args.current_seed])
            except Prepared as stopped:
                total = time.perf_counter() - start
                assert stopped.args[0] is scaffold
            except Exception as error:
                total = time.perf_counter() - start
                failure = error
            else:
                raise RuntimeError('Replay did not reach MIP-start preparation')
    finally:
        del env.greedy_feasible_subsequence_from_schedule
        if observation_s is not None:
            del env.get_observation
    if failure is not None:
        if not allow_partial_start or str(failure) != 'Prerequisite Task is not in the schedule':
            raise failure
        # The failed simulation never reached solver setup. Replay the available
        # actions with the existing rollback-capable feasibility helper, then
        # install that feasible subsequence without running optimization.
        failed_simulation = total
        with contextlib.redirect_stdout(io.StringIO()):
            start = time.perf_counter()
            kept = feasible_partial_start(env, schedule)
            filtering = time.perf_counter() - start
            start = time.perf_counter()
            try:
                prepared(env, kept, verbose=False,
                         time_limit=getattr(args, 'current_time_limit', 30.),
                         use_heuristics=2, milp_seeds=[args.current_seed])
            except Prepared as stopped:
                setting = time.perf_counter() - start - spans['model_build_s']
                assert stopped.args[0] is scaffold
            else:
                raise RuntimeError('Partial-start fallback did not reach search entry')
        observation = observation_s or 0.
        values = dict(zip(COLUMNS, [
            failed_simulation + filtering + setting + observation,
            failed_simulation, filtering, setting, observation,
            'measured_partial_fallback',
            f'{failure}; feasible partial start retained {len(kept)}/{len(schedule)} actions',
        ]))
        if fallback_details is not None:
            fallback_details.update(original_error=str(failure), partial_start=kept,
                                    available_actions=len(schedule), retained_actions=len(kept),
                                    unused_filter_observations_omitted=True)
        assert all(math.isfinite(values[key]) and values[key] >= 0 for key in COLUMNS[:5])
        return values
    setting = spans['setting_s']
    filtering = spans['filter_s']
    # The existing-variables callback does no model construction. Subtract its
    # tiny call time, also preventing double counting of any scaffold reuse.
    reuse = spans['model_build_s']
    observation = observation_s or 0.
    result = dict(zip(COLUMNS, [total - reuse + observation,
                               total - setting - filtering,
                               filtering, setting - reuse, observation,
                               'measured_shared_observation' if observation_s is not None else 'measured']))
    assert all(math.isfinite(result[key]) and result[key] >= 0 for key in COLUMNS[:5])
    return result


def write_summary(output):
    groups = {}
    for path in sorted(output.glob('warmstart_eval_*.csv')):
        with path.open() as stream:
            for row in csv.DictReader(stream):
                if row.get('Overhead Status') not in ('measured', 'measured_shared_observation',
                                                      'measured_partial_fallback', 'baseline_zero'):
                    continue
                group = (row['Environment'], row['Model Name'], row['Configuration'])
                groups.setdefault(group, []).append(float(row['Overhead Time']))
    with (output / 'overhead_summary.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['Environment', 'Model Name', 'Configuration', 'Rows',
                         'Mean Overhead Time', 'Median Overhead Time',
                         'P95 Overhead Time', 'Max Overhead Time'])
        for key, values in sorted(groups.items()):
            values.sort()
            writer.writerow([*key, len(values), statistics.mean(values),
                             statistics.median(values), values[math.ceil(.95*len(values))-1], max(values)])


def run_parallel(args, sources, output):
    """Run one CSV per process, with private journals/logs and a shared summary."""
    pending = list(sources)
    active = []
    completed = 0
    metadata = dict(version=VERSION, platform=platform.platform(), python=sys.version,
                    executable=sys.executable, arguments=vars(args),
                    workers=min(args.workers, len(sources)),
                    sources=[str(source) for source in sources],
                    execution='Independent CSV worker processes; concurrent wall-clock measurements')
    (output / 'metadata.json').write_text(json.dumps(metadata, default=str, indent=2))
    try:
        while pending or active:
            while pending and len(active) < args.workers:
                source = pending.pop(0)
                worker_output = output / '_workers' / source.stem
                worker_output.mkdir(parents=True, exist_ok=True)
                command = [sys.executable, str(Path(__file__).resolve()),
                           '--input', str(source), '--output-dir', str(worker_output),
                           '--workers', '1', '--configurations', args.configurations]
                if args.models:
                    command.extend(['--models', *args.models])
                if args.force:
                    command.append('--force')
                for flag, value in (('--limit', args.limit), ('--seeds', args.seeds),
                                    ('--problems', args.problems)):
                    if value is not None:
                        command.extend([flag, str(value)])
                for flag, enabled in (('--direct-observation', args.direct_observation),
                                      ('--include-legacy', args.include_legacy)):
                    if enabled:
                        command.append(flag)
                log = (worker_output / 'run.log').open('a', buffering=1)
                previous = output / source.name
                if previous.is_file() and not (worker_output / source.name).exists():
                    shutil.copyfile(previous, worker_output / source.name)
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
                active.append((process, source, worker_output, log))
                print(f'Started {source.name} (PID {process.pid})', flush=True)
            finished = []
            for item in active:
                process, source, worker_output, log = item
                code = process.poll()
                if code is None:
                    continue
                log.close()
                if code:
                    raise RuntimeError(f'{source.name} failed with exit code {code}; '
                                       f'see {worker_output / "run.log"}')
                destination = output / source.name
                temporary = destination.with_suffix('.csv.partial')
                shutil.copyfile(worker_output / source.name, temporary)
                temporary.replace(destination)
                completed += 1
                print(f'Completed {completed}/{len(sources)}: {source.name}', flush=True)
                write_summary(output)
                finished.append(item)
            active = [item for item in active if item not in finished]
            if active:
                time.sleep(.5)
    finally:
        for process, _, _, log in active:
            if process.poll() is None:
                process.terminate()
        for process, _, _, log in active:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', nargs='*', type=Path)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'tmp' / 'overhead_results')
    parser.add_argument('--workers', type=int, default=3,
                        help='Concurrent CSV processes (default: 3); use 1 for sequential timing')
    parser.add_argument('--models', nargs='+', help='Exact CSV Model Name values to measure, e.g. "Improved EDF"')
    parser.add_argument('--force', action='store_true',
                        help='Remeasure selected models; requires --models and preserves other measurements')
    parser.add_argument('--configurations', default='ws,ms,primal,primal_accept,primal_feasible')
    parser.add_argument('--include-legacy', action='store_true')
    parser.add_argument('--include-640', action='store_true',
                        help='Include 640 tasks in default input discovery; an explicit --input also allows it')
    parser.add_argument('--direct-observation', action='store_true',
                        help='Rebuild observations in every timed row instead of measuring once per problem')
    parser.add_argument('--limit', type=int, help='Maximum replay rows per input file; other rows explicitly marked')
    parser.add_argument('--seeds', help='Optional comma-separated seeds')
    parser.add_argument('--problems', help='Optional comma-separated problem indices')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if args.workers < 1:
        parser.error('--workers must be positive')
    if args.force and not args.models:
        parser.error('--force requires --models to limit which measurements are replaced')
    output = args.output_dir.resolve()
    if not output.is_relative_to((ROOT / 'tmp').resolve()):
        parser.error('Output must be inside the repository tmp directory')
    output.mkdir(parents=True, exist_ok=True)
    sources = args.input or [path for path in sorted((ROOT / 'evaluation_results').glob('warmstart_eval_*.csv'))
                             if not path.stem.endswith('_training')
                             and (args.include_640 or '_t640_' not in path.name)]
    sources = [path.resolve() for path in sources]
    results_directory = (ROOT / 'evaluation_results').resolve()
    if any(path.parent != results_directory for path in sources):
        parser.error('Inputs must be original CSVs inside evaluation_results/')
    # Start larger files first to avoid leaving the largest job until last.
    def source_size(path):
        match = re.search(r'_r(\d+)_t(\d+)_', path.name)
        return (int(match[2]), int(match[1])) if match else (0, 0)
    sources.sort(key=source_size, reverse=True)
    if len({path.name for path in sources}) != len(sources):
        parser.error('Input filenames must be unique')
    if any(path.parent == output for path in sources):
        parser.error('Input CSVs must be outside the output directory')
    if args.workers > 1 and len(sources) > 1:
        run_parallel(args, sources, output)
        return
    seeds = set(args.seeds.split(',')) if args.seeds else None
    problems = set(args.problems.split(',')) if args.problems else None
    import gurobipy
    import scheduling.environment as environment
    import solvers.milp_solver as milp
    build_scaffold = variable_scaffold_builder(milp.get_constraints)
    metadata = dict(version=VERSION, platform=platform.platform(), python=sys.version,
                    executable=sys.executable, gurobi=gurobipy.gurobi.version(),
                    arguments=vars(args), units='seconds',
                    scope='Feasibility simulation (including scorer reset/observation), filtering, '
                    'and warm-start setting. Initial environment loading, inference, MILP construction, '
                    'search, post-solve extraction, imports and checkpoint loading excluded. '
                    'Starts are applied using the original function to a real variable-only Gurobi model. '
                    'Baseline zero is assigned by convention. Each selected CSV row is measured separately; '
                    'By default the schedule-independent initial-state get_observation() is measured '
                    'once per problem and added as its own component to every row; the real state reset '
                    'and schedule-dependent simulation/filtering/setting are measured per row. '
                    '--direct-observation instead times graph generation inside every row. '
                    'Resume reuses only identical source rows, never different seeds or schedules. '
                    'For trained neural_diving rows, NeuralDivingEvaluation.evaluate already records '
                    'model construction, inference and variable fixing in Model Run Time. Replay '
                    'measures its subsequent empty-schedule scoring/filtering/solver-setup phase; '
                    'those previously recorded operations are not charged again. Prefix dives excluded. '
                    'Improved EDF prerequisite failures are retried using the existing feasible-subsequence '
                    'helper and partial MIP-start setup, without optimization. Unused observation '
                    'outputs inside the fallback filter are omitted; its feasibility checks and '
                    'rollback state are unchanged. Their total includes the '
                    'failed attempt and fallback; raw saved schedules remain unchanged. Fallback status '
                    'and error are explicit, and the retained start is stored in the journal.')
    (output / 'metadata.json').write_text(json.dumps(metadata, default=str, indent=2))
    cache = {}
    journal = output / 'measurements.jsonl'
    if journal.exists():
        for line in journal.read_text().splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue  # Tolerate an interrupted final journal line.
            cache[record['key']] = record['values']
    with journal.open('a', buffering=1) as checkpoint:
        for source in sources:
            original_columns, rows, live_measurements = load_csv(source)
            destination = output / source.name
            published = load_csv(destination)[2] if destination.is_file() else {}
            # Group work by problem to reuse only untimed scaffold construction.
            jobs = {}
            cached_observations = {}
            replayed = 0
            for index, row in enumerate(rows):
                kind = row_kind(row, args)
                key = row_key(source, row, index, args.direct_observation)
                signature = row_signature(row)
                stored = (live_measurements.get((index, signature)) or live_measurements.get(signature)
                          or cache.get(key) or published.get((index, signature)) or published.get(signature))
                values = {column: '' for column in COLUMNS}
                values['Overhead Status'] = kind
                if not args.force and stored and (stored.get('Overhead Status') == 'measured_shared_observation'
                               or (stored.get('Overhead Status') == 'measured_partial_fallback'
                                   and not args.direct_observation)):
                    job = (row['Environment'], row['Problem Index'])
                    cached_observations.setdefault(job, float(stored['Overhead Observation Preparation Time']))
                if kind == 'baseline_zero':
                    if stored and stored.get('Overhead Status') == 'baseline_zero':
                        values = stored
                    else:
                        values.update({column: 0. for column in COLUMNS[:5]})
                elif kind == 'replay':
                    if ((args.models and row['Model Name'] not in args.models)
                            or (seeds and row['Seed'] not in seeds)
                            or (problems and row['Problem Index'] not in problems)
                            or (args.limit is not None and replayed >= args.limit)):
                        values = stored or dict.fromkeys(COLUMNS, '')
                        if not stored:
                            values['Overhead Status'] = 'not_selected'
                    else:
                        replayed += 1
                        retry_partial = (row['Model Name'] == 'Improved EDF' and stored
                                         and stored.get('Overhead Status') == 'replay_error')
                        if (stored and not args.force and not retry_partial
                                and stored.get('Overhead Status') in (
                                    'measured', 'measured_shared_observation',
                                    'measured_partial_fallback', 'baseline_zero', 'replay_error')):
                            values = stored
                        else:
                            job = (row['Environment'], row['Problem Index'])
                            jobs.setdefault(job, []).append((index, key))
                elif stored:
                    values = stored
                row.update(values)
            completed = 0
            total = sum(map(len, jobs.values()))
            print(f'{source.name}: {len(rows)} rows; {total} new replays', flush=True)
            for (name, problem), pending in jobs.items():
                path = ROOT / 'new_data' / name / f'problem_{int(problem):05d}.json'
                if not path.is_file():
                    raise FileNotFoundError(path)
                with contextlib.redirect_stdout(io.StringIO()):
                    # Reuse untimed problem data. The original scorer resets
                    # all simulation state independently inside each row timer.
                    build_env = environment.SchedulingEnvironment(str(path), mode='euclidean', reward_mode='base')
                    scaffold, objective = build_scaffold(build_env, verbose=False)
                    observation_s = None
                    if not args.direct_observation:
                        # A fresh environment already has its initial task and
                        # agent states. reset() also establishes the counters.
                        # Suppress its untimed observation, then time just the
                        # graph generation that is shared by all replay rows.
                        if (name, problem) in cached_observations:
                            observation_s = cached_observations[name, problem]
                        else:
                            build_env.get_observation = lambda: {}
                            build_env.reset()
                            del build_env.get_observation
                            start = time.perf_counter()
                            observation = build_env.get_observation()
                            observation_s = time.perf_counter() - start
                            del observation
                    env = build_env
                try:
                    for index, key in pending:
                        row = rows[index]
                        schedule = parse_schedule(row['Pre-Warmstart Schedule'], env)
                        args.current_seed = int(row['Seed'])
                        args.current_time_limit = float(row['Warm-Start Max Time Limit'])
                        fallback = {}
                        try:
                            values = measure(env, schedule, scaffold, objective, args, milp,
                                             gurobipy.GRB, observation_s,
                                             trained_neural_diving=row['Model Name'] == 'neural_diving',
                                             allow_partial_start=row['Model Name'] == 'Improved EDF',
                                             fallback_details=fallback)
                        except Exception as error:
                            # Historical timeout rows may contain partial starts
                            # rejected by the current scorer. Never invent a time
                            # or change the saved actions to make a replay pass.
                            if str(error) != 'Prerequisite Task is not in the schedule':
                                raise
                            values = {column: '' for column in COLUMNS}
                            values.update({'Overhead Status': 'replay_error',
                                           'Overhead Error': str(error)})
                            print(f'  replay_error: {row["Model Name"]}, '
                                  f'problem {problem}, seed {row["Seed"]}: {error}', flush=True)
                        row.update(values)
                        cache[key] = values
                        record = dict(key=key, values=values)
                        if fallback:
                            record['fallback'] = fallback
                            print(f'  partial fallback: Improved EDF, problem {problem}, seed '
                                  f'{row["Seed"]}: {fallback["retained_actions"]}/'
                                  f'{fallback["available_actions"]} actions retained', flush=True)
                        checkpoint.write(json.dumps(record) + '\n')
                        completed += 1
                    print(f'  problem {problem}: {completed}/{total} measured', flush=True)
                finally:
                    scaffold.dispose()
                    del env, build_env
                    gc.collect()
            destination = output / source.name
            temporary = destination.with_suffix('.csv.partial')
            with temporary.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=original_columns + COLUMNS)
                writer.writeheader()
                writer.writerows(rows)
            temporary.replace(destination)
            write_summary(output)
            print(f'Wrote {destination}', flush=True)


if __name__ == '__main__':
    main()
