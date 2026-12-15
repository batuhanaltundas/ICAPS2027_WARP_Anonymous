"""Run the warm-start analysis and publish HTML and ICAPS appendix tables."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

# Direct script execution must also resolve the shared figure-metric helpers.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from statistical_analysis.workflow.group_letters import write_groups
from statistical_analysis.workflow.primary_data import prepare_primary
from statistical_analysis.workflow.quality_data import prepare_quality
from statistical_analysis.workflow.schedules import analyze_schedules
from statistical_analysis.workflow.settings import BUDGETS, INITIAL_METRICS, MAX_640_PROBLEM, METRICS, input_name

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parent
CODE = HERE / "workflow"
DEFAULT_RUNS = REPOSITORY / "output" / "analysis"


@contextmanager
def default_run_lock(destination):
    with (destination / ".run.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Another default analysis is using {destination}.") from error
        yield


def remove_run_directory(path):
    if path.resolve() != path:
        raise RuntimeError(f"Expected a local run directory at {path}.")
    shutil.rmtree(path)


def replace_run_directory(source, destination):
    """Allow preview and indexing handles time to close."""
    for attempt in range(6):
        try:
            source.replace(destination)
            return
        except PermissionError:
            if attempt == 5:
                raise RuntimeError(
                    f"Could not move {source.name} to {destination.name}. Close any previews "
                    "or terminals using these folders, then rerun with --publish-only. "
                    f"The completed results remain in {source.name}."
                ) from None
            time.sleep(1)


def publish_completed(destination):
    """Publish a completed working copy, retaining it if publication fails."""
    latest = destination / "latest"
    working = destination / ".in-progress"
    previous = destination / ".previous"
    status_path = working / "status.json"
    if not status_path.is_file() or json.loads(
        status_path.read_text(encoding="utf-8-sig")
    ).get("state") != "complete":
        raise RuntimeError(f"No completed analysis is ready to publish in {working}.")
    if previous.exists():
        if latest.exists():
            remove_run_directory(previous)
        else:
            replace_run_directory(previous, latest)
    if latest.exists():
        replace_run_directory(latest, previous)
    try:
        replace_run_directory(working, latest)
    except Exception:
        if previous.exists():
            replace_run_directory(previous, latest)
        raise
    if previous.exists():
        remove_run_directory(previous)
    print(f"Published analysis in {latest.parent.name}/latest/", flush=True)
    return 0


def run_default(source, destination, rscript):
    destination.mkdir(parents=True, exist_ok=True)
    working = destination / ".in-progress"
    previous = destination / ".previous"
    latest = destination / "latest"
    with default_run_lock(destination):
        if previous.exists():
            if latest.exists():
                remove_run_directory(previous)
            else:
                replace_run_directory(previous, latest)

        if working.exists():
            status_path = working / "status.json"
            state = json.loads(status_path.read_text(encoding="utf-8-sig"))["state"] if status_path.is_file() else None
            if state == "complete":
                return publish_completed(destination)
            if state not in ("failed", "stopped"):
                raise RuntimeError(
                    f"An interrupted analysis remains in {working}. Confirm its workers have exited "
                    "and move the working directory aside before rerunning."
                )
            remove_run_directory(working)

        working.mkdir()
        print(f"Run directory: {working.name}", flush=True)
        result = analyze(source, working, rscript)
        if result:
            return result

        return publish_completed(destination)


def freeze_inputs(source, destination):
    # The portable runner verifies and stages its snapshot directly into inputs/.
    if destination != source:
        destination.mkdir()
    hashes = {}
    for scale in BUDGETS:
        name = input_name(scale)
        copy = destination / name
        if destination != source:
            shutil.copyfile(source / name, copy)
        hashes[name] = hashlib.sha256(copy.read_bytes()).hexdigest()
    (destination.parent / "snapshot_manifest.json").write_text(
        json.dumps({"source": "evaluation_results" if destination == source else source.name, "sha256": hashes,
                    "max_640_problem": MAX_640_PROBLEM,
                    "npi_no_feasible_incumbent_percent": 100,
                    "npdi": "Existing primal-dual formula; retains dual progress",
                    "oa_no_feasible_incumbent": 0,
                    "overhead_policy": "When supplied: solver events shift by generation plus Overhead Time within the unchanged budget; a feasible initial schedule is available at generation end, including initial-optimum attainment; partial schedules retain the upper fallback",
                    "reported_primary_endpoints": list(METRICS)}, indent=2) + "\n", encoding="utf-8")


def set_status(run, state, **details):
    status = run / "status.json"
    temporary = status.with_suffix(".tmp")
    temporary.write_text(json.dumps({"state": state, **details}, indent=2) + "\n", encoding="utf-8")
    temporary.replace(status)
    print(state, flush=True)


def start_job(command, log_path, env=None):
    print(f"Starting {log_path.stem} (logs/{log_path.name})", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        return subprocess.Popen(command, cwd=REPOSITORY, env=env,
                                stdout=log, stderr=subprocess.STDOUT)


def run_job(command, log_path, env=None, refresh=None):
    with start_job(command, log_path, env) as process:
        try:
            while True:
                try:
                    return_code = process.wait(timeout=2)
                    break
                except subprocess.TimeoutExpired:
                    if refresh:
                        refresh()
        except (Exception, KeyboardInterrupt):
            if process.poll() is None:
                process.terminate()
                process.wait()
            raise
        if return_code:
            raise RuntimeError(f"{log_path.stem} failed. See logs/{log_path.name}.")


def r_environment():
    environment = os.environ.copy()
    local_packages = HERE / ".r-library"
    if local_packages.is_dir():
        libraries = [str(local_packages)]
        if environment.get("R_LIBS"):
            libraries.append(environment["R_LIBS"])
        environment["R_LIBS"] = os.pathsep.join(libraries)
    return environment


def run_selected_seed_reports(run, rscript):
    """Reuse saved primary fits for the separate 320-selected 640-task reports."""
    run_job([sys.executable, str(HERE / "investigations/selected_seed_contrasts/run.py"),
             "--run-dir", str(run), "--rscript", rscript],
            run / "logs/selected_seed_contrasts.log", r_environment())
    run_job([sys.executable, "-m", "figures.make_hourly_640_table",
             "--data-dir", str(run / "inputs"), "--output-dir", str(run / "report"),
             "--selection-scale", "r48_t320", "--best-seed-only"],
            run / "logs/selected_seed_report.log")


def run_table1_heatmap(run):
    run_job([sys.executable, "-m", "figures.make_tto_oa_heatmap", "--run-dir", str(run)],
            run / "logs/table1_heatmap.log")


def resume_cox(destination, rscript):
    """Refit only Cox in a frozen working copy, then publish the complete run."""
    from statistical_analysis.workflow.reports import write_reports

    run = destination / ".in-progress"
    status = json.loads((run / "status.json").read_text(encoding="utf-8-sig"))
    if status["state"] not in ("failed", "stopped"):
        raise RuntimeError("Resume Cox only after the previous run has stopped.")
    grouped = [metric for metric in status["grouped"] if metric != "time"]
    completed = status["completed"]
    required = (set(METRICS) - {"time"}) | set(INITIAL_METRICS)
    if not required.issubset(grouped) or not {"initial_quality", "schedules", "figures"}.issubset(completed):
        raise RuntimeError("The working copy must have completed all non-Cox stages.")
    manifest = json.loads((run / "snapshot_manifest.json").read_text(encoding="utf-8-sig"))
    for name, expected in manifest["sha256"].items():
        if hashlib.sha256((run / "inputs" / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Frozen input changed: {name}.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log = run / "logs" / "cox.log"
    if log.exists():
        shutil.copy2(log, log.with_name(f"cox_before_refit_{stamp}.log"))
    results = run / "results" / "primary"
    command = [rscript, "--vanilla", str(CODE / "fit_primary.R"), str(CODE),
               str(run / "data"), str(results), "time"]
    process = None
    started = time.monotonic()
    try:
        write_reports(run, "pending", grouped, completed)
        process = start_job(command, log, r_environment())
        while True:
            set_status(run, "Fitting Cox", cox="pending", grouped=grouped, completed=completed,
                       cox_pid=process.pid, cox_elapsed_seconds=round(time.monotonic() - started))
            try:
                return_code = process.wait(timeout=30)
                break
            except subprocess.TimeoutExpired:
                pass
        if return_code:
            raise RuntimeError(f"Cox failed with exit code {return_code}. See logs/{log.name}.")
        write_groups(results, ["time"])
        grouped.append("time")
        run_table1_heatmap(run)
        if "table1_heatmap" not in completed:
            completed.append("table1_heatmap")
        run_selected_seed_reports(run, rscript)
        if "selected_seeds" not in completed:
            completed.append("selected_seeds")
        write_reports(run, "complete", grouped, completed)
        set_status(run, "complete", cox="complete", grouped=grouped, completed=completed,
                   cox_elapsed_seconds=round(time.monotonic() - started))
    except (Exception, KeyboardInterrupt) as error:
        if process is not None and process.poll() is None:
            process.terminate()
            process.wait()
        write_reports(run, "failed", [metric for metric in grouped if metric != "time"], completed)
        set_status(run, "failed", cox="failed", grouped=[metric for metric in grouped if metric != "time"],
                   completed=completed, error=str(error).replace(str(run), ".").replace(str(REPOSITORY), "."))
        raise
    return publish_completed(destination)


def analyze(source, run, rscript):
    from statistical_analysis.workflow.reports import write_reports

    logs = run / "logs"
    inputs = run / "inputs"
    data = run / "data"
    results = run / "results"
    primary_results = results / "primary"
    logs.mkdir()
    (primary_results / "models").mkdir(parents=True)
    r_env = r_environment()
    r_prefix = [rscript, "--vanilla"]
    primary = r_prefix + [str(CODE / "fit_primary.R"), str(CODE), str(data), str(primary_results)]
    non_cox_metrics = [metric for metric in METRICS if metric != "time"]

    cox = None
    cox_state = "preparing"
    grouped = []
    completed = []

    def publish(state):
        write_reports(run, cox_state, grouped, completed)
        set_status(run, state, cox=cox_state, grouped=grouped, completed=completed)

    def refresh_cox():
        nonlocal cox_state
        if cox_state != "pending" or cox.poll() is None:
            return
        if cox.returncode:
            cox_state = "failed"
        else:
            write_groups(primary_results, ["time"])
            grouped.append("time")
            cox_state = "complete"
        publish(f"Cox {cox_state}")

    try:
        set_status(run, "preparing")
        freeze_inputs(source, inputs)
        prepare_primary(inputs, data)
        publish("Descriptive reports published")
        cox = start_job(primary + ["time"], logs / "cox.log", r_env)
        cox_state = "pending"
        for metric in non_cox_metrics:
            run_job(primary + [metric], logs / f"{metric}.log", r_env, refresh_cox)
            write_groups(primary_results, [metric])
            grouped.append(metric)
            refresh_cox()
            publish(f"Published {metric}")

        for metric in INITIAL_METRICS:
            prepared_initial = "initial_makespan" if metric == "initial_makespan" else "initial_feasibility"
            pre_warmstart = r_prefix + [str(CODE / "fit_primary.R"), str(CODE),
                                       str(data / prepared_initial), str(primary_results)]
            run_job(pre_warmstart + [metric], logs / f"{metric}.log", r_env, refresh_cox)
            write_groups(primary_results, [metric])
            grouped.append(metric)
            refresh_cox()
            publish(f"Published {metric}")

        reference = data / "reference_optima.csv"
        prepared = data / "initial_quality"
        destination = results / "initial_quality"
        prepare_quality(inputs, reference, prepared)
        (destination / "models").mkdir(parents=True)
        run_job(r_prefix + [str(CODE / "fit_quality.R"), str(prepared), str(destination)],
                logs / "initial_quality.log", r_env, refresh_cox)
        completed.append("initial_quality")
        refresh_cox()
        publish("Published initial_quality")

        analyze_schedules(inputs, results / "schedules")
        completed.append("schedules")
        refresh_cox()
        publish("Published schedule comparisons")
        run_job([sys.executable, "-m", "figures.make_figures",
                 "--data-dir", str(inputs), "--output-dir", str(run / "figures")],
                logs / "figures.log", refresh=refresh_cox)
        completed.append("figures")
        refresh_cox()

        if cox_state == "pending":
            publish("Waiting for Cox")
            cox.wait()
            refresh_cox()
        if cox_state == "complete":
            publish("Generating Table 1 heatmap")
            run_table1_heatmap(run)
            completed.append("table1_heatmap")
            publish("Generating selected-seed reports")
            run_selected_seed_reports(run, rscript)
            completed.append("selected_seeds")
        final_state = "failed" if cox_state == "failed" else "complete"
        publish(final_state)
        return int(final_state == "failed")
    except (Exception, KeyboardInterrupt) as error:
        if cox is not None and cox.poll() is None:
            cox.terminate()
            cox.wait()
            cox_state = "stopped"
        set_status(run, "failed", cox=cox_state, error=str(error).replace(str(run), ".").replace(str(REPOSITORY), "."))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=REPOSITORY / "evaluation_results")
    parser.add_argument("--output-dir", type=Path, help="New directory for this run.")
    parser.add_argument("--rscript", default="Rscript", help="Rscript command or absolute path.")
    parser.add_argument("--publish-only", action="store_true",
                        help="Publish the completed default working copy without fitting models.")
    parser.add_argument("--resume-cox", action="store_true",
                        help="Refit Cox in the stopped default working copy and publish it, retaining completed stages.")
    args = parser.parse_args()
    managed = DEFAULT_RUNS.resolve()
    if args.resume_cox and args.publish_only:
        parser.error("Choose --resume-cox or --publish-only.")
    if args.publish_only:
        if args.output_dir or args.input_dir != REPOSITORY / "evaluation_results":
            parser.error("--publish-only publishes the default working copy; omit input/output overrides.")
        managed.mkdir(parents=True, exist_ok=True)
        with default_run_lock(managed):
            return publish_completed(managed)
    rscript = shutil.which(args.rscript)
    if rscript is None:
        parser.error("Rscript is required. Put it on PATH or supply --rscript.")
    if args.resume_cox:
        if args.output_dir or args.input_dir != REPOSITORY / "evaluation_results":
            parser.error("--resume-cox uses the default working copy; omit input/output overrides.")
        with default_run_lock(managed):
            return resume_cox(managed, rscript)
    source = args.input_dir.resolve()
    if args.output_dir is None:
        return run_default(source, managed, rscript)
    run = args.output_dir.resolve()
    if any(run.is_relative_to(managed / name) for name in ("latest", ".in-progress", ".previous")):
        parser.error("--output-dir must be outside the default run directories.")
    run.mkdir(parents=True)
    print(f"Run directory: {run.name}", flush=True)
    return analyze(source, run, rscript)


if __name__ == "__main__":
    sys.exit(main())
