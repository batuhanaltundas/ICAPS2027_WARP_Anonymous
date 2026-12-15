# Saved-schedule overhead replay

## Live evaluation logging

The updated `evaluation/evaluate_warmstart.py` automatically records the same
seven overhead columns while the actual evaluation runs. No separate replay is
needed for new evaluation rows. It measures each row's real scoring observation,
feasibility simulation/filtering, and solver/start setup, with status `measured`.
The MILP solver reports setup time separately from model construction and search.
There is no extra inference or solve. Existing generation/search budgets and
trajectory timestamps retain their original meaning; overhead is logged separately.

The total remains the sum of the four component timing columns. Full MILP
construction, checkpoint loading, and the initial GNN input observation remain
excluded. Trained neural diving's generation, construction and bound fixing
remain in its existing `Model Run Time`; only its subsequent scoring/solver setup
enters the additional overhead. Cold CP-SAT/Gurobi rows get zero by convention;
prefix-diving and CP warm-start variants remain unselected.

When an older CSV is opened by the evaluator, its header is extended and old
values are preserved. Historical overhead cells remain blank; resume still skips
already completed rows. No historical timing is inferred or silently remeasured.
Unknown custom columns cause a migration error rather than being discarded.

The archive now also contains the updated `evaluation/evaluate_warmstart.py` and
`solvers/milp_solver.py`. Extract it in the server repository root to install both:

```sh
unzip -o /path/to/tmp.zip
python evaluation/evaluate_warmstart.py --index 1 --model ws
```

Use your usual evaluation target/seed/budget instead of that example. Run the
live-timing checks with `python tmp/test_live_overhead.py`. Scheduler checkpoints
still require the repository's GNN architecture dependencies; the evaluator loads
that scheduler import only when loading a GNN checkpoint.

## Replay historical evaluation rows

Copy this entire `tmp/` folder into the repository root on the server. Activate
that machine's evaluation Python environment, then run from the repository root:

```sh
bash tmp/run_overhead_remote.sh
```

This runs all scales using the server's own measurements. The launcher reads the
held-out `evaluation_results/warmstart_eval_*.csv` files, including 640 tasks. It writes
augmented copies under `tmp/overhead_all_remote/`, preserving every original row,
value, and column. Training and combined CSVs are excluded.
All input CSVs must be inside `evaluation_results/`; no copied input datasets are
used. The scheduling problem definitions are read from the existing `new_data/`.
Each selected row gets `Overhead Time` in seconds and component columns.
`overhead_summary.csv` reports means, medians, 95th percentiles, and maxima.
`metadata.json` records the environment and measurement scope.
Running `python tmp/replay_schedule_overhead.py` directly excludes 640 tasks by
default and writes to `tmp/overhead_results/`. The remote launcher explicitly
includes 640 tasks.

CSV files run in three independent processes by default. Use `--workers 1` for
sequential timing or `--workers N` for another concurrency level. Concurrent
wall-clock measurements share the host's CPU and memory; concurrency is recorded
in the parent metadata. Each worker writes its own journal and log under
`_workers/<input-filename>/`, preventing simultaneous writes to the same files.
The parent publishes completed CSVs and the combined summary in the output root.

## Server requirements and 640-only run

The repository's scheduling/solver modules, `new_data/` instance files, Python
dependencies, and working Gurobi license must already be present on the server.
For only the 640-task scale:

```sh
bash tmp/run_overhead_640.sh
```

Activate that machine's evaluation Python environment first. Alternatively,
`PYTHON=/path/to/python bash tmp/run_overhead_remote.sh` selects an interpreter.
Outputs and resumable measurements are written under `tmp/overhead_all_remote/`.
For only the 640-task scale, run `bash tmp/run_overhead_640.sh`; its output goes
under `tmp/overhead_640_remote/`.
The downloadable `tmp.zip` contains code updates and instructions only. Local regenerated
results remain under `tmp/overhead_results/` and are not bundled into that archive.
To refresh the code-only archive without touching measured results, run:

```sh
python tmp/make_overhead_zip.py
```

The selected methods are `hgt_edge_resnet_v3` / `hgt_resnet_v3` with `ws`, `ms`,
`primal`, `primal_accept`, or `primal_feasible`, plus Improved EDF, EDF, SPT, and
trained `neural_diving` with `c33_greedy`, `c50_greedy`, and `c67_greedy`.
The saved v3 files contain `primal_accept`, rather than a configuration named
`primal`. Older GNN results can be included with `--include-legacy`.
Prefix diving (`dive_ws_*`, `dive_ms_*`, `dive_Improved EDF_*`) and CP warm-start variants have different pipelines
and are explicitly marked `not_selected`, with blank overhead, instead of
silently assigning zero or replaying the wrong pipeline.
If Improved EDF's saved schedule causes the known missing-prerequisite scoring
error, the replay filters the available actions to a feasible partial start and
measures installing that start. It runs no optimizer. The total includes the
failed simulation attempt, fallback filtering, and partial-start setup, plus
the initial observation preparation. Status is `measured_partial_fallback`;
`Overhead Error` retains the error and retained/available action counts.
The raw saved schedule and original solver results remain unchanged. The journal
also records the exact retained actions in its `fallback` entry. Even an empty
retained start is allowed. Previously cached Improved EDF `replay_error` rows
are automatically retried; successful measurements are reused.

The fallback uses the existing feasibility/rollback helper with unused observation
outputs disabled. All agent/task state updates and rejection rollback behavior
are preserved. This is a newly requested replay fallback, not a reconstruction
of a successful historical run: the live evaluator still propagates this scoring
error. Other methods with that error retain blank timings and `replay_error`.

CP-SAT, Gurobi, the empty-start Gurobi variants, and No Warm-Start get zero
overhead by convention (`Overhead Status=baseline_zero`). This is the requested
comparison convention, not a measurement of their actual preprocessing costs.

## What is measured

Trained neural diving follows `NeuralDivingEvaluation.evaluate` in
`evaluation/evaluate_warmstart.py`. Its existing `Model Run Time` includes the
MILP build, neural inference, variable-bound fixing, and model update. Those
operations are preserved in the original CSV column and are not charged again.
The additional overhead replays the subsequent `scorer(env, [], ...)` call:
simulation/reset, feasibility filtering of the empty schedule, and solver
parameter/objective setup using the already-created variable model. No MIP start
is installed for trained neural diving. Its `Pre-Warmstart Schedule` must be empty,
matching the evaluator's return value. Prefix-diving overhead remains excluded.

The original `get_continuous_score` performs the feasibility simulation and
feasible-subsequence filtering. The original `warmstart_MILP` then performs
the MIP-start assignments and parameter setup, stopping immediately before
`optimize()`. Both functions are privately rebound in memory; repository code
is unchanged. No inference, training, or optimizer search is run.

A real Gurobi model is created outside the timer using the original variable
declarations, through the first `model.update()`, with all constraints omitted.
It has the same variable names, types, and bounds as the complete MILP. All starts
are cleared outside the timer before each row. The original `.start` assignments
then execute against real Gurobi variables. This excludes MILP construction
while retaining actual Gurobi API costs for warm-start setting.
Untimed problem data is reused between rows; the original scorer resets all
agent and task state inside each row's timed simulation.

By default, the initial-state observation graph built by the scorer's `reset()`
is timed once per problem. Its value is added to every row in the separate
`Overhead Observation Preparation Time` column. The scorer discards this
observation; each row still executes the original state reset, feasibility
simulation, filter, and start setting independently. This avoids constructing
the same large graph twenty times per problem. Use `--direct-observation` to
time graph generation inside every row instead. Status values distinguish
`measured_shared_observation` from `measured`.

`Overhead Time` is the sum of the four component columns: feasibility simulation,
feasibility filter, warm-start setting, and observation preparation.
The filter includes its own temporary environment construction, as in the
existing implementation. Initial environment loading for the evaluation driver,
the pre-inference observation, checkpoint loading, MILP construction, optimizer
search, and post-solve extraction are excluded. These are current replay
measurements, not recovered historical timings or complete end-to-end runtimes.

## Resume and subsets

To rerun only Improved EDF on the server, use the same output launcher as before:

```sh
unzip -o /path/to/tmp.zip
bash tmp/run_overhead_remote.sh --models "Improved EDF" --force
```

This remeasures Improved EDF across all scales, including 640, while retaining
other models' measurements. For a previous 640-only run:

```sh
bash tmp/run_overhead_640.sh --models "Improved EDF" --force
```

Omit `--force` to reuse successful Improved EDF measurements and retry only its
cached errors or unmeasured rows. `--force` requires explicit `--models` so it
cannot accidentally remeasure every model. Existing journal records are retained;
new records are appended. Unselected rows keep measurements from their journal,
published CSV, or live input columns. CSVs already containing live overhead
columns are supported without duplicating columns or modifying the input file.
Use the same output directory as the previous run to preserve its results.

Completed row measurements are flushed to worker `measurements.jsonl` files; rerunning the
same command resumes them using hashes of the unchanged original rows. A new
output directory produces a fresh measurement set. Only one process should
write to an output directory at a time.

```sh
PYTHONDONTWRITEBYTECODE=1 python tmp/replay_schedule_overhead.py \
  --input evaluation_results/warmstart_eval_problem_set_r6_t20_s15_f35_tw15_w25_no_capacity_schedule_first.csv \
  --seeds 10 --problems 201 --output-dir tmp/overhead_subset
```

`--limit N` limits the number of selected replay rows per input file; other rows
remain in the output and are marked `not_selected`. Baseline rows always get zero.

The validation checks variable declarations and MIP-start assignments against a
complete MILP, direct versus shared-observation simulation state, component sums,
baseline classification, and preservation of every original CSV value.

```sh
PYTHONDONTWRITEBYTECODE=1 python tmp/test_replay_schedule_overhead.py
```

The CSV preservation check creates a temporary two-row replay under `tmp/` and
removes its temporary outputs afterwards.

## Using the result

Add `Overhead Time` to recorded schedule generation plus solver search time for
a conservative sensitivity comparison with the zero-overhead baselines. When
recomputing time-dependent integrals, shift solver events by the overhead as well
as schedule generation time, hold the initial surrogate bounds during preparation,
and clip events to the common evaluation budget. Adding only a final runtime
column does not update those integrals.
