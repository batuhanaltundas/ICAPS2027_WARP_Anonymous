# GNN Warm Starts for Task Allocation and Scheduling

This repository trains graph neural networks (GNNs) to assign and order tasks for
multiple agents under travel-time, time-window, and precedence constraints. At
evaluation time, the GNN produces a greedy schedule, a feasible subsequence is
extracted, and Gurobi uses it as a warm start to minimize makespan. Comparisons
include Gurobi baselines, CP-SAT, scheduling heuristics, and a separately trained
Neural Diving baseline.

## Environment Setup

Run commands from the repository root. `requirements_icaps.txt` is the source of
truth for package versions, including PyTorch; install it directly:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements_icaps.txt
```

W&B tracking is optional. To enable it, install
`python -m pip install -r requirements_wandb.txt` and pass `--track` to training
(or `--wandb` to the Neural Diving `train` subcommand). Set `WANDB_ENTITY` or
pass `--wandb-entity` to choose an account. Without tracking, TensorBoard metrics
and local checkpoints are still saved; evaluation does not require W&B run-ID
files. The batch training launchers default to tracking off; use
`TRACK_WANDB=1 bash <training-launcher>.sh` to enable it.

Use the Python interpreter and package indexes supported by your experiment
machine. The requirements include platform-specific packages and a `+cpu`
PyTorch pin; use the experiment server's package-index configuration if a pin
cannot be resolved by your default index.

Experiments that invoke Gurobi need a working license capable of solving the
requested instance sizes. The batch examples below use Bash and GNU Parallel;
the 640-task launcher also requires tmux. The training queue launchers require
`flock` (Linux/util-linux). These shell tools are separate from Python packages.

### Install the Parallel-Run Tools

On a Debian/Ubuntu experiment server:

```bash
sudo apt-get update
sudo apt-get install -y bash tmux parallel util-linux
```

The `parallel` package supplies [GNU Parallel](https://packages.ubuntu.com/noble/parallel),
`util-linux` supplies [`flock`](https://packages.ubuntu.com/noble-updates/amd64/util-linux/filelist),
and [`tmux`](https://packages.ubuntu.com/noble/tmux) keeps the training/evaluation
workers running after you detach. Check the commands before launching a queue:

```bash
bash --version
tmux -V
parallel --version
flock --version
```

The tmux training launchers use `flock` for their shared job queues; the GNU
Parallel evaluation examples use `parallel`. These are separate ways to dispatch
jobs. Install the Python dependencies in `.venv` as above on the same server.

### Verify the Python Environment

Check installed dependencies and the modules used by the experiment entry points:

```bash
python -m pip check
python -c "import torch, dgl, torchdata, gurobipy, ortools, pyscipopt, filelock; print('Torch:', torch.__version__); print('DGL:', dgl.__version__)"
python -c "import tyro; from torch.utils.tensorboard import SummaryWriter; print('Training imports OK')"
python evaluation/evaluate_warmstart.py --help
```

The training import check also identifies missing training dependencies before a
long run. To check Gurobi license initialization separately:

```bash
python -c "import gurobipy as gp; env = gp.Env(); env.dispose()"
```

Use `deactivate` to leave the virtual environment.

### Editor and Notebook Environment

Select `.venv/bin/python` as the project interpreter. VS Code's checked-in
settings and debugger configurations already use this path. In PyCharm, add
that existing interpreter as `Python (.venv)`; the module inherits the project
interpreter, including for Black formatting.

To use the Python analysis notebooks, activate `.venv` and register its kernel:

```bash
source .venv/bin/activate
python -m pip install ipykernel
python -m ipykernel install --user --name gnn-scheduling-venv --display-name "Python (.venv)"
```

Select `Python (.venv)` in the notebook editor. The R notebook uses the separate
R kernel; its project-local library setup is described in the statistical
analysis instructions below.

## Repository and Workflow

| Location | Purpose |
| --- | --- |
| `config/schedule_first/` | Versioned problem-generation configs |
| `scheduling/` | Problem generator and scheduling environment |
| `path_planning/` | Travel/path-planning utilities, including RRG |
| `models/`, `solvers/` | GNN architectures, scheduling policies, and optimization solvers |
| `training/` | GNN training and Neural Diving label collection/training |
| `final_checkpoints/` | Evaluation checkpoints and `wandb_access_codes/` run identifiers |
| `new_data/` | Generated problem instances; excluded from Git |
| `evaluation/` | Evaluation entry points |
| `evaluation_results/` | Per-environment CSVs, metrics, and analysis notebooks |

The scheduling environment scores assignments and orders against the problem
constraints. The GNN policy uses the `hgt_edge_resnet_v3` architecture in the
warm-start experiments. Reinforcement learning changes the training reward while
keeping the architecture fixed: `ms` uses makespan, `ws` uses solver time, and
`primal_accept` uses the primal-acceptance reward. CP-SAT is a separate baseline
that solves from scratch.

## Problem Generation

The configs below are supplied under `config/schedule_first/`; generated JSON
instances go under `new_data/`. Generation writes `problem_00001.json`, etc., and
overwrites existing files with the same names. Preserve the original instances
when reproducing existing results.

```bash
export PYTHONHASHSEED=0
python scheduling/schedule_first_generator.py --config_file config/schedule_first/problem_r6_t20_s15_f35_tw15_w25_no_capacity_config.json --shared_folder new_data/problem_set_r6_t20_s15_f35_tw15_w25_no_capacity_schedule_first --end_problem 250 --seed 10
python scheduling/schedule_first_generator.py --config_file config/schedule_first/problem_r6_t40_s15_f35_tw15_w25_no_capacity_config.json --shared_folder new_data/problem_set_r6_t40_s15_f35_tw15_w25_no_capacity_schedule_first --end_problem 50 --seed 10
python scheduling/schedule_first_generator.py --config_file config/schedule_first/problem_r12_t80_s15_f35_tw15_w25_no_capacity_config.json --shared_folder new_data/problem_set_r12_t80_s15_f35_tw15_w25_no_capacity_schedule_first --end_problem 50 --seed 10
python scheduling/schedule_first_generator.py --config_file config/schedule_first/problem_r24_t160_s15_f35_tw15_w25_no_capacity_config.json --shared_folder new_data/problem_set_r24_t160_s15_f35_tw15_w25_no_capacity_schedule_first --end_problem 50 --seed 10
python scheduling/schedule_first_generator.py --config_file config/schedule_first/problem_r48_t160_s15_f35_tw15_w25_no_capacity_config.json --shared_folder new_data/problem_set_r48_t160_s15_f35_tw15_w25_no_capacity_schedule_first --end_problem 50 --seed 10
python scheduling/schedule_first_generator.py --config_file config/schedule_first/problem_r48_t320_s15_f35_tw15_w25_no_capacity_config.json --shared_folder new_data/problem_set_r48_t320_s15_f35_tw15_w25_no_capacity_schedule_first --end_problem 50 --seed 10
```

The 20-task training split uses instances 1–200; evaluation uses 201–250. The
larger environments use instances 1–50. Seeds 10–14 in training/evaluation are
model/solver seeds; the commands above use generation seed 10. Hash seeding alone
does not guarantee reproducibility across different software or hardware.

Generate the 640-task set on a server with sufficient RAM. Its full queue expects
250 instances in its own directory:

```bash
python scheduling/schedule_first_generator.py \
  --config_file config/schedule_first/problem_r96_t640_s15_f35_tw15_w25_no_capacity_config.json \
  --shared_folder new_data/problem_set_r96_t640_s15_f35_tw15_w25_no_capacity_schedule_first \
  --end_problem 250 --seed 10
```

For a smaller study, generate fewer instances and set the launcher's `LAST_INDEX`
to the same endpoint.

## Training

### Fast Run: Use the Bash Launchers

After setup and problem generation, run the existing launchers from the repository
root. Both activate `.venv` inside each tmux worker:

```bash
# GNN warm-start training: 3 reward configurations × 5 seeds, 4 workers.
bash train_warmstart_r6_t20_schedule_first.sh 4
```

For the standalone Neural Diving baseline, first collect the training labels,
then start its queue:

```bash
source .venv/bin/activate
export PYTHONHASHSEED=0
python training/collect_neural_diving_labels.py \
  --env_location new_data/problem_set_r6_t20_s15_f35_tw15_w25_no_capacity_schedule_first \
  --end_problem 200 --time_limit 30 --pool_size 32 --seed 10
bash train_neural_diving_r6_t20_schedule_first.sh 4
```

The GNN launcher trains `ms`, `ws`, and `primal_accept` for seeds 10–14 (15 jobs).
The Neural Diving launcher trains coverages 0.33 and 0.67 for the same seeds
(10 jobs). Both use 2,000 iterations and batch size 32. The optional positional
argument sets the maximum number of concurrent jobs; omitting it uses 10 workers.
You can also use `CAPACITY=4 bash <launcher>.sh`. Edit `COMMANDS` and `SEEDS` in
the launchers to change the experiment set. For the GNN launcher, `VENV_DIR` can
override the default `.venv` directory.

Each launcher attaches to its own tmux session:

| Launcher | Session name |
| --- | --- |
| `train_warmstart_r6_t20_schedule_first.sh` | `train_warmstart_r6_t20_schedule_first` |
| `train_neural_diving_r6_t20_schedule_first.sh` | `train_neural_diving_r6_t20_schedule_first` |

Detach with `Ctrl-b d`; the workers continue. Reattach with
`tmux attach-session -t SESSION_NAME`. Launching the same script while its session
exists reattaches instead of starting another queue. Dispatch and per-job logs
are saved under `training_logs/<session>.<run-id>/`. A failed job stops new jobs
from being dispatched; already-running jobs finish. Restarting a training queue
does not automatically resume completed jobs, so inspect the logs and select the
remaining jobs before starting a new queue.

### GNN Warm-Start Models

For manual runs or changes to individual flags, the following Bash loop trains
the same three configurations and 15 model/seed pairs sequentially:

```bash
source .venv/bin/activate
export PYTHONHASHSEED=0
for seed in 10 11 12 13 14; do
  for model in ms ws primal_accept; do
    makespan=0; solver_time=0; primal_accept=0
    case "$model" in
      ms) makespan=1 ;;
      ws) solver_time=1 ;;
      primal_accept) primal_accept=1 ;;
    esac
    python training/pg_simultaneous.py \
      --env_location new_data/problem_set_r6_t20_s15_f35_tw15_w25_no_capacity_schedule_first \
      --start_problem 1 --end_problem 200 \
      --env_id "paper icaps warm-start problem_set_r6_t20_s15_f35_tw15_w25_no_capacity_schedule_first $model" \
      --num_heads 1 --num_layers 4 --no-partition_learning \
      --graph_mode hgt_edge_resnet_v3 --adaptive_temperature --gamma 1.0 \
      --makespan_weight "$makespan" --tardiness_weight 0.0 \
      --waiting_time_weight 0.0 --capacity_violation_weight 0.0 \
      --solver_time_weight "$solver_time" --warmstart_solution_weight 0.0 \
      --primal_accept_reward_weight "$primal_accept" \
      --num_iterations 2000 --batch_size 32 --seed "$seed" || exit 1
  done
done
```

Checkpoints are written to `final_checkpoints/`. Evaluation expects iteration
2000 (the `__02000.pt` filename suffix), the exact environment/model names above,
and the checkpoints can be evaluated without tracking metadata. Optional
`--track` writes run-ID files to `final_checkpoints/wandb_access_codes/` and
sets W&B to offline mode. TensorBoard logs are under `runs/`, and optional W&B
logs are under `wandb/`. Copy run-ID files too if you want them in evaluation
results; absent identifiers are recorded as `-`. Selecting checkpoints from
remote W&B history with `evaluation/get_checkpoints.py` requires W&B and an
explicit `WANDB_ENTITY` or `wandb_entity` argument.

For concurrent training, use `train_warmstart_r6_t20_schedule_first.sh` in the
fast-run section above.

### Neural Diving Baseline

Collect solver-generated labels for training instances 1–200 before training the
separate Neural Diving model:

```bash
python training/collect_neural_diving_labels.py \
  --env_location new_data/problem_set_r6_t20_s15_f35_tw15_w25_no_capacity_schedule_first \
  --end_problem 200 --time_limit 30 --pool_size 32 --seed 10
```

Labels are cached in `neural_diving_labels/<dataset-name>/`, outside the source
dataset. Collection reuses existing labels. Training needs at least two labeled
instances; problems without a feasible solver solution may have no label.

```bash
for seed in 10 11 12 13 14; do
  for coverage in 0.33 0.67; do
    case "$coverage" in
      0.33) model=neural_diving_c33 ;;
      0.67) model=neural_diving_c67 ;;
    esac
    python training/neural_diving.py \
      --env_location new_data/problem_set_r6_t20_s15_f35_tw15_w25_no_capacity_schedule_first \
      --end_problem 200 \
      --env_id "paper icaps warm-start problem_set_r6_t20_s15_f35_tw15_w25_no_capacity_schedule_first $model" \
      --save_location final_checkpoints --coverage "$coverage" \
      --num_iterations 2000 --batch_size 32 --seed "$seed" \
      --device cpu || exit 1
  done
done
```

This naming matches evaluation's `neural_diving_c33` and `neural_diving_c67`
selectors and `__last.pt` checkpoints. The optional
`train_neural_diving_r6_t20_schedule_first.sh` launches these jobs with tmux and
`flock`, activating `.venv/bin/activate` from the repository root.

## Evaluation

### Select an Environment, Model, and Seed

List the current configuration indices before launching a batch:

```bash
source .venv/bin/activate
export PYTHONHASHSEED=0
python evaluation/evaluate_warmstart.py --index 0
```

This writes `evaluation_results/evaluation_configurations.txt`. An index selects
an environment, instance chunk, seed, checkpoint, and solve budget; it does not
select a model. The current 450 configurations use checkpoint 2000 and seeds
10–14:

| Configuration indices | Agents / tasks | Evaluation instances | Budget per instance |
| --- | --- | --- | --- |
| 1–25 | 6 / 20 | 201–250 | 30 s |
| 26–50 | 6 / 40 | 1–50 | 30 s |
| 51–100 | 12 / 80 | 1–50 | 30 s |
| 101–150 | 24 / 160 | 1–50 | 600 s |
| 151–200 | 48 / 160 | 1–50 | 600 s |
| 201–450 | 48 / 320 | 1–50 | 3,600 s |

Use `--model` to run exactly the requested model. For example, configuration 201
selects the first 320-task instance; `--seed` overrides its configured seed:

```bash
python evaluation/evaluate_warmstart.py --index 201 --model ws --seed 11
```

You can also select one instance directly, using the full dataset directory name
(without the `new_data/` prefix):

```bash
python evaluation/evaluate_warmstart.py \
  --env problem_set_r96_t640_s15_f35_tw15_w25_no_capacity_schedule_first \
  --problem-index 1 --model CP-SAT --seed 13
```

Direct 640-task evaluation defaults to checkpoint 2000 and a 12-hour solve
budget. Other direct environments use their configured checkpoint and budget.
Use `--time-limit SECONDS` to override the full budget. Direct evaluation requires
both `--model` and `--seed`.

### Fast Run: Parallel Evaluation / Testing

After training (or copying `final_checkpoints/` and its run-ID files), use GNU
Parallel to dispatch `evaluation/evaluate_warmstart.py`. A quick targeted batch
evaluates `ws` across all configured 20-task chunks and seeds:

```bash
source .venv/bin/activate
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
mkdir -p log/warmstart_parallel
parallel --halt soon,fail=1 --line-buffer -j 4 \
  --joblog log/warmstart_parallel/ws_20task_jobs.tsv \
  python -u evaluation/evaluate_warmstart.py --index '{}' --model ws \
  ::: {1..25}
```

Each index already includes a model/solver seed; no extra seed loop is needed.
For one-instance testing before a full batch, use the direct-evaluation example
above with an optional `--time-limit SECONDS`. The parallel commands below cover
the full 20–320-task study.

### Full Parallel Evaluation

The following Bash/GNU Parallel example explicitly selects the main GNN models
and solver/heuristic baselines. Adjust the model list and concurrency to the
available checkpoints, licenses, and RAM. For the standalone Neural Diving
baseline, add `neural_diving_c33` and/or `neural_diving_c67` after training them.

```bash
source .venv/bin/activate
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
JOBS=10
RUN_DIR="log/warmstart_parallel/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN_DIR"
MODELS=(Gurobi Gurobi_Empty_w_Heuristics Gurobi_Empty_wo_Heuristics CP-SAT "Improved EDF" ms ws primal_accept)
parallel --halt soon,fail=1 --line-buffer -j "$JOBS" \
  --joblog "$RUN_DIR/jobs_20_to_160.tsv" --results "$RUN_DIR/output_20_to_160" \
  python -u evaluation/evaluate_warmstart.py --index '{1}' --model '{2}' \
  ::: {1..200} ::: "${MODELS[@]}" || exit 1
parallel --halt soon,fail=1 --line-buffer -j "$JOBS" \
  --joblog "$RUN_DIR/jobs_320.tsv" --results "$RUN_DIR/output_320" \
  python -u evaluation/evaluate_warmstart.py --index '{1}' --model '{2}' \
  ::: {201..450} ::: "${MODELS[@]}"
```

Set `JOBS` to the number of simultaneous evaluator processes your server can
support. The two stages cover indices 1–450 without overlap. GNU Parallel saves
exit codes and timings in the job logs and each job's stdout/stderr under
`--results`; `--halt soon,fail=1` stops new jobs after a failure while letting
running jobs finish. Rerunning the commands uses the evaluator's CSV resume checks
to skip completed results. See the [GNU Parallel manual](https://www.gnu.org/software/parallel/parallel.html)
for these options.

For a long batch over SSH, start `tmux new-session -s warmstart_eval`, run the
commands inside it, and detach with `Ctrl-b d`. Reattach with
`tmux attach-session -t warmstart_eval`.

### Fast Run: 640-Task Server Testing

Run the full queue **on the server**, after generating all required instances:

```bash
VENV_DIR=.venv bash evaluate_warmstart_640.sh
```

The launcher locates the repository from its own path and uses `.venv` by default.
To run a smaller range:

```bash
FIRST_INDEX=1 LAST_INDEX=50 VENV_DIR=.venv bash evaluate_warmstart_640.sh
```

Edit `MODEL_SEEDS` in the script to enable models or change seeds. The current
enabled entries are Gurobi with heuristics (seed 12), CP-SAT (seed 13), and `ws`
(seed 11). Seeds were selected from the 320-task results; selection criteria and
statistics are recorded beside the array. The launcher does not calculate
rankings at runtime.

Each enabled entry gets an independent tmux worker processing instances 1–250
by default, with the evaluator's default budgets. Numerical libraries are limited
to one thread. Logs are saved under `log/warmstart_640/<session>/`.

A failed worker stops at that instance, prints a retry command, and opens a Bash
shell with the virtual environment activated; other workers continue. Successful
workers also retain their panes. Use `Ctrl-b [` for tmux scrollback or read the
worker log. Setup errors preserve panes already created.

Detaching leaves the queue running. Stop the queue with
`tmux kill-session -t SESSION_NAME`, using the session name printed at launch.
Rerunning the launcher resumes from completed CSV rows. The 640-task study can
require substantial RAM, especially with several simultaneous workers.

### Saved Results and Resume Behavior

Each completed instance is appended under a file lock to
`evaluation_results/warmstart_eval_<environment>.csv`. The file is closed before
the next instance starts. Reruns skip matching environment, model,
configuration, seed, checkpoint, W&B identifier, problem index, and full budget.
An interrupted instance without a saved row runs again. A changed seed,
checkpoint, identifier, or budget produces a separate result.

GNN rows record their full evaluation budget in `Model Time Limit`. Older GNN
rows with the placeholder value `10` also resume when their recorded
`Warm-Start Max Time Limit` matches the requested budget. If you change solver
settings or evaluation logic without changing the resume identity, archive the
existing CSV before rerunning so old rows are not reused.

CP-SAT minimizes makespan using the constraint outline in
`solvers/milp_solver.py::get_constraints`. It runs from scratch with default search
and heuristics, one worker, and the configured seed and solve budget. It receives
no warm start and does not pass a solution to Gurobi.

For compatibility with analysis, CP-SAT results use the CSV's post-warm-start
objective, schedule, runtime, bound, gap, and solution-count columns.
`Model Run Time` is zero, `Warm-Start Accepted` is `-`, and `Primal Data` /
`Dual Data` contain incumbent and bound histories. Gurobi-only root and
branch-and-bound statistics remain `-`.

Metric utilities and checks are in `evaluation_results/metrics.py` and
`evaluation_results/test_metrics.py`; analysis notebooks are in the same directory.
Clear bulky notebook outputs before committing to keep the repository manageable.

New evaluation rows also record `Overhead Time` and its simulation, filtering,
observation-preparation, and warm-start/solver-setup components during the actual
run. This is additional post-schedule overhead: MILP construction and optimization
are excluded. Trained neural diving keeps construction, inference and bound fixing
in its original `Model Run Time`. Cold CP-SAT/Gurobi rows receive zero overhead by
the comparison convention; prefix-diving and CP warm-start overhead remain
unselected. These fields do not change solver budgets or trajectory timestamps.
Older CSVs gain the columns with blank historical values, and resume behavior is
unchanged. Full scope and replay instructions are in `tmp/overhead_analysis_README.md`.

## Statistical Analysis

The reproducible analysis pipeline is in [`analysis/`](analysis/README.md).
It needs 64-bit Python 3.11–3.13 and the seven evaluation CSVs in
`evaluation_results/`, covering `r6_t20`, `r6_t40`, `r12_t80`, `r24_t160`,
`r48_t160`, `r48_t320`, and `r96_t640`. Use the
`warmstart_eval_problem_set_<scale>_s15_f35_tw15_w25_no_capacity_schedule_first.csv`
filenames. The runner checks the inputs against the paper snapshot and leaves
the source CSVs unchanged.

From the repository root, enter the analysis folder and run:

```bash
cd analysis
python3 run.py
```

This quick run recomputes metrics, figures, and tables using the saved statistical
estimates in `inference/`. It does not refit the statistical models and requires
no R installation or solver license. If the pinned Python packages are missing,
the runner creates `analysis/.venv/` and installs
`statistical_analysis/requirements.txt`; the first installation needs internet
access or a local wheel source. Allow about 1 GB of free space.

Open `analysis/output/quick/latest/report/index.html` from the repository root
after completion. Figures, tables, per-evaluation metrics, and diagnostics are
saved alongside the report. See the [analysis guide](analysis/README.md) for the
individual output filenames.

To refit the statistical models, install R with `Rscript` on your PATH. Then run
the following **from `analysis/`** to install the R dependencies into a local
library and start the full analysis:

```bash
export R_LIBS_USER="$PWD/statistical_analysis/.r-library"
mkdir -p "$R_LIBS_USER"
Rscript --vanilla check_packages.R --install
python3 run.py --refit
```

The full refit can take several hours. Its report is
`analysis/output/refit/latest/report/index.html`; progress is recorded under
`analysis/output/refit/.in-progress/`. Use `--rscript /path/to/Rscript` with `--refit` to select another R installation. Run `cd ..` to return to the
repository root before the checks below.

## Checks

Run the CLI/resume, CP solver, and metric checks in the installed environment:

```bash
python -m unittest unit_tests.test_warmstart_cli -v
python -m unittest unit_tests.test_cp_solver -v
python -m unittest discover -s evaluation_results -p test_metrics.py -v
```
