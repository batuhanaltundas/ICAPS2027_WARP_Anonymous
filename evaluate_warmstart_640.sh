#!/usr/bin/env bash
# Server runner: one independent tmux worker per enabled model/seed pair.
# Run: bash evaluate_warmstart_640.sh
# Stop all workers: tmux kill-session -t <session name printed at launch>
# Detaching leaves workers running. Rerun to skip completed CSV results;
# an interrupted instance is evaluated again. No study deadline is imposed.
# A failed worker stops at that problem and leaves an activated debug shell.
# Panes and logs remain available after errors; other workers keep running.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SCRIPT_PATH="$SCRIPT_DIR/$(basename -- "${BASH_SOURCE[0]}")"

# ==========================================
# CONFIGURATION — comment out or add entries
# ==========================================
# Format: "evaluator model name|seed". These entries control execution.
# Supported baseline examples: "Gurobi|14", "Gurobi_Empty_wo_Heuristics|14",
# "EDF|10", "SPT|10". See evaluate_warmstart.py --help for all model names.
# Initial selection excludes dives and CP warm-start variants.
#
# Seeds selected once from the 320-task schedule_first CSV (50 instances/seed):
# maximize reported optimal solves (finite post-solver makespan, gap <= 1e-6),
# then minimize mean TTO = min(3600, Model Run Time + Warm-Start Model Run Time),
# including verification; finally use the lower seed for an exact tie.
# The runner does not read the CSV or calculate rankings.
MODEL_SEEDS=(
    "Gurobi_Empty_w_Heuristics|12" # 25/50 optimal; mean TTO 3183.14 s
    "CP-SAT|13"                   # 25/50 optimal; mean TTO 2442.18 s
    # "Improved EDF|13"             # 15/50 optimal; mean TTO 3288.93 s
    # "ms|14"                       # 34/50 optimal; mean TTO 2529.12 s
    "ws|11"                       # 37/50 optimal; mean TTO 1801.53 s
    # "primal_accept|14"            # 39/50 optimal; mean TTO 1849.26 s
)

# Environment variables may override these settings on the server.
FIRST_INDEX=${FIRST_INDEX:-1}
LAST_INDEX=${LAST_INDEX:-250}
# Solve budgets come from the evaluator's defaults (640: 12 hours).
VENV_DIR=${VENV_DIR:-.venv}
ENV_NAME=problem_set_r96_t640_s15_f35_tw15_w25_no_capacity_schedule_first

worker_status() {
    tmux set-option -t "$WORKER_SESSION" "@worker_$WORKER_ID" \
        "$MODEL | seed $SEED | $*" || true
}

stop_worker() {
    local status=$1
    trap - INT TERM HUP
    if [[ -n "$CHILD_PID" ]]; then
        kill -TERM "$CHILD_PID" 2>/dev/null || true
        wait "$CHILD_PID" 2>/dev/null || true
    fi
    worker_status "Stopped | Completed: $COMPLETED | Failed: $FAILED"
    exit "$status"
}

worker_main() {
    WORKER_SESSION=$1
    WORKER_ID=$2
    MODEL=$3
    SEED=$4
    local first=$5 last=$6 environment=$7 venv=$8
    CHILD_PID=
    COMPLETED=0
    FAILED=0
    trap 'stop_worker 130' INT
    trap 'stop_worker 143' TERM
    trap 'stop_worker 129' HUP
    cd "$SCRIPT_DIR"
    source "$venv/bin/activate"
    export PYTHONHASHSEED=0
    export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 MKL_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
    local index status
    for ((index=first; index<=last; index++)); do
        worker_status "Running $index/$last | Completed: $COMPLETED | Failed: $FAILED"
        echo "[$(date)] Starting $MODEL, seed $SEED, problem $index"
        local evaluation_command=(python -u evaluation/evaluate_warmstart.py
            --env "$environment" --problem-index "$index" --model "$MODEL" --seed "$SEED")
        "${evaluation_command[@]}" &
        CHILD_PID=$!
        if wait "$CHILD_PID"; then
            status=0
            COMPLETED=$((COMPLETED + 1))
        else
            status=$?
            FAILED=$((FAILED + 1))
        fi
        CHILD_PID=
        echo "[$(date)] Finished problem $index | exit status: $status"
        if (( status != 0 )); then
            worker_status "Failed problem $index (exit $status) | Completed: $COMPLETED | Failed: $FAILED"
            echo 'Worker stopped here so the error output stays visible. Other workers continue.'
            printf 'Retry this problem in the debug shell: '
            printf '%q ' "${evaluation_command[@]}"
            printf '\n'
            return "$status"
        fi
    done
    worker_status "Finished | Completed: $COMPLETED | Failed: $FAILED"
}

# The worker runs in a child process so an unexpected set -e exit cannot close
# its pane. This parent always hands the terminal to an interactive debug shell.
pane_main() {
    WORKER_SESSION=$1
    WORKER_ID=$2
    MODEL=$3
    SEED=$4
    local venv=$8 log_file=$9 status log_command
    cd "$SCRIPT_DIR"
    if [[ -n "${TMUX_PANE:-}" ]]; then
        printf -v log_command 'cat >> %q' "$log_file"
        if ! tmux pipe-pane -o -t "$TMUX_PANE" "$log_command"; then
            echo "Could not start pane logging: $log_file" >&2
        fi
    fi
    worker_status 'Initializing'
    if bash "$SCRIPT_PATH" --worker "${@:1:8}"; then
        status=0
    else
        status=$?
    fi
    if (( status != 0 )); then
        echo "Worker exited with status $status. The pane is being kept for debugging."
    else
        echo 'Worker finished. The pane is being kept for inspection.'
    fi
    echo "Full output log: $log_file"
    echo 'Scrollback: Ctrl-b [   |   Exit this debug shell: exit'
    echo 'No further problems will start in this pane automatically.'
    # Keep the same directory and virtual environment for manual diagnostics.
    if [[ -f "$venv/bin/activate" ]]; then
        source "$venv/bin/activate" || echo 'Virtual environment activation failed; debug shell still available.' >&2
    fi
    export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 MKL_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
    exec bash --noprofile --norc -i
}


manager_main() {
    local session=$1
    while tmux has-session -t "$session" 2>/dev/null; do
        printf '\033[H\033[2J'
        echo "Session: $session | $(date)"
        echo "Stop all workers: tmux kill-session -t $session"
        tmux show-options -t "$session" | grep '^@worker_' | sort || true
        sleep 2
    done
}

# Internal entry points are invoked only inside the server's tmux session.
case "${1:-}" in
    --worker) shift; worker_main "$@"; exit ;;
    --pane) shift; pane_main "$@"; exit ;;
    --manager) shift; manager_main "$@"; exit ;;
    --help|-h)
        echo "Usage: bash $SCRIPT_PATH"
        echo 'Edit MODEL_SEEDS; optional environment overrides: FIRST_INDEX, LAST_INDEX,'
        echo 'VENV_DIR, SESSION_NAME. Uses default solve budgets and resumes completed results.'
        echo 'Failures stop that worker and keep its pane open in an activated debug shell.'
        exit ;;
    '') ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
esac

cd "$SCRIPT_DIR"
for value in "$FIRST_INDEX" "$LAST_INDEX"; do
    if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
        echo 'FIRST_INDEX and LAST_INDEX must be positive integers.' >&2
        exit 1
    fi
done
if (( FIRST_INDEX > LAST_INDEX || ${#MODEL_SEEDS[@]} == 0 )); then
    echo 'Select at least one model and a valid problem range.' >&2
    exit 1
fi
command -v tmux >/dev/null || { echo 'tmux is required.' >&2; exit 1; }
[[ -f "$VENV_DIR/bin/activate" ]] || { echo "Virtual environment not found: $VENV_DIR" >&2; exit 1; }
[[ -f evaluation/evaluate_warmstart.py ]] || { echo 'Evaluation script not found.' >&2; exit 1; }
for ((index=FIRST_INDEX; index<=LAST_INDEX; index++)); do
    printf -v problem_file 'new_data/%s/problem_%05d.json' "$ENV_NAME" "$index"
    [[ -f "$problem_file" ]] || { echo "Missing instance: $problem_file" >&2; exit 1; }
done
for entry in "${MODEL_SEEDS[@]}"; do
    IFS='|' read -r model seed extra <<< "$entry"
    if [[ -z "$model" || ! "$seed" =~ ^[0-9]+$ || -n "$extra" ]]; then
        echo "Invalid MODEL_SEEDS entry: $entry" >&2
        exit 1
    fi
done

S=${SESSION_NAME:-warmstart_640_$$}
if tmux has-session -t "$S" 2>/dev/null; then
    echo "Session already exists: $S. Attach with: tmux attach-session -t $S" >&2
    exit 1
fi
WORKERS=${#MODEL_SEEDS[@]}
LOG_DIR="$SCRIPT_DIR/log/warmstart_640/$S"
mkdir -p "$LOG_DIR"
# Preserve an already-created session on launcher/setup errors as well.
launcher_error() {
    local status=$1
    trap - ERR
    echo "Launcher failed (exit $status). Existing panes and logs have been preserved." >&2
    echo "Inspect: tmux attach-session -t $S" >&2
    echo "Logs: $LOG_DIR" >&2
    exit "$status"
}
trap 'launcher_error "$?"' ERR
PANES=()
for ((worker=1; worker<=WORKERS; worker++)); do
    IFS='|' read -r model seed <<< "${MODEL_SEEDS[$((worker - 1))]}"
    printf -v command '%q ' bash "$SCRIPT_PATH" --pane "$S" "$worker" \
        "$model" "$seed" "$FIRST_INDEX" "$LAST_INDEX" \
        "$ENV_NAME" "$VENV_DIR" "$LOG_DIR/worker_$worker.log"
    if (( worker == 1 )); then
        pane=$(tmux new-session -d -P -F '#{pane_id}' -s "$S" -x 240 -y 72 \
            -c "$SCRIPT_DIR" "$command")
        P1=$pane
        tmux set-option -t "$S" history-limit 100000
    else
        pane=$(tmux split-window -d -P -F '#{pane_id}' -t "$P1" \
            -c "$SCRIPT_DIR" "$command")
    fi
    PANES+=("$pane")
    tmux set-option -p -t "$pane" remain-on-exit on
    tmux select-pane -t "$pane" -T "$model | seed $seed"
    tmux select-layout -t "$S:" tiled
done
printf -v command '%q ' bash "$SCRIPT_PATH" --manager "$S"
manager=$(tmux split-window -d -f -v -l "$((WORKERS + 4))" \
    -P -F '#{pane_id}' -t "$P1" -c "$SCRIPT_DIR" "$command")
tmux set-option -p -t "$manager" remain-on-exit on
tmux set-option -w -t "$S:" pane-border-status top
tmux set-option -w -t "$S:" pane-border-format '#{pane_title}'
tmux select-pane -t "$manager" -T 'Evaluation Manager'
trap - ERR
echo "Started $WORKERS model workers in session: $S"
echo "Logs: $LOG_DIR"
echo "Stop all workers: tmux kill-session -t $S"
if [[ -n "${TMUX:-}" ]]; then
    tmux switch-client -t "$S"
else
    tmux attach-session -t "$S"
fi
