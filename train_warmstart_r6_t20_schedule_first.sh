#!/usr/bin/env bash
# Run from the project root:
#   bash train_warmstart_r6_t20_schedule_first.sh       # 10 workers
#   bash train_warmstart_r6_t20_schedule_first.sh 4     # 4 workers
#   CAPACITY=6 bash train_warmstart_r6_t20_schedule_first.sh
#
# Set TRACK_WANDB=1 to enable optional W&B tracking.
# Requires Bash, tmux, flock (Linux/util-linux), and the .venv virtual environment.
# Each worker has its own tmux window containing one pane.
# All workers draw command/seed pairs from one shared queue.
# A failure stops NEW jobs; already-running jobs finish.

set -Eeuo pipefail

SESSION_NAME="train_warmstart_r6_t20_schedule_first"
CAPACITY="${CAPACITY:-10}"
TRACK_WANDB="${TRACK_WANDB:-0}"
VENV_DIR="${VENV_DIR:-.venv}"
SEEDS=(10 11 12 13 14)

# COMMANDS=(
# 'python training/pg_simultaneous.py --env_location new_data/problem_set_r6_t20_s15_f35_tw15_w25_no_capacity_schedule_first --end_problem 200 --env_id "paper icaps warm-start problem_set_r6_t20_s15_f35_tw15_w25_no_capacity_schedule_first ms" --num_heads 1 --num_layers 4 --no-partition_learning --graph_mode hgt_edge_resnet_v3 --adaptive_temperature --gamma 1.0 --makespan_weight 1.0 --tardiness_weight 0.0 --waiting_time_weight 0.0 --capacity_violation_weight 0.0 --solver_time_weight 0.0 --warmstart_solution_weight 0.0 --num_iterations 2000 --batch_size 32'
# 'python training/pg_simultaneous.py --env_location new_data/problem_set_r6_t20_s15_f35_tw15_w25_no_capacity_schedule_first --end_problem 200 --env_id "paper icaps warm-start problem_set_r6_t20_s15_f35_tw15_w25_no_capacity_schedule_first ws" --num_heads 1 --num_layers 4 --no-partition_learning --graph_mode hgt_edge_resnet_v3 --adaptive_temperature --gamma 1.0 --makespan_weight 0.0 --tardiness_weight 0.0 --waiting_time_weight 0.0 --capacity_violation_weight 0.0 --solver_time_weight 1.0 --warmstart_solution_weight 0.0 --num_iterations 2000 --batch_size 32'
# 'python training/pg_simultaneous.py --env_location new_data/problem_set_r6_t20_s15_f35_tw15_w25_no_capacity_schedule_first --end_problem 200 --env_id "paper icaps warm-start problem_set_r6_t20_s15_f35_tw15_w25_no_capacity_schedule_first primal_accept" --num_heads 1 --num_layers 4 --no-partition_learning --graph_mode hgt_edge_resnet_v3 --adaptive_temperature --gamma 1.0 --makespan_weight 0.0 --tardiness_weight 0.0 --waiting_time_weight 0.0 --capacity_violation_weight 0.0 --solver_time_weight 0.0 --warmstart_solution_weight 0.0 --primal_accept_reward_weight 1.0 --num_iterations 2000 --batch_size 32'
# )

COMMANDS=(
    # makespan reward
'python training/pg_simultaneous.py --env_location new_data/problem_set_r6_t20_s15_f35_tw15_w25_no_capacity_schedule_first --end_problem 200 --env_id "paper icaps warm-start problem_set_r6_t20_s15_f35_tw15_w25_no_capacity_schedule_first ms" --num_heads 1 --num_layers 4 --no-partition_learning --graph_mode hgt_edge_resnet_v3 --adaptive_temperature --gamma 1.0 --makespan_weight 1.0 --tardiness_weight 0.0 --waiting_time_weight 0.0 --capacity_violation_weight 0.0 --solver_time_weight 0.0 --warmstart_solution_weight 0.0 --num_iterations 2000 --batch_size 32'
    # warmstart time reward
'python training/pg_simultaneous.py --env_location new_data/problem_set_r6_t20_s15_f35_tw15_w25_no_capacity_schedule_first --end_problem 200 --env_id "paper icaps warm-start problem_set_r6_t20_s15_f35_tw15_w25_no_capacity_schedule_first ws" --num_heads 1 --num_layers 4 --no-partition_learning --graph_mode hgt_edge_resnet_v3 --adaptive_temperature --gamma 1.0 --makespan_weight 0.0 --tardiness_weight 0.0 --waiting_time_weight 0.0 --capacity_violation_weight 0.0 --solver_time_weight 1.0 --warmstart_solution_weight 0.0 --num_iterations 2000 --batch_size 32'
    # primal accept reward
'python training/pg_simultaneous.py --env_location new_data/problem_set_r6_t20_s15_f35_tw15_w25_no_capacity_schedule_first --end_problem 200 --env_id "paper icaps warm-start problem_set_r6_t20_s15_f35_tw15_w25_no_capacity_schedule_first primal_accept" --num_heads 1 --num_layers 4 --no-partition_learning --graph_mode hgt_edge_resnet_v3 --adaptive_temperature --gamma 1.0 --makespan_weight 0.0 --tardiness_weight 0.0 --waiting_time_weight 0.0 --capacity_violation_weight 0.0 --solver_time_weight 0.0 --warmstart_solution_weight 0.0 --primal_accept_reward_weight 1.0 --num_iterations 2000 --batch_size 32'
)

TOTAL_JOBS=$(( ${#COMMANDS[@]} * ${#SEEDS[@]} ))

log() {
    printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$RUN_DIR/dispatch.log"
}

worker() {
    local worker_id="$1"
    RUN_DIR="$2"
    local venv_dir="$3"
    local work_dir="$4"
    local job_id command_id seed_id seed command_with_seed rc

    # Catch setup errors, interrupted jobs, and explicit training failures.
    trap 'rc=$?; if (( rc != 0 )); then touch "$RUN_DIR/STOP"; log "Worker $worker_id stopped (exit $rc). New jobs are paused."; fi' EXIT

    cd "$work_dir"
    # Virtual environment activation can reference unset variables.
    set +u
    source "$venv_dir/bin/activate"
    set -u
    export PYTHONHASHSEED=0

    # Every worker opens the same lock file independently.
    exec 9>"$RUN_DIR/queue.lock"

    while true; do
        flock -x 9
        if [[ -e "$RUN_DIR/STOP" ]]; then
            flock -u 9
            log "Worker $worker_id: queue stopped after a failure."
            return 0
        fi

        read -r job_id < "$RUN_DIR/next_job"
        if (( job_id >= TOTAL_JOBS )); then
            flock -u 9
            log "Worker $worker_id: no jobs remain in the queue."
            return 0
        fi

        printf '%s\n' "$(( job_id + 1 ))" > "$RUN_DIR/next_job"
        flock -u 9

        # Seed-major order:
        # seed 10: commands 1, 2, 3; seed 11: commands 1, 2, 3; ...
        command_id=$(( job_id % ${#COMMANDS[@]} ))
        seed_id=$(( job_id / ${#COMMANDS[@]} ))
        seed="${SEEDS[$seed_id]}"
        command_with_seed="${COMMANDS[$command_id]} --seed $seed"
        if [[ "$TRACK_WANDB" == 1 ]]; then
            command_with_seed+=" --track"
        fi

        log "DISPATCH -> window worker-$worker_id | pane ${TMUX_PANE:-unknown} | job $((job_id + 1))/$TOTAL_JOBS | command $((command_id + 1)) | seed $seed | RUN: $command_with_seed"

        # eval is used only for the trusted COMMANDS array defined above.
        # Close the queue-lock descriptor in the training subprocess.
        if (eval "$command_with_seed") 9>&- 2>&1 |
            tee "$RUN_DIR/job_$((job_id + 1))_command_$((command_id + 1))_seed_${seed}.log"; then
            log "Worker $worker_id: job $((job_id + 1)) completed."
        else
            rc=$?
            touch "$RUN_DIR/STOP"
            log "FAILED: worker $worker_id, job $((job_id + 1)), command $((command_id + 1)), seed $seed, exit $rc"
            return "$rc"
        fi
    done
}

if [[ "${1:-}" == "--worker" ]]; then
    [[ $# -eq 5 ]] || { echo "Invalid internal worker arguments." >&2; exit 2; }
    worker "$2" "$3" "$4" "$5"
    exit 0
fi

if (( $# > 1 )); then
    echo "Usage: bash $0 [capacity]" >&2
    exit 2
fi

CAPACITY="${1:-$CAPACITY}"
if [[ ! "$CAPACITY" =~ ^[1-9][0-9]*$ || ${#CAPACITY} -gt 6 ]]; then
    echo "Capacity must be a positive integer (at most six digits)." >&2
    exit 2
fi

for dependency in tmux flock; do
    command -v "$dependency" >/dev/null || {
        echo "Missing dependency: $dependency" >&2
        exit 1
    }
done

attach_session() {
    if [[ -n "${TMUX:-}" ]]; then
        tmux switch-client -t "$SESSION_NAME"
    else
        tmux attach-session -t "$SESSION_NAME"
    fi
}

if tmux has-session -t "=$SESSION_NAME" 2>/dev/null; then
    echo "Session $SESSION_NAME already exists. Attaching without launching duplicate jobs."
    attach_session
    exit 0
fi

if (( TOTAL_JOBS == 0 )); then
    echo "No command/seed pairs configured." >&2
    exit 2
fi

# Resolve the environment before creating the session so setup failures are visible.
[[ -f "$VENV_DIR/bin/activate" ]] || {
    echo "Cannot find $VENV_DIR/bin/activate. Run this script from the project root." >&2
    exit 1
}
VENV_DIR="$(cd -- "$VENV_DIR" && pwd)"

WORK_DIR="$PWD"
SCRIPT_PATH="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/$(basename -- "${BASH_SOURCE[0]}")"
mkdir -p "$WORK_DIR/training_logs"
RUN_DIR="$(mktemp -d "$WORK_DIR/training_logs/${SESSION_NAME}.XXXXXXXX")"

# Freeze this run's commands/seeds even if the original script is edited.
cp -- "$SCRIPT_PATH" "$RUN_DIR/runner.sh"
printf '0\n' > "$RUN_DIR/next_job"
touch "$RUN_DIR/dispatch.log"

WORKERS="$CAPACITY"
if (( WORKERS > TOTAL_JOBS )); then
    WORKERS="$TOTAL_JOBS"
fi

log "Starting $TOTAL_JOBS jobs with $WORKERS workers."
log "Logs: $RUN_DIR"

# Queue window displays dispatch and completion messages.
printf -v monitor_command 'exec tail -n +1 -f %q' "$RUN_DIR/dispatch.log"
tmux new-session -d -s "$SESSION_NAME" -n queue -c "$WORK_DIR" "$monitor_command"
# Keep the main tracking window at index 0, regardless of tmux base-index.
if [[ "$(tmux display-message -p -t "$SESSION_NAME:queue" '#{window_index}')" != 0 ]]; then
    tmux move-window -s "$SESSION_NAME:queue" -t "$SESSION_NAME:0"
fi
tmux set-option -t "$SESSION_NAME" base-index 0
tmux set-option -w -t "$SESSION_NAME:queue" remain-on-exit on
tmux set-option -t "$SESSION_NAME" history-limit 100000

for (( worker_id=1; worker_id<=WORKERS; worker_id++ )); do
    printf -v worker_command 'env TRACK_WANDB=%q WANDB_ENTITY=%q bash %q --worker %q %q %q %q' \
        "$TRACK_WANDB" "${WANDB_ENTITY:-}" "$RUN_DIR/runner.sh" "$worker_id" "$RUN_DIR" "$VENV_DIR" "$WORK_DIR"
    # Start an idle shell first, set remain-on-exit, then replace the shell.
    # Even immediate setup failures will remain visible.
    pane_id="$(tmux new-window -d -P -F '#{pane_id}' \
        -t "$SESSION_NAME:" -n "worker-$worker_id" -c "$WORK_DIR")"
    tmux set-option -w -t "$pane_id" remain-on-exit on
    tmux respawn-pane -k -t "$pane_id" "$worker_command"
done

tmux select-window -t "$SESSION_NAME:queue"
attach_session
