#!/usr/bin/env bash
# Run on the OTHER machine, from a checkout with the solver dependencies/data.
set -euo pipefail
overhead_repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$overhead_repo_root"
export PYTHONDONTWRITEBYTECODE=1
exec "${PYTHON:-python}" tmp/replay_schedule_overhead.py \
  --input evaluation_results/warmstart_eval_problem_set_r96_t640_s15_f35_tw15_w25_no_capacity_schedule_first.csv \
  --output-dir tmp/overhead_640_remote "$@"
