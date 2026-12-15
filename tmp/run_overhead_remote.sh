#!/usr/bin/env bash
# Run the complete analysis on the OTHER machine using its own timings.
set -euo pipefail
overhead_repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$overhead_repo_root"
export PYTHONDONTWRITEBYTECODE=1
exec "${PYTHON:-python}" tmp/replay_schedule_overhead.py \
  --include-640 --workers "${OVERHEAD_WORKERS:-3}" \
  --output-dir tmp/overhead_all_remote "$@"
