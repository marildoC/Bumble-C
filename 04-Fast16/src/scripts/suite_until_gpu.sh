#!/usr/bin/env bash
# Relaunch a Modal suite until its container gets the GPU model the plan expects.
#
# Modal's GPU pools can hand out more than one model for the same request. The
# suite checks the GPU before running anything; on a mismatch it writes nothing
# and exits with code 3 (scripts/run_suite.py WRONG_GPU_EXIT), and each attempt is
# logged in runs/suite_attempts.jsonl. This script relaunches only on that exit
# code. Success, a failed step or any other error ends the loop with that code.
#
# Usage:
#   bash scripts/suite_until_gpu.sh experiments/suites/a10g_suite01.json
# Environment:
#   MAX_ATTEMPTS  attempts before giving up (default 20)
#   RETRY_SLEEP   seconds between attempts (default 30)
#   PYTHON        interpreter (default .venv/bin/python)
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

usage="Usage: [MAX_ATTEMPTS=20] [RETRY_SLEEP=30] bash scripts/suite_until_gpu.sh PLAN.json"
plan="${1:?$usage}"
python_bin="${PYTHON:-$PWD/.venv/bin/python}"
max_attempts="${MAX_ATTEMPTS:-20}"
retry_sleep="${RETRY_SLEEP:-30}"
wrong_gpu_exit=3  # must equal run_suite.WRONG_GPU_EXIT (checked by a unit test)

[[ -f "$plan" ]] || { echo "Plan not found: $plan" >&2; exit 2; }
[[ "$max_attempts" =~ ^[1-9][0-9]*$ ]] || { echo "MAX_ATTEMPTS must be a positive integer" >&2; exit 2; }
[[ "$retry_sleep" =~ ^[0-9]+$ ]] || { echo "RETRY_SLEEP must be a non-negative integer" >&2; exit 2; }

for ((attempt = 1; attempt <= max_attempts; attempt++)); do
  echo "$(date -Is) attempt ${attempt}/${max_attempts}: ${plan}"
  "$python_bin" scripts/modal_profile.py suite "$plan"
  code=$?
  if (( code != wrong_gpu_exit )); then
    echo "$(date -Is) suite finished after ${attempt} attempt(s) with exit code ${code}"
    exit "$code"
  fi
  if (( attempt < max_attempts )); then
    echo "$(date -Is) wrong GPU (see runs/suite_attempts.jsonl); retrying in ${retry_sleep}s"
    sleep "$retry_sleep"
  fi
done
echo "$(date -Is) gave up after ${max_attempts} attempts without the expected GPU" >&2
exit "$wrong_gpu_exit"
