#!/usr/bin/env bash
set -euo pipefail

WORKLOAD_DIR="$(cd "$(dirname "$0")" && pwd)"
WORKLOAD_SOURCE="${WORKLOAD_SOURCE:-$WORKLOAD_DIR/real-known-cause}"
RESULTS_PATH="${RESULTS_PATH:-/tmp/pysad-results.json}"

exec python "$WORKLOAD_DIR/replay_relative_entropy.py" \
  --input "$WORKLOAD_SOURCE" \
  --output "$RESULTS_PATH"
