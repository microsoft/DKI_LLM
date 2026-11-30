#!/usr/bin/env bash
set -euo pipefail

TESTS_DIR="${TESTS_DIR:?}"
WORKSPACE="${WORKSPACE:?}"
PERFRACE_TMPDIR="${PERFRACE_TMPDIR:?}"
RUNNER="$WORKSPACE/workload/run.sh"
mkdir -p "$PERFRACE_TMPDIR"

verify_input_copies() {
  local visible_hash verifier_hash
  visible_hash="$(
    cd "$WORKSPACE/workload/real-known-cause"
    find . -type f -name '*.csv' -print0 |
      sort -z |
      xargs -0 sha256sum |
      sha256sum |
      awk '{print $1}'
  )"
  verifier_hash="$(
    cd "$TESTS_DIR/workload/real-known-cause"
    find . -type f -name '*.csv' -print0 |
      sort -z |
      xargs -0 sha256sum |
      sha256sum |
      awk '{print $1}'
  )"
  test "$visible_hash" = "$verifier_hash"
  test "$visible_hash" = "912c3b7c2d50786ea2ee90a30e3e086d11ab06d112cb3d5114d7d178c22e6f0f"
}

run_case() {
  local name="$1"
  local input="$2"
  local expected="$3"
  local output="$PERFRACE_TMPDIR/$name.json"

  RESULTS_PATH="$output" WORKLOAD_SOURCE="$input" timeout 180 "$RUNNER" \
    >"$PERFRACE_TMPDIR/$name.log"
  python "$TESTS_DIR/compare_results.py" "$output" "$expected"
}

verify_input_copies
run_case \
  "independent-visible-copy" \
  "$TESTS_DIR/workload/real-known-cause" \
  "$TESTS_DIR/expected/real-known-cause.json"
run_case \
  "heldout-real-world" \
  "$TESTS_DIR/heldout/real-world" \
  "$TESTS_DIR/expected/heldout-real-world.json"
printf 'All correctness checks passed\n'
