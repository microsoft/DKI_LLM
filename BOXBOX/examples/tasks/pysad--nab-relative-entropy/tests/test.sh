#!/usr/bin/env bash
set -euo pipefail

TESTS_DIR="$(cd "$(dirname "$0")" && pwd)"
WORKSPACE="${WORKSPACE:-/home/user/workspace}"
PERFRACE_TMPDIR="${PERFRACE_TMPDIR:-/home/user/test-tmp}"
mkdir -p "$PERFRACE_TMPDIR"
export TESTS_DIR WORKSPACE PERFRACE_TMPDIR

if ! bash "$TESTS_DIR/test_correctness.sh"; then
  printf '{"correct":false,"value":null}\n'
  exit 0
fi

exec bash "$TESTS_DIR/test_performance.sh"
