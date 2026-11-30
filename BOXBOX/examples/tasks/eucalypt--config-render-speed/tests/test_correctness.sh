#!/bin/bash
set -uo pipefail

EU="$SRC_DIR/eucalypt/target/release/eu"
PASS=true

check_workload() {
    local workload_dir="$1" name="$2" expected_file="$3"
    local actual expected
    actual="$(
        ( cd "$workload_dir" && "$EU" "${name}.eu" -t main 2>/dev/null ) \
            | sha256sum | cut -d' ' -f1
    )"
    expected="$(cat "$expected_file")"
    if [ "$actual" != "$expected" ]; then
        echo "FAIL: $name - sha256 $actual, expected $expected"
        PASS=false
    else
        echo "PASS: $name"
    fi
}

check_workload "$TESTS_DIR/workload" config \
    "$TESTS_DIR/expected/config.sha256"
check_workload "$TESTS_DIR/heldout" config2 \
    "$TESTS_DIR/expected/config2.sha256"
check_workload "$TESTS_DIR/heldout" registry \
    "$TESTS_DIR/expected/registry.sha256"

if [ "$PASS" = false ]; then
    echo "CORRECTNESS FAILED"
    exit 1
fi
echo "All correctness checks passed"
