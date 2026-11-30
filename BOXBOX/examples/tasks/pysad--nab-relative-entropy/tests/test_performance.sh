#!/usr/bin/env bash
set -euo pipefail

WORKSPACE="${WORKSPACE:?}"
PERFRACE_TMPDIR="${PERFRACE_TMPDIR:?}"
RUNNER="$WORKSPACE/workload/run.sh"
VALUES_FILE="$PERFRACE_TMPDIR/detect-seconds.txt"

run_once() {
  local name="$1"
  local output="$PERFRACE_TMPDIR/$name.json"
  local log="$PERFRACE_TMPDIR/$name.log"
  RESULTS_PATH="$output" timeout 180 "$RUNNER" >"$log"
  sed -n 's/^DETECT_SECONDS=//p' "$log"
}

run_once warmup >/dev/null
: >"$VALUES_FILE"
for repetition in 1 2 3 4 5; do
  run_once "measurement-$repetition" | tee -a "$VALUES_FILE"
done

python - "$VALUES_FILE" <<'PY'
import json
import statistics
import sys

values = [float(value) for value in open(sys.argv[1], encoding="utf-8")]
if len(values) != 5 or any(value <= 0 for value in values):
    raise SystemExit("invalid timing values")
mean = statistics.mean(values)
stdev = statistics.stdev(values)
print(
    json.dumps(
        {
            "correct": True,
            "value": mean,
            "details": {
                "values_seconds": values,
                "n_warmup": 1,
                "n_repetitions": 5,
                "aggregator": "mean",
                "stdev_seconds": stdev,
                "coefficient_of_variation": stdev / mean,
            },
        },
        separators=(",", ":"),
    )
)
PY
