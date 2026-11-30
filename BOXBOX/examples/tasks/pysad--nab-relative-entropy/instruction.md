# Optimize streaming relative-entropy detection

PySAD is replaying seven timestamped operational metrics from NAB: known
server, machine, demand, and user-behavior failure cases. The current
relative-entropy detector takes too long to update and score every event.

Improve the implementation so that the same streams are processed faster while
preserving the detector's observable results.

## Build and run

From the workspace root, run:

```bash
./workload/run.sh
```

The command prints `DETECT_SECONDS=<seconds>`. It loads the supplied CSV
streams before the timer starts, then measures only the ordered
`RelativeEntropy.fit_score_partial` operations. Lower is better.

## Requirements

- Modify files only under `pysad/` and `app/`. Do not modify `workload/` or replace
  `workload/run.sh`.
- Preserve every output score and the ordered per-stream result for the
  supplied inputs.
- Preserve this behavior for ordinary other timestamped `timestamp,value` CSV
  streams, including different operational metrics and stream lengths.
- Improve the general detector implementation. Do not identify, special-case,
  cache, or return stored output based on a supplied input's name, path,
  content, or digest.
