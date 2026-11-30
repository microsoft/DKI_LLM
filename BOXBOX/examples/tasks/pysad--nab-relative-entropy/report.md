---
schema: 1
instance: pysad--nab-relative-entropy
status: ACCEPT
realism: APPROVED
reliability: APPROVED
integrity: APPROVED
updated: 2026-10-29T06:31:14.076324Z
---

# PySAD streaming anomaly detection

## Sources and workload

- PySAD: https://github.com/selimfirat/pysad at
  `f4a3cca86c67c55596db800c30784fd30cf923d2`.
- NAB inputs: https://github.com/numenta/NAB at
  `ea702d75cc2258d9d7dd35ca8e5e2539d71f3140`.

The workload replays seven `realKnownCause` time series, covering operational
metrics such as CPU utilization, machine temperature, and demand. The editable
implementation is under `environment/workspace/pysad/` and
`environment/workspace/app/`. The task-owned runner and visible input CSVs are
under `environment/workspace/workload/`.

## Evaluation contract

From the container workspace, `./workload/run.sh` loads the CSVs, then times the
ordered `RelativeEntropy.fit_score_partial` calls. Input loading occurs before
timing. The runner emits score results and `DETECT_SECONDS`.

`tests/test.sh` first checks the visible input hashes and compares results for an
independent copy of the scored streams and additional held-out streams against
stored reference results. Performance uses one warmup followed by five timed
runs; the measurement is the mean elapsed seconds. A failed correctness check
emits `{"correct":false,"value":null}`. PerfRace supplies the baseline and computes
the speedup reward.

See [instruction.md](instruction.md) for the editable scope and requirements,
[task.toml](task.toml) for limits, and [NOTICE](NOTICE) for attribution.

## Provenance

This example retains the source task's benchmark review metadata above. The
source, workload inputs, task configuration, and verifier are copied from
PerfRace-Bench; the vendored Git ignore rules include its bundled example data.
