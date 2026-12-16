---
schema: 1
instance: eucalypt--config-render-speed
status: ACCEPT
realism: APPROVED
reliability: APPROVED
integrity: APPROVED
updated: 2026-10-16T09:12:06.182821Z
---

# Eucalypt configuration rendering

## Sources and workload

Eucalypt is based on https://github.com/curvelogic/eucalypt at
`2380a95f72ede6484d51d8faf6e6fed4e82ee37d`. The task includes the benchmark's
materialized source tree, build metadata, configuration program, and inventory.

The editable interpreter and standard library are under
`environment/workspace/eucalypt/`. The task-owned `workload/config.eu` program
expands a service inventory into Kubernetes resources for multiple environments.

## Evaluation contract

From the container workspace, build with
`cargo build --release --manifest-path eucalypt/Cargo.toml`, then run
`./workload/run.sh`.

`tests/test.sh` builds the interpreter before measurement and compares the
SHA-256 hashes of rendered output for the scored configuration and two additional
programs against reference hashes. Performance uses one warmup followed by three
runs of the scored render; the measurement is the mean wall-clock seconds. Each
timed output is also checked. Build or correctness failure emits
`{"correct":false,"value":null}`. PerfRace supplies the baseline and computes
the speedup reward.

See [instruction.md](instruction.md) for the editable scope and requirements,
[task.toml](task.toml) for limits, and [NOTICE](NOTICE) for attribution.

## Provenance

This example retains the source task's benchmark review metadata above. The
source, workload inputs, task configuration, and verifier are copied from
PerfRace-Bench. License attachments accompany the source, and the vendored Git
ignore rules include `lib/test.eu`.
