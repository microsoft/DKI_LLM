---
schema: 1
instance: ccc--compile-speed
status: ACCEPT
realism: APPROVED
reliability: APPROVED
integrity: APPROVED
updated: 2026-10-16T05:20:02.638342Z
---

# CCC compilation of SQLite

## Sources and workload

- CCC: https://github.com/anthropics/claudes-c-compiler at
  `6f1b99acb2f4ec2414592136c2009fe7713deec3`.
- SQLite: version 3.46.0, from
  https://www.sqlite.org/2024/sqlite-amalgamation-3460000.zip.

The editable compiler is under `environment/workspace/ccc/`. The task-owned
SQLite source and header are under `environment/workspace/workload/`; independent,
byte-identical copies are included under `tests/workload/`.

## Evaluation contract

From the container workspace, build with
`cargo build --release --manifest-path ccc/Cargo.toml`, then run
`./workload/run.sh` to compile SQLite to an object file.

`tests/test.sh` builds CCC, compiles and links SQLite with a verifier-owned driver,
and checks its output and three additional C programs against reference output.
Performance uses one warmup followed by five compile-to-object runs; the
measurement is the mean wall-clock seconds. Building CCC and checking the
resulting programs occur outside performance timing. Build, correctness, or
timed compilation failure emits `{"correct":false,"value":null}`. PerfRace supplies
the baseline and computes the speedup reward.

See [instruction.md](instruction.md) for the editable scope and requirements,
[task.toml](task.toml) for limits, and [NOTICE](NOTICE) for attribution.

## Provenance

This example retains the source task's benchmark review metadata above. The
source, workload inputs, task configuration, and verifier are copied from
PerfRace-Bench.
