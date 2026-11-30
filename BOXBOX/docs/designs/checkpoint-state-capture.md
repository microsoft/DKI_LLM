# Checkpoint State Capture

## Purpose and contract

Make an evaluated checkpoint inspectable through its candidate files, trajectory,
measurement and capture timing. Restore its selected workspace files offline
without rerunning the agent or verifier. State capture does not preserve process
memory, model activations, a running container or the complete build environment.

The supported file-scope, timing and failure contract lives in
[Candidate source snapshots](../../perfrace/run/README.md#candidate-source-snapshots).
This document explains the implementation and records its measured behavior.

## Ownership and execution

Artifacts and verification are independent responsibilities. The trial owns the
evaluation image; the verifier measures it, and the recorder captures its source.

| Component | Responsibility |
| --- | --- |
| [CheckpointTrial](../../perfrace/run/trial.py) | Select checkpoint boundaries, time verification, invoke capture, and archive measurements, trajectories and other artifacts. |
| [snapshot_image()](../../perfrace/run/verifier/shadow.py) | Pause the main container, commit one immutable image, and own image cleanup and the unpause attempt. |
| [PerfRaceVerifier](../../perfrace/run/verifier/verifier.py) | Run measurement repetitions in disposable shadow environments and write the measurement. It does not own artifact storage. |
| [SnapshotRecorder](../../perfrace/run/snapshots.py) | Establish scope, run the collector, transfer its output, invoke the host archive worker, and record failures and timings. |
| [snapshot_source.py](../../perfrace/run/snapshot_source.py) | Implement collection, indexed archives, independent patches and restoration using the standard library and Git. |

```text
CheckpointTrial._run_budgeted_verifier_iteration()
  snapshot_image(): pause main container -> commit image
    _verify_checkpoint() -> PerfRaceVerifier.verify()
    SnapshotRecorder.capture(image)
      _export() -> disposable collector container: collect()
      host worker: make_candidate()
  image cleanup -> unpause main container
  _collect_artifacts_phased() -> _archive_checkpoint_outputs()
```

The trial supplies `image_scope=lambda _: nullcontext(image)` to the verifier.
That scope exposes the existing image without removing it when verification
ends. The default verifier scope creates and owns an image for ordinary nop/patch
calls. This is an invocation-local dependency, not a serialized job setting or a
second verification API.

Verification precedes capture, and both read the same pre-test image. Measurement
repetitions use separate shadow containers; source export uses another disposable
container. Capture I/O does not overlap the timed workload. The main container
stays paused throughout the image scope. Host-side output archiving occurs after
the scope closes and does not require the image.

Baseline capture runs after environment setup and before agent setup. A reused
measurement still receives a fresh source capture through `capture_current()`;
score reuse does not imply source-artifact reuse. Unsubmitted agent turns do not
create source checkpoints.

## Source selection and persistent state

The packaged `environment/workspace` supplies the original path inventory, and
`[environment].workdir` identifies its runtime tree. Original paths are protected
from ignore rules; runtime additions follow initial root and nested `.gitignore`
files frozen at baseline creation. The shared
[workspace template](../../perfrace/curate/skill/workspace.gitignore) and task rules
describe generated directories. The recorder has no task-name-based exclusions.

The 10 MiB per-file cap applies to originals and additions alike. Root `workload/`
is immutable input: capture it once, then reuse its baseline file, oversized-file
and repository records without traversing it. This is a task invariant, not an
ignore rule or permission heuristic. Nested source directories named `workload/`
remain mutable. Git internals are omitted; symlinks are recorded without following
their targets.

Let `S0` be the selected baseline state and `St` a selected checkpoint state:

```text
Pt = diff(S0, St)
restore(S0, Pt, checkpoint_manifest) = St
```

Each patch refers directly to the shared baseline. Checkpoint manifests contain
the full selected inventory, including unchanged entries; only patch payloads are
incremental. Restoration does not require earlier checkpoints.

```text
trial/
  source-baseline/
    source.zip
    manifest.json
    timing.json
  checkpoints/<name>/
    candidate/
      changes.patch
      manifest.json
      timing.json
    agent/                 # copies of trajectory*.json
    verifier/              # measurement.json and verifier reports
    artifacts/             # other collected artifacts
```

Manifests record hashes, sizes, types, modes, symlink targets, Git identities,
oversized-file omissions, capture identity and status. The restored tree contains
the selected files; ignored dependencies and oversized inputs are absent.

## Collection, archives and validation

1. Traverse with `os.scandir()`, skipping Git internals and, for checkpoints, root
   workload. Apply frozen ignore rules to runtime additions. Other ignored
   directories are still traversed before filtering, accounting for original
   files and nested rule semantics.
2. Apply the size cap before reading contents and reuse file stat results during
   inventory construction. Hash mutable files serially; size or modification time
   alone is not proof of unchanged contents.
3. Compare with the baseline and export only required changed payloads. Hash those
   payloads while writing and check against the inventory. Read/write-only mode
   changes retain the complete mode in the manifest without exporting file bodies.
4. Transfer the export to the host. `materialize_changes()` uses the ZIP directory
   to locate and decompress only required old/new payloads, verifying their lengths
   and hashes in two temporary comparison trees.
5. Generate `git diff --no-index --binary` with content conversion and external
   diff tools disabled. Write the patch and full manifest. Patch generation needs
   no temporary Git object database and never modifies the agent's repository or
   index. The temporary export ZIP is discarded.

ZIP uses per-file compression at level 1. Member names reversibly percent-encode
filesystem bytes, preserving non-UTF-8 names. Unix modes and symlink targets are
retained; hard-linked paths store independent file contents. ZIP indexing reduces
payload reads, but its directory and full manifests still scale with entry count.
Mutable source is still scanned and hashed at every checkpoint.

Baseline creation unpacks and inventories its archive, then records the archive
checksum. Checkpoint capture verifies the baseline manifest identity and payloads
used for the diff; it does not reread the entire baseline archive or perform a
complete restoration before reporting success.

`restore()` checks baseline-manifest, full baseline-archive and patch checksums,
reconstructs files and metadata into a new directory, and performs one complete
final inventory/hash comparison. Intermediate directory maintenance does not
rehash contents. Path checks remain at archive and filesystem boundaries, and
restoration does not execute candidate code. Damage to unused baseline payloads
can be detected when they are read or during restoration.

## Failures, timing and resource ownership

Mapping failures, overlapping workspace mounts, export errors and capture
timeouts produce failed-capture evidence without replacing the verifier result.
Cancellation before capture is recorded by the trial; cancellation during capture
records failure and propagates. Cleanup is protected from cancellation, and the
image scope always attempts to unpause the main container. An image is retained
if a consumer could not remove its container.

Capture has a 300-second deadline and separately bounded container cleanup.
Verification work includes image preparation, verifier execution, source capture,
image cleanup and output archiving. The full workflow is timed as one interval.
Production `timing.json` reports export, transfer,
archive and cleanup separately; export includes collector creation and execution.

`_export()` starts a separate collector container and uses the source environment's
trial CPU lease, when present, as its `--cpuset-cpus`. The collector does not acquire
or release that lease. No additional CPU quota or memory limit is applied.
`make_baseline()` and `make_candidate()` execute in the host worker and inherit its
CPU affinity. See [Trial CPU placement](../../perfrace/run/README.md#trial-cpu-placement)
for reservation ownership and isolation scope. The validation below
explicitly applies resource limits and CPU-set pinning to each collector container.

## Recorded validation: 101 tasks, 291 checkpoints

The 2026-11-04 replay used all 101 baselines and 291 captured checkpoints from the
30-minute Terminus Frozen smoke fixture. Each candidate's selected source was
reconstructed in its task image, retaining the image's dependencies and ignored
runtime directories. A fresh container then ran the accepted serial collector
with **2 vCPU, 8 GiB RAM, no swap and no network**. One small task ran as a preflight,
followed by up to **42 concurrent task workers**, with one observation per
checkpoint. No agent or verifier was rerun.

Each task held one shared-host CPU lease across its checkpoints. On this SMT-2
host, the lease comprised both logical CPUs of one physical core. Containers used
`--cpuset-cpus` as well as `--cpus 2`. All 291 effective affinities matched their
leases; the 101 task lease intervals had no overlapping CPU allocations, with a
peak of 42 active leases. Cores occupied by existing pinned containers were excluded.

The measured work is `collect()` inside the constrained container plus the host
subprocess running `make_candidate()`. Input preparation, image commit, Docker
control, transfer and restoration checks are excluded from this sum. Run records
retain preparation, Docker/transfer and restoration timings separately, together
with coarse collection phase timings.

| Capture metric | Collect + host archive |
| --- | ---: |
| Cumulative time | 223.459 s |
| Median | 0.309 s |
| P95 | 3.202 s |
| Maximum | 8.586 s |

**101/101 tasks and 291/291 checkpoints passed.** All selected inventories and
oversized-file records matched the fixture, and all 291 patches were
byte-identical to their expected patches. Every output passed restoration with a
complete final inventory/hash comparison. P95 selects index
`floor((N - 1) * 0.95)` in sorted samples. Cumulative time sums checkpoint
durations; the complete replay, including preparation and checks, took
186.78 seconds.

The longest checkpoint was `rspress--react-native-paper/checkpoint-01`:
8.586 seconds, comprising 8.173 seconds of collection and 0.413 seconds of host
archive work, for a 610-byte patch. It recorded 156.63 MB of actual disk reads;
Rspress's next two captures took 5.017 and 5.086 seconds with no actual disk reads.
None of the 291 samples experienced CPU quota throttling. Tileserver's two
checkpoints took 6.588 and 6.059 seconds. Small patches still require source
scanning and inventory work; ignored runtime directories are traversed before
filtering.

Shared baseline ZIPs occupied 3,676,964,740 bytes; all patches together occupied
3,263,714 bytes, excluding manifests and other trial artifacts. The replay used
each task image's Python and did not flush filesystem caches. Host archive workers
avoided their own task's CPUs, while other host work and I/O remained shared.
The replay retains initial image dependencies, but cannot reproduce ignored files
or Git history created by the original agent. These are single replay observations,
not full live capture latency measurements.

## Evidence and provenance

Raw runs under `exp/` are local artifacts excluded from normal Git clones. This
document preserves the design and summary results; these links identify detailed
evidence when the artifacts are available.

- [Original 101-task fixture](../../exp/exp-009-artifacts-smoke/fixtures/checkpoint-smoke-101-20261103/README.md).
- [291-checkpoint findings](../../exp/exp-009-artifacts-smoke/cpuset-291-20261104T083100Z/findings.md),
  [summary](../../exp/exp-009-artifacts-smoke/cpuset-291-20261104T083100Z/summary.json),
  [per-checkpoint timings](../../exp/exp-009-artifacts-smoke/cpuset-291-20261104T083100Z/checkpoints.csv),
  [CPU placement audit](../../exp/exp-009-artifacts-smoke/cpuset-291-20261104T083100Z/analysis.json)
  and [provenance](../../exp/exp-009-artifacts-smoke/cpuset-291-20261104T083100Z/metadata.json).
- Measured collector SHA-256:
  `8d785ddd876ef11d66ac4a927c48b65349fe4765d0ac965cfc8a77a81422357c`.
  BOXBOX HEAD was `a950d267`; the collector included uncommitted changes frozen in
  the run's worker and `boxbox.patch`. Benchmark rules came from `b80e347051`.
- Regression coverage: [source capture and restoration](../../tests/perfrace/run/test_snapshot_source.py),
  [recorder failures and cleanup](../../tests/perfrace/run/test_snapshots.py), and
  [checkpoint lifecycle and budgeting](../../tests/perfrace/run/test_checkpoint_trial.py).
