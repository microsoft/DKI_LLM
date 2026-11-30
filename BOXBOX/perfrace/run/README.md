# PerfRace run

## Preliminary

Use a separate Docker service for PerfRace so setup and cleanup leave the host's
existing Docker containers alone:

| Docker context | Purpose |
| --- | --- |
| `default` | Existing Docker; unchanged by this installer. |
| `perfrace` | Experiment Docker, with XFS storage that enforces disk quotas. |

The two services have separate images, containers, volumes, and networks. They
still share the host's CPU, memory, and disk bandwidth; this is not a separate VM.

### 1. Set up once

Requires Debian/Ubuntu, systemd, cgroup v2, Docker Engine and Compose, and a user
already in the `docker` group. The installer uses `sudo` and installs missing
`xfsprogs` and `tmux`.

From the BOXBOX checkout:

```bash
sudo python3 perfrace/run/scripts/setup_docker_xfs.py \
  --storage-dir /Data/perfrace-xfs --size-gib 512 --user "$(id -un)"
```

Choose a **new directory** under an existing root-owned parent. Without `/Data`,
use `/var/lib/perfrace-xfs`. The example needs 520 GiB free; the disk image grows
as used. Add `--check` for a read-only preflight.

Setup runs in tmux and prints the exact attach command and log directory.
Replace `PRINTED_ID` below with the ID it prints:

```bash
sudo tail -f /var/log/perfrace-docker/PRINTED_ID/console.log
# Ctrl-C stops following the log, not setup.
sudo cat /var/log/perfrace-docker/PRINTED_ID/exit-status
```

**Only exit status `0` means success.** Setup tests disk-quota enforcement and
recovery, container-to-host access, DNS, and outbound networking. It pulls a small
test image but makes no model calls. Rerunning the same setup command after a
completed installation repeats these checks without recreating storage.

### 2. Build and run using the same Docker

Prepare a private run config from the [example](../../configs/run.example.yaml).
Start an experiment shell with the Docker selection explicitly passed to tmux:

```bash
tmux new-session -s perfrace-eval -e DOCKER_CONTEXT=perfrace
# Inside tmux, from the BOXBOX checkout, with model credentials configured:
docker info --format 'Driver={{.Driver}} Root={{.DockerRootDir}}'
uv run perfrace run -c configs/local.yaml --path /path/to/PerfRace-Bench/TASK_ID
```

Build task images in this same context: **images in `default` are not available
in `perfrace`**. Existing shells do not automatically switch; pass
`-e DOCKER_CONTEXT=perfrace` when creating another tmux session. Follow the
[experiment conventions](../../exp/README.md) for logs and exit-status recording.

### 3. Inspect or repair

```bash
sudo systemctl status perfrace-docker.service --no-pager
sudo journalctl -u perfrace-docker.service -n 100 --no-pager
docker --context perfrace ps
```

If the XFS disk exists but service startup or container checks fail, finish any
active runs, then repair the service without recreating the disk:

```bash
sudo systemctl stop perfrace-docker.service &&
sudo python3 perfrace/run/scripts/setup_docker_xfs.py --repair-service
```

Repair uses the saved configuration in `/etc/perfrace-docker/`, backs up the
service file, and prints a new log directory. Again, wait for exit status `0`.
To stop only this Docker, use `sudo systemctl stop perfrace-docker.service`;
start it again with `sudo systemctl start perfrace-docker.service`.

### Important limits

- Keep task disk limits enabled. Quotas cover container writable layers, not
  bind mounts or volumes. Monitor host free space; keep the XFS image intact.
- Both Docker sockets grant host-root-equivalent access; keep them private.
- Host proxies must listen on a reachable address, such as `0.0.0.0`, for
  containers using `host.docker.internal` to reach them.
- Published container ports live inside the private network namespace, not on
  the host's localhost. Inspect them with:

  ```bash
  sudo ip netns exec perfrace-docker curl http://127.0.0.1:PORT
  ```

## Model gateway

The gateway forwards OpenAI-compatible `/v1/responses` and
`/v1/chat/completions` calls, including SSE requests with `stream: true`.
Streaming clients receive events as they arrive. Session authentication, model
restrictions, and upstream session routing apply to both JSON and SSE calls.

For streaming Chat Completions, request `stream_options.include_usage: true`
to receive the usage needed for cost accounting. Missing usage marks the
session's cost as unknown. See [model-call recording](../../docs/designs/model-call-recording.md)
for response capture, completion, and failure semantics.

## Trial CPU placement

Enable `host_resources.trial_process_isolation` to give each Trial a distinct CPU
set shared by its worker, child processes, and containers. Requires
`host_resources.enabled`, a positive even task CPU count, and a shared `lock_dir`
for coordination across runs.

The parent releases CPUs after worker exit and container cleanup; failed cleanup
keeps them reserved. Shared host services are outside this isolation. Reservations
do not survive parent exit.

## Checkpoint artifacts

- `agent/` retains the trial's native session files and cumulative logs, including
  after final delivery.
- `checkpoints/<name>/agent/` snapshots `trajectory*.json` files with their
  relative paths, preserving earlier trajectories when the live files change.
- `checkpoints/<name>/verifier/` holds evaluation reports;
  `checkpoints/<name>/artifacts/` holds collected outputs.

Checkpoint archiving does not duplicate other native logs or session files.
Host log storage still needs free-space monitoring.

## Candidate source snapshots

Time-budgeted Docker trials save source snapshots for each evaluated checkpoint
without additional run configuration.

Capture covers the task's existing `[environment].workdir`; task packages need
no additional capture configuration. The packaged `environment/workspace` tree
provides the original file inventory. Original files are included regardless of
ignore rules. Additional runtime files follow the initial `.gitignore` rules,
including nested rules, frozen when the baseline is captured. Later edits to
ignore files do not change this policy. Git internals are excluded, and symlinks
are preserved without following their targets.

Regular files larger than 10 MiB (10,485,760 bytes) are excluded from both the
baseline and every checkpoint, including packaged files and workload inputs.
Files exactly at the limit are included. The collector checks sizes before
hashing or packing contents; oversized `.gitignore` files are not read as rules.
Each manifest's `oversized_files` maps otherwise eligible omitted paths to their
byte sizes. These files are absent from the restored workspace. A file that grows
beyond the limit is removed on restore; one that shrinks within the limit is
included again. This is a per-file limit, not a limit on the total patch size.

Before agent setup, the trial saves `source-baseline/source.zip` and its
`manifest.json`. Each official evaluation, including final delivery, exports the
same immutable image used by its verifier. Reused scores receive a fresh capture
of the current candidate; unsubmitted turns do not create source snapshots.

The baseline captures the complete source scope once. The workspace-root
`workload/` is immutable task input: checkpoints reuse its baseline file inventory,
oversized-file records and repository metadata without traversing the directory
or reading its contents. It remains available from the baseline on restore,
subject to the same initial ignore rules and file-size limit. Changes under this
immutable directory are not captured. Source subdirectories named `workload/`
are scanned normally.

Each checkpoint scans the mutable scope in the shared evaluation image and
compares file hashes, permissions and links against the baseline. Only changed
payloads are exported; unchanged files reuse the baseline manifest.
When a regular file's content and all permission bits except read/write bits are
unchanged, its full mode is recorded in the manifest without exporting its body
or extracting its baseline body for diff generation.

Source archives use ZIP with per-file compression. Diff generation looks up only
the required baseline files through the ZIP directory and verifies their contents
against the manifest. The full archive checksum is recorded at baseline creation
and checked on restore; checkpoint capture does not reread the entire baseline
to verify it. Damage to unused baseline contents is detected when they are read
or when the checkpoint is restored.

ZIP member paths percent-encode filesystem bytes, preserving `/` separators, so
non-UTF-8 names remain recoverable. Manifests retain the original names, and
`restore()` decodes archive paths. Generic ZIP tools display the encoded names.
Symlinks preserve their targets; hard-linked paths store independent file contents.

`CheckpointTrial` holds the evaluation image in a `snapshot_image()` context
through verification and capture. `PerfRaceVerifier.verify()` obtains its image
through an invocation-local `image_scope` factory; the trial supplies a borrowing
context, and single-step nop/patch evaluations use the default owning context.
Verification and source capture are independent calls, and only the owning
context removes the image. Live image scopes are never serialized in job config.

```text
checkpoints/<name>/candidate/
  changes.patch
  manifest.json
  timing.json
```

Each binary-capable patch is independent and relative to the baseline. Manifests
record file hashes, permissions, links, Git identities and capture status. The
`restore()` function in `snapshot_source.py` reconstructs a checkpoint into a new
directory and checks the baseline, patch and resulting file inventory. It
restores workspace files, not a running container or external dependencies.

An unavailable package-to-runtime mapping, mounted workspace, export failure or
interrupted capture produces an explicit failed capture. Capture failure leaves
the verifier score available. Cancellation before checkpoint source capture starts
is recorded at the trial level, without a candidate capture manifest. Cancellation
during capture records its failure before propagating to the trial lifecycle.
The agent repository and index are never modified.

Capture has its own 300-second timeout; cleanup is separately bounded. The main
task remains paused during capture. `timing.json` records capture duration and
its export, transfer, archive and cleanup phases. The verification work budget
includes image preparation, verifier execution, source capture, image cleanup
and output archiving. Reusing a measurement charges its output archiving and
source capture time. Image creation has a separate timeout; the verifier
receives its full timeout once the image is ready. If image preparation fails,
its elapsed time is still charged, but verifier timing is absent.
Image preparation and cleanup failures retain
their original exception types; only verifier timeouts become `VerifierTimeoutError`.

See [Checkpoint State Capture](../../docs/designs/checkpoint-state-capture.md)
for implementation responsibilities and recorded fixture measurements.
