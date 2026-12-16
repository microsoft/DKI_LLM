# Publish task snapshots

PerfRace-Bench owns the editable task definition, source, workload inputs,
verification code, and evidence. For local development, leave
`environment.docker_image` unset in `task.toml`. When this field is absent,
`perfrace run` builds an image from the task's `environment/Dockerfile`, reusing
Docker's build cache. When the field is set, `perfrace run` uses that image;
an unavailable reference causes an error.

Acceptance is a construction decision. Publishing does not accept a task, repeat
its reviews, or modify its development `task.toml` or `report.md`.

## Commands

Both modes require Docker with Buildx and a Docker login with GHCR package-write
access. The repository owner namespace and login account can differ when that
account has permission to write there.
Set the benchmark root explicitly or through `PERFRACE_INSTANCE_ROOT`.

| Command | Runtime image | Task package |
| --- | --- | --- |
| `perfrace publish ghcr` | GHCR | GHCR OCI artifact |
| `perfrace publish hf` | GHCR | Hugging Face Dataset archive |

The `ghcr` mode also requires ORAS 1.3.3 authenticated to GHCR. The `hf` mode uses
the Hugging Face SDK, with credentials from `hf auth login` or `HF_TOKEN`. Create
the destination Dataset repository with the intended visibility before publishing;
the command checks write access before building and does not change its visibility.

```bash
export PERFRACE_INSTANCE_ROOT=/path/to/PerfRace-Bench

# Both the image and task package go to GHCR.
perfrace publish ghcr "$PERFRACE_INSTANCE_ROOT/<task-id>" \
  --namespace "ghcr.io/<user>/perfrace-bench"

# Image in GHCR; task package in an existing HF Dataset.
perfrace publish hf "$PERFRACE_INSTANCE_ROOT/<task-id>" \
  --namespace "ghcr.io/<user>/perfrace-bench" --dataset "<user-or-org>/PerfRace-Bench"

# All accepted tasks from a prepared public source snapshot.
perfrace publish hf --all-accepted --instance-root /path/to/public-snapshot \
  --namespace "ghcr.io/<user>/perfrace-bench" --dataset "<user-or-org>/PerfRace-Bench"
```

Select `ghcr` or `hf` explicitly. Both support a task path or `--all-accepted`.
`--namespace` is a required repository prefix, such as `ghcr.io/<user>` or
`ghcr.io/<user>/perfrace-bench`. It can contain multiple path segments and is
normalized to lowercase. Each image repository is `<namespace>/<task-id>`, using
the ID in `task.name`, including for a staging workspace. No prefix is added to
the task ID. For example, `ghcr.io/<user>/perfrace-bench` produces
`ghcr.io/<user>/perfrace-bench/<task-id>`.

`--batch-size N` limits a batch to its first N accepted tasks in sorted order.
Batch failures are reported individually; remaining tasks continue, and the
command exits unsuccessfully if any task failed.

Every invocation publishes a snapshot. Run the same command after editing a task
to replace that destination's current catalog record. `--tag` controls the mutable
GHCR image tag; recorded images always use immutable digests. HF uploads write
`tasks/<task-id>.tar.gz` to the Dataset's default branch and record the returned
commit ID. `--tag` does not create an HF release tag. Every publication builds from
the frozen task's Dockerfile context, reusing Docker's build cache.

## Snapshot and catalog contract

The source checkout determines the package contents. Internal task packages can
include the task root's `data/`, `logs/`, and `*.log` evidence files. The packager
also includes `task.toml`, `instruction.md`, `README.md` when present, `report.md`,
and files under `environment/`, `tests/`, `solution/`, and `steps/`, subject to
task-local exclusions. `.dashboard/` and `.release-checklist/` remain excluded
at every depth.

For a public release, prepare a separate source snapshot containing the selected
tasks. Omit task-root `data/`, `logs/`, and `*.log` files from that snapshot;
retain runtime inputs and licenses under `environment/` and `tests/`, including
nested directories named `data` or `logs`. Preserve relative runtime symlinks,
and verify that they do not depend on omitted files. Materialize the snapshot's
Git LFS inputs before building images or task archives.

Keep the complete source and audit evidence in the private repository. Start the
public repository with the prepared snapshot and fresh Git history; copying the
internal repository's history or release catalog would expose previous private
contents. GitHub visibility applies to a whole repository, not individual
branches. Vendored Git metadata required by a workload remains a task input.

Run the same publish command against the prepared source snapshot, using it as
`--instance-root`. The publisher builds images and archives from that source;
it does not decide which evidence should be public.

Publication requires approved realism, reliability, and integrity reviews and a
report status of `IN_PROGRESS`, `REVISE`, or `ACCEPT`. Accepted tasks must be in
their matching formal directory. Other approved tasks may also be published from
a staging workspace when no formal directory with that task ID exists.

The publisher freezes the complete task package, builds from the frozen
environment context, uploads the image, verifies its digest and required agent
tools, and inserts that immutable reference into the snapshot's task.toml and
report. The selected storage adapter uploads the task archive, then downloads it
by immutable reference. Shared checks verify the archive digest, content hash,
file count, task identity, and pinned image. GHCR also verifies the OCI artifact
type and image subject. Source edits during publication cause the operation to
fail before recording a release. Uploaded artifacts can remain after
a failure; the previous catalog entry and development files remain intact.

`releases/instance-releases.json` is the sole release catalog, with schema version
2 and entries at `instances[task_id][destination]`. GHCR destinations use the full
image repository, while HF destinations use `hf://datasets/<user-or-org>/<dataset>`.
The two modes and distinct repositories keep independent current records.
Each entry stores the image and task-artifact references, source and package
hashes, archive digest, file count, and publication time. Publishing replaces
only one destination's entry, under a catalog lock; Git history retains previous
records. Imported records may have a null source hash when it was not recorded.

```bash
perfrace export-releases --output /path/to/catalog-copy.json
```

Export copies the versioned catalog; it does not reconstruct records from local
`.releases` state. Publication does not commit or push Git changes. Review and
version the updated catalog with the benchmark sources.

## Download HF packages and link a paper

An HF task reference has the form
`hf://datasets/<user-or-org>/<dataset>@<commit>/tasks/<task-id>.tar.gz`.
Download that exact commit to reproduce a recorded release:

```bash
hf download "<user-or-org>/PerfRace-Bench" "tasks/<task-id>.tar.gz" \
  --repo-type dataset --revision "<commit>" --local-dir ./download
mkdir -p "./tasks/<task-id>"
tar -xzf "./download/tasks/<task-id>.tar.gz" -C "./tasks/<task-id>"
perfrace run -c /path/to/run-config.yaml --path "./tasks/<task-id>"
```

The package's `task.toml` pins its GHCR image. Dataset descriptions, license
information, and citations belong in the HF repository's `README.md`; publishing
a task archive leaves that card intact. To associate the Dataset with a paper,
include its arXiv URL or `https://huggingface.co/papers/<arxiv-id>` in the card.
HF extracts the arXiv ID and links the paper automatically, as described in the
[HF Paper Pages documentation](https://huggingface.co/docs/hub/paper-pages#linking-a-paper-to-a-model-dataset-or-space).
