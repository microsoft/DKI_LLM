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

Install Docker with Buildx and ORAS 1.3.3, and authenticate Docker and ORAS to the
GHCR account with package-write access. The repository owner namespace and the
login account can differ when that account has permission to write there.
Set the benchmark root explicitly or through `PERFRACE_INSTANCE_ROOT`.

```bash
export PERFRACE_INSTANCE_ROOT=/path/to/PerfRace-Bench

# One task: builds its frozen Dockerfile context.
perfrace publish "$PERFRACE_INSTANCE_ROOT/<task-id>" --namespace "ghcr.io/<user>"

# All accepted tasks; each becomes ghcr.io/<user>/perfrace-<task-id>.
perfrace publish --all-accepted --namespace "ghcr.io/<user>"
```

`--namespace` is required. Each repository name is `perfrace-<task-id>`, using the
ID in `task.name`, including for a staging workspace. `--batch-size N` limits a
batch to its first N accepted tasks in sorted order. Batch failures are reported
individually; remaining tasks continue, and the command exits unsuccessfully if
any task failed.

Every invocation publishes a snapshot. Run the same command after editing a task
to replace that destination's current catalog record. `--tag` controls the mutable
upload tag; the recorded references always use immutable digests. Every publication
builds from the frozen task's Dockerfile context, reusing Docker's build cache.

## Snapshot and catalog contract

Publication requires approved realism, reliability, and integrity reviews and a
report status of `IN_PROGRESS`, `REVISE`, or `ACCEPT`. Accepted tasks must be in
their matching formal directory. Other approved tasks may also be published from
a staging workspace when no formal directory with that task ID exists.

The publisher freezes the complete task package, builds from the frozen
environment context, uploads the image, verifies its digest and required agent
tools, and inserts that immutable reference into the snapshot's task.toml and
report. It attaches the task archive to the image using OCI, downloads the archive,
and verifies its identity and contents. Source edits during publication cause the
operation to fail before recording a release. Uploaded artifacts can remain after
a failure; the previous catalog entry and development files remain intact.

`releases/instance-releases.json` is the sole release catalog, with schema version
2 and entries at `instances[task_id][full_repository]`. Each entry stores the image
and task-artifact references, source and package hashes, archive digest, file count,
and publication time. Each task can have several destinations. Publishing replaces
only one destination's entry, under a catalog lock; Git history retains previous
records. Imported records may have a null source hash when it was not recorded.

```bash
perfrace export-releases --output /path/to/catalog-copy.json
```

Export copies the versioned catalog; it does not reconstruct records from local
`.releases` state. Publication does not commit or push Git changes. Review and
version the updated catalog with the benchmark sources.
