from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from perfrace.curate.report import read_report
from perfrace.release.archive import extract_task_archive
from perfrace.release.oci import ARTIFACT_TYPE, AttachedArtifact
from perfrace.release.packages import GhcrTaskPackages
from perfrace.release.publisher import (
    ImageRelease,
    InstancePublisher,
    InstanceValidationError,
)

IMAGE_DIGEST = "sha256:" + "a" * 64
ARTIFACT_DIGEST = "sha256:" + "b" * 64
IMAGE_REFERENCE = f"ghcr.io/example/perfrace-project-workload@{IMAGE_DIGEST}"


def _instance(root: Path, *, status: str = "IN_PROGRESS") -> Path:
    instance = root / "project--workload"
    workload = instance / "environment" / "workspace" / "workload"
    project = instance / "environment" / "workspace" / "project"
    tests = instance / "tests"
    workload.mkdir(parents=True)
    project.mkdir()
    (project.parent / ".gitignore").write_text("build/\n")
    (tests / "workload").mkdir(parents=True)
    (tests / "heldout").mkdir()
    (tests / "expected").mkdir()
    (project / "source.txt").write_text("source\n")
    (workload / "input.txt").write_text("input\n")
    (instance / "environment" / "Dockerfile").write_text(
        "FROM debian:bookworm-slim\nCOPY workspace/ /home/user/workspace/\n"
        "WORKDIR /home/user/workspace\n"
    )
    run_script = workload / "run.sh"
    run_script.write_text("#!/bin/sh\ncat input.txt\n")
    run_script.chmod(0o755)
    (tests / "workload" / "input.txt").write_text("input\n")
    for name in ("test.sh", "test_correctness.sh", "test_performance.sh"):
        script = tests / name
        script.write_text("#!/bin/sh\nexit 0\n")
        script.chmod(0o755)
    (instance / "instruction.md").write_text("Optimize `project/`, then run `workload/run.sh`.\n")
    (instance / "task.toml").write_text(
        """schema_version = "1.3"

[task]
name = "perfrace/project--workload"
description = "Optimize a project workload"

[perfrace.measurement]
measurement = "wall-clock"
direction = "minimize"
unit = "seconds"
workload = "project-workload"
n_warmup = 1
n_repetitions = 2
aggregator = "mean"
repetition_scope = "internal"

[agent]
timeout_sec = 1800

[verifier]
timeout_sec = 1200

[environment]
workdir = "/home/user/workspace"
network_mode = "public"
cpus = 2
memory_mb = 8192
storage_mb = 10240
"""
    )
    (instance / "report.md").write_text(
        f"""---
schema: 1
instance: project--workload
status: {status}
realism: APPROVED
reliability: APPROVED
integrity: APPROVED
updated: 2026-09-02T00:00:00Z
---

# Project workload

| Field | Value |
|---|---|
| Source | https://github.com/example/project |
| Revision | `abc` |
| Image | Pending |
| Started | 2026-09-02T00:00:00Z |
| Completed | Pending |
| Agent cost | Pending |
| Human interactions | Pending |

## Overview

Project workload.
"""
    )
    return instance


class FakeDocker:
    def __init__(self) -> None:
        self.build_contexts: list[Path] = []
        self.publish_count = 0
        self.verified_agent_setup: list[str] = []

    def build(self, context: Path) -> str:
        assert (context / "Dockerfile").is_file()
        self.build_contexts.append(context)
        return "sha256:" + "c" * 64

    def publish(self, local_image_id: str, repository: str, _tag: str) -> ImageRelease:
        self.publish_count += 1
        return ImageRelease(
            reference=f"{repository}@{IMAGE_DIGEST}",
            repository=repository,
            manifest_digest=IMAGE_DIGEST,
            local_image_id=local_image_id,
            size_bytes=123,
        )

    def verify_agent_setup(self, reference: str) -> None:
        self.verified_agent_setup.append(reference)


class FakeOras:
    def __init__(self, *, fail_attach: bool = False) -> None:
        self.archive: bytes | None = None
        self.fail_attach = fail_attach
        self.attach_count = 0

    def preflight(self) -> None:
        pass

    def attach_task(self, **kwargs) -> AttachedArtifact:
        self.attach_count += 1
        if self.fail_attach:
            raise RuntimeError("attach failed")
        self.archive = kwargs["archive_path"].read_bytes()
        return AttachedArtifact(
            reference=kwargs["image_reference"].split("@", 1)[0] + "@" + ARTIFACT_DIGEST,
            digest=ARTIFACT_DIGEST,
        )

    def fetch_manifest(self, _reference: str):
        return {
            "artifactType": ARTIFACT_TYPE,
            "subject": {"digest": IMAGE_DIGEST},
        }

    def pull(self, _reference: str, destination: Path) -> Path:
        assert self.archive is not None
        destination.mkdir(parents=True)
        target = destination / "task.tar.gz"
        target.write_bytes(self.archive)
        return target


REPOSITORY = "ghcr.io/example/perfrace-project-workload"


def _publisher(tmp_path: Path, *, status="ACCEPT", docker=None, oras=None, packages=None):
    root = tmp_path / "instances"
    root.mkdir()
    instance = _instance(root, status=status)
    return instance, InstancePublisher(
        instance_root=root,
        docker=docker or FakeDocker(),
        packages=packages or GhcrTaskPackages(oras or FakeOras()),
    )


@pytest.mark.parametrize("status", ["IN_PROGRESS", "REVISE", "ACCEPT"])
def test_publish_pins_only_snapshot_and_records_verified_release(
    tmp_path: Path,
    status: str,
) -> None:
    instance, publisher = _publisher(tmp_path, status=status)
    original = {p: p.read_bytes() for p in instance.rglob("*") if p.is_file()}
    record = publisher.publish(instance, repository=REPOSITORY)
    assert all(p.read_bytes() == content for p, content in original.items())
    assert read_report(instance / "report.md").status == status
    assert publisher.catalog.get(instance.name, REPOSITORY) == record
    assert not (instance.parent / ".releases").exists()
    assert len(publisher.docker.build_contexts) == 1
    assert publisher.docker.build_contexts[0] != instance / "environment"
    assert publisher.docker.verified_agent_setup == [IMAGE_REFERENCE]
    assert record.local_image_id == "sha256:" + "c" * 64
    archive = tmp_path / "published.tar.gz"
    archive.write_bytes(publisher.packages.oras.archive)
    extracted = tmp_path / "published"
    extract_task_archive(archive, extracted)
    task = tomllib.loads((extracted / "task.toml").read_text())
    assert task["environment"]["docker_image"] == IMAGE_REFERENCE
    del task["environment"]["docker_image"]
    assert task == tomllib.loads((instance / "task.toml").read_text())
    assert IMAGE_REFERENCE in (extracted / "report.md").read_text()
    assert read_report(extracted / "report.md").status == status
    assert record.source_content_hash != record.task_content_hash


@pytest.mark.parametrize(
    "relative",
    [
        "environment/workspace/project/source.txt",
        "data/paired/trajectory.json",
        "logs/verification.log",
        "curation.log",
    ],
)
def test_republish_updates_only_requested_target(tmp_path: Path, relative: str) -> None:
    instance, publisher = _publisher(tmp_path)
    changed = instance / relative
    changed.parent.mkdir(parents=True, exist_ok=True)
    changed.write_text("original\n")
    first = publisher.publish(instance, repository=REPOSITORY)
    other = publisher.publish(
        instance, repository="ghcr.io/example-owner/perfrace-project--workload"
    )
    changed.write_text("changed\n")
    second = publisher.publish(instance, repository=REPOSITORY)
    assert first.source_content_hash != second.source_content_hash
    assert publisher.catalog.get(instance.name, REPOSITORY) == second
    assert publisher.catalog.get(instance.name, other.repository) == other
    assert publisher.packages.oras.attach_count == 3
    assert read_report(instance / "report.md").status == "ACCEPT"


@pytest.mark.parametrize(
    "failure", ["build", "publish", "verify_agent_setup", "attach_task", "pull"]
)
def test_failure_preserves_source_and_previous_catalog(tmp_path: Path, failure, monkeypatch):
    instance, publisher = _publisher(tmp_path)
    publisher.publish(instance, repository=REPOSITORY)
    catalog = publisher.catalog.path.read_bytes()
    original = {p: p.read_bytes() for p in instance.rglob("*") if p.is_file()}

    def fail(*args, **kwargs):
        raise RuntimeError("injected failure")

    target = (
        publisher.docker
        if failure in {"build", "publish", "verify_agent_setup"}
        else publisher.packages.oras
    )
    monkeypatch.setattr(target, failure, fail)
    with pytest.raises(RuntimeError, match="injected failure"):
        publisher.publish(instance, repository=REPOSITORY)
    assert publisher.catalog.path.read_bytes() == catalog
    assert all(p.read_bytes() == data for p, data in original.items())


def test_build_uses_frozen_source_and_detects_concurrent_edit(tmp_path: Path, monkeypatch):
    instance, publisher = _publisher(tmp_path)
    source = instance / "environment/workspace/project/source.txt"

    def build(context):
        source.write_text("external edit\n")
        assert context != instance / "environment"
        assert (context / "workspace/project/source.txt").read_text() == "source\n"
        return "sha256:" + "c" * 64

    monkeypatch.setattr(publisher.docker, "build", build)
    with pytest.raises(RuntimeError, match="instance changed"):
        publisher.publish(instance, repository=REPOSITORY)
    assert source.read_text() == "external edit\n"
    assert not publisher.catalog.path.exists()


def test_rejects_invalid_namespace_before_build_or_publication(tmp_path: Path):
    instance, publisher = _publisher(tmp_path)
    config = instance / "task.toml"
    config.write_text(
        config.read_text().replace("perfrace/project--workload", "other/project--workload")
    )

    with pytest.raises(InstanceValidationError, match="perfrace/<instance-id>"):
        publisher.publish(instance, repository=REPOSITORY)

    assert not publisher.docker.build_contexts
    assert publisher.docker.publish_count == 0
    assert publisher.packages.oras.attach_count == 0
    assert publisher.catalog.get(instance.name, REPOSITORY) is None


def test_rejects_non_executable_verifier(tmp_path: Path):
    instance, publisher = _publisher(tmp_path)
    (instance / "tests/test.sh").chmod(0o644)
    with pytest.raises(InstanceValidationError, match="must be executable"):
        publisher.publish(instance, repository=REPOSITORY)
    assert publisher.docker.publish_count == 0


@pytest.mark.parametrize("target", [".cache", "releases"])
def test_rejects_symlinked_state_directory(tmp_path: Path, target: str):
    instance, publisher = _publisher(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (instance.parent / target).symlink_to(outside, target_is_directory=True)
    with pytest.raises(OSError):
        publisher.publish(instance, repository=REPOSITORY)
    assert not list(outside.iterdir())


def test_rejects_directory_claiming_another_instance_id(tmp_path: Path):
    instance, publisher = _publisher(tmp_path)
    mismatched = instance.parent / "other--workload"
    instance.rename(mismatched)
    with pytest.raises(InstanceValidationError, match="direct formal directory"):
        publisher.publish(mismatched, repository=REPOSITORY)


def test_rejects_outside_path(tmp_path: Path):
    instance, publisher = _publisher(tmp_path)
    outside = tmp_path / instance.name
    instance.rename(outside)
    with pytest.raises(InstanceValidationError, match="inside the configured instance root"):
        publisher.publish(outside, repository=REPOSITORY)


def test_rejects_unapproved_review_before_build(tmp_path: Path):
    instance, publisher = _publisher(tmp_path)
    report = instance / "report.md"
    report.write_text(report.read_text().replace("integrity: APPROVED", "integrity: REJECTED"))
    with pytest.raises(InstanceValidationError):
        publisher.publish(instance, repository=REPOSITORY)
    assert not publisher.docker.build_contexts


def test_build_ignores_development_image_reference(tmp_path: Path):
    instance, publisher = _publisher(tmp_path)
    task = instance / "task.toml"
    task.write_text(
        task.read_text().replace(
            "[environment]", '[environment]\ndocker_image = "ghcr.io/missing/image:old"'
        )
    )
    original = task.read_bytes()
    publisher.publish(instance, repository=REPOSITORY)
    assert len(publisher.docker.build_contexts) == 1
    assert task.read_bytes() == original


@pytest.mark.parametrize("defect", ["subject", "artifact_type", "archive"])
def test_invalid_remote_package_does_not_record_release(tmp_path: Path, monkeypatch, defect):
    instance, publisher = _publisher(tmp_path)
    if defect == "archive":
        attach = publisher.packages.oras.attach_task

        def corrupt(**kwargs):
            artifact = attach(**kwargs)
            publisher.packages.oras.archive += b"corruption"
            return artifact

        monkeypatch.setattr(publisher.packages.oras, "attach_task", corrupt)
    else:
        manifest = publisher.packages.oras.fetch_manifest("")
        if defect == "subject":
            manifest["subject"]["digest"] = "sha256:" + "f" * 64
        else:
            manifest["artifactType"] = "wrong"
        monkeypatch.setattr(publisher.packages.oras, "fetch_manifest", lambda _: manifest)
    with pytest.raises(InstanceValidationError):
        publisher.publish(instance, repository=REPOSITORY)
    assert not publisher.catalog.path.exists()
