from __future__ import annotations

import io
import tarfile
from pathlib import Path

import pytest

from perfrace.release.archive import (
    create_task_archive,
    extract_task_archive,
    verify_task_archive,
)


def _task_files(root: Path) -> None:
    (root / "environment" / "workspace" / "project").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "task.toml").write_text('[task]\nname = "perfrace/project--workload"\n')
    (root / "instruction.md").write_text("Optimize the project.\n")
    (root / "report.md").write_text("report\n")
    script = root / "tests" / "test.sh"
    script.write_text("#!/bin/sh\nexit 0\n")
    script.chmod(0o755)


def test_task_archive_is_deterministic_and_preserves_modes(tmp_path: Path) -> None:
    task = tmp_path / "task"
    _task_files(task)

    first = create_task_archive(task, tmp_path / "first.tar.gz")
    second = create_task_archive(task, tmp_path / "second.tar.gz")

    assert first.content_hash == second.content_hash
    assert first.archive_digest == second.archive_digest
    extracted = tmp_path / "extracted"
    count = verify_task_archive(
        first.path,
        extracted,
        expected_content_hash=first.content_hash,
        expected_archive_digest=first.archive_digest,
    )
    assert count == first.file_count
    assert (extracted / "tests" / "test.sh").stat().st_mode & 0o111


def test_task_archive_rejects_path_traversal(tmp_path: Path) -> None:
    archive_path = tmp_path / "unsafe.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        content = b"bad"
        info = tarfile.TarInfo("../outside")
        info.size = len(content)
        archive.addfile(info, io.BytesIO(content))

    with pytest.raises(ValueError, match="unsafe task archive entry"):
        extract_task_archive(archive_path, tmp_path / "output")


def test_task_archive_rejects_external_symlinks(tmp_path: Path) -> None:
    task = tmp_path / "task"
    _task_files(task)
    outside = tmp_path / "outside"
    outside.write_text("secret\n")
    (task / "environment" / "workspace" / "project" / "linked").symlink_to(outside)

    with pytest.raises(ValueError, match="must be relative|escapes the task root"):
        create_task_archive(task, tmp_path / "task.tar.gz")


def test_task_archive_preserves_safe_file_symlinks(tmp_path: Path) -> None:
    task = tmp_path / "task"
    _task_files(task)
    project = task / "environment" / "workspace" / "project"
    target = project / "LICENSE.txt"
    target.write_text("license\n")
    (project / "license-link.txt").symlink_to("LICENSE.txt")

    archive = create_task_archive(task, tmp_path / "task.tar.gz")
    extracted = tmp_path / "extracted"
    verify_task_archive(
        archive.path,
        extracted,
        expected_content_hash=archive.content_hash,
        expected_archive_digest=archive.archive_digest,
    )

    link = extracted / "environment" / "workspace" / "project" / "license-link.txt"
    assert link.is_symlink()
    assert link.readlink() == Path("LICENSE.txt")


def test_task_archive_rejects_symlinked_gitignore(tmp_path: Path) -> None:
    task = tmp_path / "task"
    _task_files(task)
    outside = tmp_path / "outside-gitignore"
    outside.write_text("environment/\n")
    (task / ".gitignore").symlink_to(outside)

    with pytest.raises(ValueError, match="cannot contain symlinks"):
        create_task_archive(task, tmp_path / "task.tar.gz")


def test_task_archive_preserves_links_to_unbuilt_outputs(tmp_path: Path) -> None:
    task = tmp_path / "task"
    _task_files(task)
    project = task / "environment" / "workspace" / "project"
    (project / "bin").mkdir()
    (project / "bin" / "runner").symlink_to("../target/bin/runner")

    archive = create_task_archive(task, tmp_path / "task.tar.gz")
    extracted = tmp_path / "extracted"
    verify_task_archive(
        archive.path,
        extracted,
        expected_content_hash=archive.content_hash,
        expected_archive_digest=archive.archive_digest,
    )
    link = extracted / "environment/workspace/project/bin/runner"
    assert link.is_symlink()
    assert link.readlink() == Path("../target/bin/runner")
    assert not link.exists()
    repeated = create_task_archive(extracted, tmp_path / "repeated.tar.gz")
    assert repeated.archive_digest == archive.archive_digest


@pytest.mark.parametrize(
    "target",
    ["../../outside/missing", "../.dashboard/missing", "../.release-checklist/missing"],
)
def test_missing_link_targets_cannot_escape_or_reference_private_state(
    tmp_path: Path, target: str
) -> None:
    task = tmp_path / "task"
    _task_files(task)
    (task / "data").mkdir()
    (task / "data" / "linked").symlink_to(target)
    with pytest.raises(ValueError, match="escapes the task root|private state"):
        create_task_archive(task, tmp_path / "task.tar.gz")


def test_task_evidence_roundtrips_and_changes_release_identity(tmp_path: Path) -> None:
    task = tmp_path / "task"
    _task_files(task)
    (task / "data" / "paired").mkdir(parents=True)
    (task / "logs").mkdir()
    evidence = task / "data" / "paired" / "trajectory.json"
    evidence.write_text('{"result": "accepted"}\n')
    (task / "logs" / "verification.log").write_text("correctness passed\n")
    (task / "curation.log").write_text("reviewed workload\n")
    (task / "exploration-notes.txt").write_text("not a task release input\n")

    archive = create_task_archive(task, tmp_path / "task.tar.gz")
    extracted = tmp_path / "extracted"
    verify_task_archive(
        archive.path,
        extracted,
        expected_content_hash=archive.content_hash,
        expected_archive_digest=archive.archive_digest,
    )
    for relative in ("data/paired/trajectory.json", "logs/verification.log", "curation.log"):
        assert (extracted / relative).read_bytes() == (task / relative).read_bytes()
    assert not (extracted / "exploration-notes.txt").exists()
    assert (extracted / "tests" / "test.sh").read_bytes() == (
        task / "tests" / "test.sh"
    ).read_bytes()

    evidence.write_text('{"result": "accepted", "reviewed": true}\n')
    changed = create_task_archive(task, tmp_path / "changed.tar.gz")
    assert changed.content_hash != archive.content_hash
    assert changed.archive_digest != archive.archive_digest


@pytest.mark.parametrize("private", [".dashboard", ".release-checklist"])
@pytest.mark.parametrize("parent", ["", "data", "logs"])
def test_private_state_is_never_archived(tmp_path: Path, private: str, parent: str) -> None:
    task = tmp_path / "task"
    _task_files(task)
    state = task / parent / private
    state.mkdir(parents=True)
    secret = state / "state.json"
    secret.write_text('{"private": "first"}\n')
    # A task cannot opt private operational state back into the release.
    (task / ".gitignore").write_text(f"!{parent}/{private}/**\n")
    before = create_task_archive(task, tmp_path / "before.tar.gz")
    secret.write_text('{"private": "second"}\n')
    after = create_task_archive(task, tmp_path / "after.tar.gz")
    assert before.content_hash == after.content_hash
    assert before.archive_digest == after.archive_digest
    with tarfile.open(after.path) as archive:
        assert not any(private in Path(member.name).parts for member in archive.getmembers())


def test_evidence_symlinks_preserve_files_and_respect_exclusions(tmp_path: Path) -> None:
    task = tmp_path / "task"
    _task_files(task)
    data = task / "data"
    data.mkdir()
    (data / "verification.log").write_text("passed\n")
    (data / "latest.log").symlink_to("verification.log")
    (data / "ignored.log").symlink_to("verification.log")
    (task / ".gitignore").write_text("data/ignored.log\n")
    archive = create_task_archive(task, tmp_path / "task.tar.gz")
    extracted = tmp_path / "extracted"
    verify_task_archive(
        archive.path,
        extracted,
        expected_content_hash=archive.content_hash,
        expected_archive_digest=archive.archive_digest,
    )
    assert (extracted / "data/latest.log").is_symlink()
    assert (extracted / "data/latest.log").read_text() == "passed\n"
    assert not (extracted / "data/ignored.log").exists()


@pytest.mark.parametrize("target", ["outside", ".dashboard", ".release-checklist"])
def test_evidence_cannot_link_to_secrets(tmp_path: Path, target: str) -> None:
    task = tmp_path / "task"
    _task_files(task)
    (task / "data").mkdir()
    private = tmp_path / target if target == "outside" else task / target
    private.mkdir()
    (private / "state.json").write_text("not publishable\n")
    link = task / "data" / "linked.json"
    link.symlink_to(
        Path("../../outside/state.json")
        if target == "outside"
        else Path("..") / target / "state.json"
    )
    with pytest.raises(ValueError, match="escapes the task root|private state"):
        create_task_archive(task, tmp_path / "task.tar.gz")


def test_root_log_symlink_roundtrips(tmp_path: Path) -> None:
    task = tmp_path / "task"
    _task_files(task)
    (task / "logs").mkdir()
    (task / "logs" / "verification.log").write_text("passed\n")
    (task / "latest.log").symlink_to("logs/verification.log")
    archive = create_task_archive(task, tmp_path / "task.tar.gz")
    extracted = tmp_path / "extracted"
    verify_task_archive(
        archive.path,
        extracted,
        expected_content_hash=archive.content_hash,
        expected_archive_digest=archive.archive_digest,
    )
    assert (extracted / "latest.log").is_symlink()
    assert (extracted / "latest.log").read_text() == "passed\n"
