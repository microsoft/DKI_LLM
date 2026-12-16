from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import tempfile
import zipfile
from pathlib import Path

import pytest

from perfrace.run import snapshot_source
from perfrace.run.snapshot_source import (
    MAX_SOURCE_FILE_BYTES,
    collect,
    inventory,
    make_baseline,
    make_candidate,
    restore,
    workspace_paths,
)


def test_snapshot_round_trip_preserves_complete_candidate_without_git_mutation(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    project = workspace / "project"
    project.mkdir(parents=True)
    (workspace / "app").mkdir()
    (project / "main.py").write_text("initial\n")
    (project / "deleted").write_text("remove me")
    (project / "binary").write_bytes(b"\x00\xfforiginal\n")
    os.link(project / "binary", project / "hardlink")
    (project / "link").symlink_to("main.py")
    (project / "outside").symlink_to("/outside/workspace")
    (project / ".gitignore").write_text("ignored.py\nbuild/\n")
    (project / ".gitattributes").write_text("* text eol=crlf filter=untrusted\n")
    (project / "ignored.py").write_text("important source\r\n")
    scope = {"original_files": sorted(workspace_paths(workspace))}
    (project / "build").mkdir()
    (project / "build" / "output").write_text("not source")
    subprocess.run(["git", "init", "--template=", str(project)], check=True, capture_output=True)
    (project / ".git" / "config").write_text(
        "[core]\nrepositoryformatversion=0\n[credential]\nhelper=SECRET\n"
    )
    original_git_config = (project / ".git" / "config").read_bytes()
    identity = {"task_checksum": "task", "image_id": "image"}
    trial = tmp_path / "trial"
    baseline = trial / "source-baseline"
    collect(workspace, scope, tmp_path / "base-export")
    make_baseline(tmp_path / "base-export", baseline, identity)
    scope = json.loads((baseline / "manifest.json").read_text())["scope"]

    (project / "main.py").write_text("changed\r\n")
    (project / "main.py").chmod(0o751)
    (project / "deleted").unlink()
    (project / "binary").write_bytes(b"\x00\x01changed\n")
    (project / "link").unlink()
    (project / "link").symlink_to("binary")
    (workspace / "app" / "new source.py").write_text("new\n")
    (workspace / "app" / "empty").mkdir()
    collect(
        workspace,
        scope,
        tmp_path / "candidate-export",
        baseline_manifest=baseline / "manifest.json",
    )
    checkpoint = trial / "checkpoints" / "checkpoint-01"
    make_candidate(tmp_path / "candidate-export", baseline, checkpoint / "candidate", identity)
    # Subsequent agent edits do not change the recorded candidate.
    (project / "main.py").write_text("later\n")
    result = restore(checkpoint, tmp_path / "restored")
    assert result["status"] == "ok"
    restored = tmp_path / "restored"
    assert (restored / "project/main.py").read_bytes() == b"changed\r\n"
    assert (restored / "project/main.py").stat().st_mode & 0o777 == 0o751
    assert (restored / "project/binary").read_bytes() == b"\x00\x01changed\n"
    assert (restored / "project/hardlink").read_bytes() == b"\x00\x01changed\n"
    assert (restored / "project/ignored.py").read_bytes() == b"important source\r\n"
    assert (restored / "project/link").readlink() == Path("binary")
    assert (restored / "project/outside").readlink() == Path("/outside/workspace")
    assert not (restored / "project/deleted").exists()
    assert not (restored / "project/build").exists()
    assert not (restored / "project/.git").exists()
    assert (project / ".git/config").read_bytes() == original_git_config
    assert not (project / ".git/index").exists()
    assert (restored / "app/empty").is_dir()
    with pytest.raises(FileExistsError):
        restore(checkpoint, restored)


@pytest.mark.parametrize(
    "before,after", [(0o664, 0o644), (0o600, 0o644), (0o775, 0o755), (0o644, 0o444)]
)
def test_read_write_permission_changes_restore_without_exporting_file_contents(
    tmp_path: Path, before: int, after: int
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = workspace / "source"
    source.write_bytes(b"\x00unchanged contents\r\n")
    source.chmod(before)
    collect(workspace, {"original_files": ["source"]}, tmp_path / "base")
    baseline = tmp_path / "trial/source-baseline"
    make_baseline(tmp_path / "base", baseline, {})
    scope = json.loads((baseline / "manifest.json").read_text())["scope"]

    source.chmod(after)
    collect(workspace, scope, tmp_path / "delta", baseline_manifest=baseline / "manifest.json")
    with zipfile.ZipFile(tmp_path / "delta/source.zip") as archive:
        assert archive.namelist() == []
    checkpoint = baseline.parent / "checkpoints/one"
    make_candidate(tmp_path / "delta", baseline, checkpoint / "candidate", {})
    manifest = json.loads((checkpoint / "candidate/manifest.json").read_text())
    assert manifest["files"]["source"]["mode"] == after
    assert manifest["changed_entries"] == 1
    assert (checkpoint / "candidate/changes.patch").read_bytes() == b""
    restore(checkpoint, tmp_path / "restored")
    assert (tmp_path / "restored/source").read_bytes() == source.read_bytes()
    assert (tmp_path / "restored/source").stat().st_mode & 0o777 == after


def test_permission_only_changes_do_not_hide_content_or_executable_changes(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    for name in ("permission", "content", "executable"):
        path = workspace / name
        path.write_text("initial\n")
        path.chmod(0o664)
    collect(workspace, {"original_files": sorted(workspace_paths(workspace))}, tmp_path / "base")
    baseline = tmp_path / "trial/source-baseline"
    make_baseline(tmp_path / "base", baseline, {})
    scope = json.loads((baseline / "manifest.json").read_text())["scope"]

    (workspace / "permission").chmod(0o644)
    (workspace / "content").write_text("updated\n")
    (workspace / "content").chmod(0o600)
    (workspace / "executable").chmod(0o755)
    collect(workspace, scope, tmp_path / "delta", baseline_manifest=baseline / "manifest.json")
    with zipfile.ZipFile(tmp_path / "delta/source.zip") as archive:
        assert set(archive.namelist()) == {"content", "executable"}
    checkpoint = baseline.parent / "checkpoints/one"
    make_candidate(tmp_path / "delta", baseline, checkpoint / "candidate", {})
    patch = (checkpoint / "candidate/changes.patch").read_bytes()
    assert b"content" in patch
    assert b"executable" in patch
    assert b"permission" not in patch
    manifest = json.loads((checkpoint / "candidate/manifest.json").read_text())
    assert manifest["changed_entries"] == 3
    restore(checkpoint, tmp_path / "restored")
    assert inventory(tmp_path / "restored") == inventory(workspace)


def test_empty_patch_and_deleted_root_are_recoverable(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "a").write_text("source")
    scope = {"original_files": ["a"]}
    identity = {}
    collect(workspace, scope, tmp_path / "export")
    trial = tmp_path / "trial"
    make_baseline(tmp_path / "export", trial / "source-baseline", identity)
    scope = json.loads((trial / "source-baseline/manifest.json").read_text())["scope"]
    checkpoint = trial / "checkpoints" / "one"
    collect(
        workspace,
        scope,
        tmp_path / "unchanged",
        baseline_manifest=trial / "source-baseline/manifest.json",
    )
    make_candidate(
        tmp_path / "unchanged", trial / "source-baseline", checkpoint / "candidate", identity
    )
    assert (checkpoint / "candidate/changes.patch").read_bytes() == b""
    restore(checkpoint, tmp_path / "same")
    assert (tmp_path / "same/a").read_text() == "source"
    (workspace / "a").unlink()
    collect(
        workspace,
        scope,
        tmp_path / "deleted",
        baseline_manifest=trial / "source-baseline/manifest.json",
    )
    second = trial / "checkpoints" / "two"
    make_candidate(tmp_path / "deleted", trial / "source-baseline", second / "candidate", identity)
    restore(second, tmp_path / "empty")
    assert inventory(tmp_path / "empty") == {}
    (second / "candidate/changes.patch").write_text("corrupt")
    with pytest.raises(ValueError, match="checksum"):
        restore(second, tmp_path / "corrupted")
    assert not (tmp_path / "corrupted").exists()


def test_workspace_scope_preserves_package_files_and_freezes_nested_ignore_rules(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    project = workspace / "project"
    project.mkdir(parents=True)
    (workspace / ".gitignore").write_text("*.tmp\nbuild/\n")
    (project / ".gitignore").write_text("*.log\n!keep.log\n")
    (project / "original.tmp").write_text("packaged source")
    scope = {"original_files": sorted(workspace_paths(workspace))}
    (project / "ignored.tmp").write_text("generated")
    (project / "ignored.log").write_text("generated")
    (project / "keep.log").write_text("included")
    (project / "build").mkdir()
    (project / "build/artifact").write_text("generated")
    collect(workspace, scope, tmp_path / "base")
    trial = tmp_path / "trial"
    make_baseline(tmp_path / "base", trial / "source-baseline", {})
    scope = json.loads((trial / "source-baseline/manifest.json").read_text())["scope"]
    (workspace / ".gitignore").write_text("*\n")
    (project / ".gitignore").unlink()
    (project / "original.tmp").write_text("candidate source")
    (project / "new.tmp").write_text("still ignored")
    (project / "new.py").write_text("new source")
    (workspace / "outside").symlink_to(tmp_path, target_is_directory=True)
    collect(
        workspace,
        scope,
        tmp_path / "candidate",
        baseline_manifest=trial / "source-baseline/manifest.json",
    )
    checkpoint = trial / "checkpoints/one"
    make_candidate(tmp_path / "candidate", trial / "source-baseline", checkpoint / "candidate", {})
    restore(checkpoint, tmp_path / "restored")
    restored = tmp_path / "restored"
    assert (restored / "project/original.tmp").read_text() == "candidate source"
    assert (restored / "project/new.py").exists()
    assert (restored / "project/keep.log").exists()
    assert (restored / "outside").is_symlink()
    for name in ("ignored.tmp", "ignored.log", "new.tmp", "build"):
        assert not (restored / "project" / name).exists()


def test_shared_template_and_nested_rules_exclude_generated_files(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    template = Path(__file__).parents[3] / "perfrace/curate/skill/workspace.gitignore"
    (workspace / ".gitignore").write_bytes(template.read_bytes())
    for directory, rule in (("project", "generated/\n"), ("app", "scratch/\n")):
        (workspace / directory).mkdir()
        (workspace / directory / ".gitignore").write_text(rule)
        (workspace / directory / "source.py").write_text("packaged source")
    (workspace / "workload").mkdir()
    (workspace / "workload/input.txt").write_text("packaged input")
    scope = {"original_files": sorted(workspace_paths(workspace))}
    generated = (
        "build/output.o",
        ".build/output",
        "app/dist/index.html",
        "project/target/lib.rlib",
        ".runner-target/replay",
        "app/node_modules/pkg/index.js",
        "project/.venv/lib/module.py",
        "app/__pycache__/main.pyc",
        "app/.cache/item",
        "project/generated/output",
        "app/scratch/temp",
    )
    for name in generated:
        path = workspace / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("generated")
    (workspace / "app/new.py").write_text("new source")

    collect(workspace, scope, tmp_path / "export")

    with zipfile.ZipFile(tmp_path / "export/source.zip") as archive:
        saved = set(archive.namelist())
    assert {"project/source.py", "app/source.py", "app/new.py", "workload/input.txt"} <= saved
    assert not saved.intersection(generated)


def test_checkpoints_reuse_root_workload_without_accessing_its_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    workload = workspace / "workload"
    workload.mkdir(parents=True)
    (workload / "input").write_bytes(b"fixed input\x00\xff")
    (workload / "input").chmod(0o444)
    (workload / "link").symlink_to("input")
    with (workload / "large.bin").open("wb") as stream:
        stream.truncate(MAX_SOURCE_FILE_BYTES + 1)
    subprocess.run(["git", "init", "--template=", str(workload)], check=True, capture_output=True)
    mutable = ["main.py", "project/workload/source", "workload-cache/source"]
    for name in mutable:
        path = workspace / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("initial")
    collect(workspace, {"original_files": sorted(workspace_paths(workspace))}, tmp_path / "base")
    baseline = tmp_path / "trial/source-baseline"
    make_baseline(tmp_path / "base", baseline, {})
    base = json.loads((baseline / "manifest.json").read_text())
    assert base["repositories"]
    frozen = {
        name: entry
        for name, entry in base["files"].items()
        if name == "workload" or name.startswith("workload/")
    }

    original_scandir, original_open, original_lstat = os.scandir, Path.open, Path.lstat
    original_git = snapshot_source.git

    def check_path(path):
        if not isinstance(path, int):
            assert not Path(path).is_relative_to(workload), f"Accessed immutable workload: {path}"

    def guarded_scandir(path):
        check_path(path)
        return original_scandir(path)

    def guarded_open(path, *args, **kwargs):
        check_path(path)
        return original_open(path, *args, **kwargs)

    def guarded_lstat(path, *args, **kwargs):
        check_path(path)
        return original_lstat(path, *args, **kwargs)

    def guarded_git(path, *args, **kwargs):
        check_path(path)
        return original_git(path, *args, **kwargs)

    for index in range(2):
        for name in mutable:
            (workspace / name).write_text(f"candidate {index}")
        export = tmp_path / f"delta-{index}"
        with monkeypatch.context() as patch:
            patch.setattr(os, "scandir", guarded_scandir)
            patch.setattr(Path, "open", guarded_open)
            patch.setattr(Path, "lstat", guarded_lstat)
            patch.setattr(snapshot_source, "git", guarded_git)
            collect(workspace, base["scope"], export, baseline_manifest=baseline / "manifest.json")
        metadata = json.loads((export / "metadata.json").read_text())
        assert {name: metadata["files"][name] for name in frozen} == frozen
        assert metadata["oversized_files"] == base["oversized_files"]
        assert metadata["repositories"] == base["repositories"]
        with zipfile.ZipFile(export / "source.zip") as archive:
            assert not any(name.startswith("workload/") for name in archive.namelist())
        checkpoint = baseline.parent / "checkpoints" / str(index)
        make_candidate(export, baseline, checkpoint / "candidate", {})
        restored = tmp_path / f"restored-{index}"
        restore(checkpoint, restored)
        assert inventory(restored) == metadata["files"]
        assert (restored / "workload/input").read_bytes() == b"fixed input\x00\xff"
        assert (restored / "workload/input").stat().st_mode & 0o777 == 0o444
        assert (restored / "workload/link").readlink() == Path("input")
        assert not (restored / "workload/large.bin").exists()
        for name in mutable:
            assert (restored / name).read_text() == f"candidate {index}"


def test_missing_packaged_workspace_file_rejects_baseline_mapping(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    with pytest.raises(ValueError, match="absent at runtime"):
        collect(workspace, {"original_files": ["project/source.py"]}, tmp_path / "export")


def test_file_size_limit_skips_packaged_and_added_files_without_reading_contents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / ".gitignore").write_text("*.tmp\n")
    sizes = {
        "below.bin": MAX_SOURCE_FILE_BYTES - 1,
        "at-limit.bin": MAX_SOURCE_FILE_BYTES,
        "packaged.tmp": MAX_SOURCE_FILE_BYTES + 1,
        "workload/input.bin": MAX_SOURCE_FILE_BYTES + 2,
    }
    for name, size in sizes.items():
        path = workspace / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as stream:
            stream.truncate(size)
    os.link(workspace / "packaged.tmp", workspace / "alias.bin")
    (workspace / "link").symlink_to("packaged.tmp")
    scope = {"original_files": sorted(workspace_paths(workspace))}
    for name in ("added.bin", "ignored.tmp"):
        with (workspace / name).open("wb") as stream:
            stream.truncate(MAX_SOURCE_FILE_BYTES + 1)

    oversized = {
        "packaged.tmp": MAX_SOURCE_FILE_BYTES + 1,
        "workload/input.bin": MAX_SOURCE_FILE_BYTES + 2,
        "alias.bin": MAX_SOURCE_FILE_BYTES + 1,
        "added.bin": MAX_SOURCE_FILE_BYTES + 1,
    }
    unreadable = {workspace / name for name in [*oversized, "ignored.tmp"]}
    original_open = Path.open

    def guarded_open(path: Path, *args, **kwargs):
        assert path not in unreadable, f"Oversized file contents were opened: {path}"
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    collect(workspace, scope, tmp_path / "base")
    baseline = tmp_path / "trial/source-baseline"
    make_baseline(tmp_path / "base", baseline, {})
    base = json.loads((baseline / "manifest.json").read_text())
    assert base["oversized_files"] == oversized
    assert base["files"]["below.bin"]["size"] == MAX_SOURCE_FILE_BYTES - 1
    assert base["files"]["at-limit.bin"]["size"] == MAX_SOURCE_FILE_BYTES
    assert not set(oversized).intersection(base["files"])
    with zipfile.ZipFile(baseline / "source.zip") as archive:
        assert not set(oversized).intersection(archive.namelist())

    collect(
        workspace, base["scope"], tmp_path / "delta", baseline_manifest=baseline / "manifest.json"
    )
    checkpoint = baseline.parent / "checkpoints/one"
    make_candidate(tmp_path / "delta", baseline, checkpoint / "candidate", {})
    candidate = json.loads((checkpoint / "candidate/manifest.json").read_text())
    assert candidate["oversized_files"] == oversized
    assert (checkpoint / "candidate/changes.patch").read_bytes() == b""
    restored = tmp_path / "restored"
    restore(checkpoint, restored)
    assert (restored / "at-limit.bin").stat().st_size == MAX_SOURCE_FILE_BYTES
    assert not any((restored / name).exists() for name in oversized)
    assert (restored / "link").is_symlink()
    assert (restored / "link").readlink() == Path("packaged.tmp")
    assert all(path.stat().st_size > MAX_SOURCE_FILE_BYTES for path in unreadable)


def test_files_crossing_size_limit_restore_independently_of_previous_checkpoints(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "growing").write_text("initial")
    with (workspace / "shrinking").open("wb") as stream:
        stream.truncate(MAX_SOURCE_FILE_BYTES + 1)
    collect(workspace, {"original_files": ["growing", "shrinking"]}, tmp_path / "base")
    baseline = tmp_path / "trial/source-baseline"
    make_baseline(tmp_path / "base", baseline, {})
    scope = json.loads((baseline / "manifest.json").read_text())["scope"]

    with (workspace / "growing").open("wb") as stream:
        stream.truncate(MAX_SOURCE_FILE_BYTES + 1)
    (workspace / "shrinking").write_text("now included")
    collect(workspace, scope, tmp_path / "delta-one", baseline_manifest=baseline / "manifest.json")
    first = baseline.parent / "checkpoints/one"
    make_candidate(tmp_path / "delta-one", baseline, first / "candidate", {})
    manifest = json.loads((first / "candidate/manifest.json").read_text())
    assert manifest["oversized_files"] == {"growing": MAX_SOURCE_FILE_BYTES + 1}
    restore(first, tmp_path / "restored-one")
    assert not (tmp_path / "restored-one/growing").exists()
    assert (tmp_path / "restored-one/shrinking").read_text() == "now included"

    (workspace / "growing").write_text("included again")
    (workspace / "shrinking").unlink()
    collect(workspace, scope, tmp_path / "delta-two", baseline_manifest=baseline / "manifest.json")
    second = baseline.parent / "checkpoints/two"
    make_candidate(tmp_path / "delta-two", baseline, second / "candidate", {})
    assert json.loads((second / "candidate/manifest.json").read_text())["oversized_files"] == {}
    shutil.rmtree(first)
    restore(second, tmp_path / "restored-two")
    assert (tmp_path / "restored-two/growing").read_text() == "included again"
    assert not (tmp_path / "restored-two/shrinking").exists()


def test_oversized_ignore_file_is_neither_read_as_rules_nor_archived(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    ignore = workspace / ".gitignore"
    with ignore.open("wb") as stream:
        stream.write(b"*.tmp\n")
        stream.truncate(MAX_SOURCE_FILE_BYTES + 1)
    (workspace / "added.tmp").write_text("included without oversized ignore rules")
    original_open = Path.open

    def guarded_open(path: Path, *args, **kwargs):
        assert path != ignore, "Oversized ignore rules were read"
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    collect(workspace, {"original_files": [".gitignore"]}, tmp_path / "export")
    baseline = tmp_path / "baseline"
    make_baseline(tmp_path / "export", baseline, {})
    manifest = json.loads((baseline / "manifest.json").read_text())
    assert manifest["oversized_files"] == {".gitignore": MAX_SOURCE_FILE_BYTES + 1}
    assert manifest["scope"]["ignore_files"] == {}
    assert set(manifest["files"]) == {"added.tmp"}


def test_committed_and_untracked_changes_are_both_saved(tmp_path: Path) -> None:
    from perfrace.run.snapshot_source import git, git_env

    workspace = tmp_path / "workspace"
    app = workspace / "app"
    app.mkdir(parents=True)
    (app / "code").write_text("initial")
    git(app, "init", "--template=", ".")
    env = {
        **git_env(),
        "GIT_AUTHOR_NAME": "Test",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.invalid",
        "GIT_COMMITTER_EMAIL": "test@example.invalid",
    }
    git(app, "add", ".", env=env)
    git(app, "commit", "-m", "initial", env=env)
    scope = {"original_files": sorted(workspace_paths(workspace))}
    collect(workspace, scope, tmp_path / "base")
    trial = tmp_path / "trial"
    make_baseline(tmp_path / "base", trial / "source-baseline", {})
    scope = json.loads((trial / "source-baseline/manifest.json").read_text())["scope"]
    (app / "code").write_text("committed optimization")
    git(app, "commit", "-am", "candidate", env=env)
    (app / "new").write_text("untracked source")
    head = git(app, "rev-parse", "HEAD").decode().strip()
    index_before = (app / ".git/index").read_bytes()
    collect(
        workspace,
        scope,
        tmp_path / "candidate",
        baseline_manifest=trial / "source-baseline/manifest.json",
    )
    assert (app / ".git/index").read_bytes() == index_before
    checkpoint = trial / "checkpoints/one"
    make_candidate(tmp_path / "candidate", trial / "source-baseline", checkpoint / "candidate", {})
    metadata = json.loads((checkpoint / "candidate/manifest.json").read_text())
    assert metadata["repositories"][0]["head"] == head
    assert metadata["repositories"][0]["dirty"] is True
    restore(checkpoint, tmp_path / "restored")
    assert (tmp_path / "restored/app/code").read_text() == "committed optimization"
    assert (tmp_path / "restored/app/new").read_text() == "untracked source"


@pytest.mark.parametrize(
    "before,after",
    [
        ("empty-directory", "file"),
        ("file", "directory"),
        ("directory", "file"),
        ("symlink", "file"),
        ("file", "symlink"),
        ("symlink", "directory"),
        ("directory", "symlink"),
    ],
)
def test_patch_restores_file_type_changes(tmp_path: Path, before: str, after: str) -> None:
    workspace = tmp_path / "workspace"
    (workspace / "app").mkdir(parents=True)
    (workspace / "app/target").write_text("target bytes")
    node = workspace / "app/node"

    def create(kind: str) -> None:
        if kind == "file":
            node.write_text("file bytes")
        elif kind == "symlink":
            node.symlink_to("target")
        else:
            node.mkdir()
            if kind == "directory":
                (node / "child").write_text("child bytes")

    create(before)
    scope = {"original_files": sorted(workspace_paths(workspace))}
    collect(workspace, scope, tmp_path / "base")
    trial = tmp_path / "trial"
    make_baseline(tmp_path / "base", trial / "source-baseline", {})
    scope = json.loads((trial / "source-baseline/manifest.json").read_text())["scope"]
    if before in ("directory", "empty-directory"):
        shutil.rmtree(node)
    else:
        node.unlink()
    create(after)
    collect(
        workspace,
        scope,
        tmp_path / "candidate",
        baseline_manifest=trial / "source-baseline/manifest.json",
    )
    checkpoint = trial / "checkpoints/one"
    make_candidate(tmp_path / "candidate", trial / "source-baseline", checkpoint / "candidate", {})
    restore(checkpoint, tmp_path / "restored")
    assert inventory(tmp_path / "restored") == inventory(workspace)


@pytest.mark.parametrize("inside_repository", [False, True])
def test_patch_preserves_unusual_paths_and_compact_contents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inside_repository: bool
) -> None:
    if inside_repository:
        subprocess.run(
            ["git", "init", "--template=", str(tmp_path)], check=True, capture_output=True
        )
        (tmp_path / ".git/info").mkdir(exist_ok=True)
        (tmp_path / ".git/info/attributes").write_text("* text eol=lf diff\n")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    names = [
        "space name",
        "tab\tname",
        "newline\nname",
        'quote"name',
        "back\\slash",
        "汉字",
        "é",
        "%FF",
        "percent%/name%2F",
        os.fsdecode(b"\xff"),
        os.fsdecode(b"\x82"),
        os.fsdecode(b"raw-\xff/leaf-\xfe"),
        "-option",
        "a/prefix",
        "b/prefix",
        "dev/null",
    ]
    for name in names:
        path = workspace / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"original\r\n")
    (workspace / ".gitattributes").write_text("* text eol=crlf diff\n")
    (workspace / os.fsdecode(b"link-\xff")).symlink_to(os.fsdecode(b"\xff"))
    (workspace / "deleted\nfile").write_text("gone")
    scope = {"original_files": sorted(workspace_paths(workspace))}
    collect(workspace, scope, tmp_path / "base")
    baseline = tmp_path / "trial/source-baseline"
    make_baseline(tmp_path / "base", baseline, {})
    scope = json.loads((baseline / "manifest.json").read_text())["scope"]

    for name in names:
        (workspace / name).write_bytes(b"changed\r\n")
    (workspace / "deleted\nfile").unlink()
    (workspace / "new\tfile").write_bytes(b"\x00\xffnew binary\n")
    large_text = b"new source line\n" * 65536
    (workspace / "large-added.txt").write_bytes(large_text)
    collect(
        workspace,
        scope,
        tmp_path / "candidate",
        baseline_manifest=baseline / "manifest.json",
    )
    checkpoint = baseline.parent / "checkpoints/one"
    make_candidate(tmp_path / "candidate", baseline, checkpoint / "candidate", {})
    assert (checkpoint / "candidate/changes.patch").stat().st_size < len(large_text) // 10
    restore(checkpoint, tmp_path / "restored")
    assert inventory(tmp_path / "restored") == inventory(workspace)


def test_failed_diff_does_not_publish_a_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "source").write_text("initial")
    scope = {"original_files": ["source"]}
    collect(workspace, scope, tmp_path / "base")
    baseline = tmp_path / "trial/source-baseline"
    make_baseline(tmp_path / "base", baseline, {})
    (workspace / "source").write_text("candidate")
    scope = json.loads((baseline / "manifest.json").read_text())["scope"]
    collect(
        workspace,
        scope,
        tmp_path / "candidate",
        baseline_manifest=baseline / "manifest.json",
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda args, **kwargs: subprocess.CompletedProcess(args, 128, b"partial patch", b"error"),
    )
    destination = baseline.parent / "checkpoints/one/candidate"
    with pytest.raises(RuntimeError, match="exit 128"):
        make_candidate(tmp_path / "candidate", baseline, destination, {})
    assert not (destination / "manifest.json").exists()
    assert not (destination / "changes.patch").exists()


def test_delta_export_preserves_unchanged_files_and_filters_new_tree(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / ".gitignore").write_text("*.tmp\n")
    (workspace / "input.bin").write_bytes(b"unchanged workload" * 1000)
    (workspace / "code").write_text("initial")
    (workspace / "removed/child").mkdir(parents=True)
    (workspace / "removed/child/file").write_text("deleted subtree")
    collect(workspace, {"original_files": sorted(workspace_paths(workspace))}, tmp_path / "base")
    baseline = tmp_path / "trial/source-baseline"
    make_baseline(tmp_path / "base", baseline, {})
    scope = json.loads((baseline / "manifest.json").read_text())["scope"]
    (workspace / "code").write_text("candidate")
    shutil.rmtree(workspace / "removed")
    (workspace / "new/nested").mkdir(parents=True)
    (workspace / "new/nested/keep").write_text("new source")
    (workspace / "new/nested/build.tmp").write_text("generated")
    collect(
        workspace,
        scope,
        tmp_path / "delta",
        baseline_manifest=baseline / "manifest.json",
    )
    with zipfile.ZipFile(tmp_path / "delta/source.zip") as archive:
        assert set(archive.namelist()) == {"code", "new/", "new/nested/", "new/nested/keep"}
    checkpoint = baseline.parent / "checkpoints/one"
    make_candidate(tmp_path / "delta", baseline, checkpoint / "candidate", {})
    restore(checkpoint, tmp_path / "restored")
    assert (tmp_path / "restored/input.bin").read_bytes() == (workspace / "input.bin").read_bytes()
    assert not (tmp_path / "restored/removed").exists()
    assert (tmp_path / "restored/new/nested/keep").read_text() == "new source"
    assert not (tmp_path / "restored/new/nested/build.tmp").exists()
    # A later checkpoint compares independently against the shared baseline.
    (workspace / "code").write_text("initial")
    collect(
        workspace,
        scope,
        tmp_path / "reverted",
        baseline_manifest=baseline / "manifest.json",
    )
    second = baseline.parent / "checkpoints/two"
    make_candidate(tmp_path / "reverted", baseline, second / "candidate", {})
    shutil.rmtree(checkpoint)
    restore(second, tmp_path / "restored-two")
    assert (tmp_path / "restored-two/code").read_text() == "initial"


def test_new_repository_and_external_symlink_are_not_traversed(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "code").write_text("initial")
    collect(workspace, {"original_files": ["code"]}, tmp_path / "base")
    baseline = tmp_path / "baseline"
    make_baseline(tmp_path / "base", baseline, {})
    scope = json.loads((baseline / "manifest.json").read_text())["scope"]
    (workspace / "link").symlink_to(tmp_path, target_is_directory=True)
    (tmp_path / "outside").write_text("outside the workspace")
    (workspace / "new/repo").mkdir(parents=True)
    subprocess.run(
        ["git", "init", "--template=", str(workspace / "new/repo")],
        check=True,
        capture_output=True,
    )
    (workspace / "new/repo/code").write_text("new repo source")
    collect(
        workspace,
        scope,
        tmp_path / "delta",
        baseline_manifest=baseline / "manifest.json",
    )
    metadata = json.loads((tmp_path / "delta/metadata.json").read_text())
    assert "link" in metadata["files"]
    assert "link/outside" not in metadata["files"]
    assert metadata["repositories"] == [{"path": "new/repo", "status": "unavailable"}]
    assert not any(".git" in Path(name).parts for name in metadata["files"])


def test_delta_payload_corruption_does_not_publish_candidate(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "source").write_text("initial")
    collect(workspace, {"original_files": ["source"]}, tmp_path / "base")
    baseline = tmp_path / "baseline"
    make_baseline(tmp_path / "base", baseline, {})
    scope = json.loads((baseline / "manifest.json").read_text())["scope"]
    (workspace / "source").write_text("candidate")
    collect(
        workspace,
        scope,
        tmp_path / "delta",
        baseline_manifest=baseline / "manifest.json",
    )
    # Replace only the payload; its manifest still describes the captured image.
    (workspace / "source").write_text("corrupted")
    with zipfile.ZipFile(tmp_path / "delta/source.zip", "w") as archive:
        archive.write(workspace / "source", arcname="source")
    with pytest.raises(ValueError, match="payload differs"):
        make_candidate(tmp_path / "delta", baseline, tmp_path / "candidate", {})
    assert not (tmp_path / "candidate/manifest.json").exists()


@pytest.mark.parametrize("corrupted_file", ["source", "unused"])
def test_candidate_checks_used_baseline_files_and_restore_checks_entire_archive(
    tmp_path: Path, corrupted_file: str
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "source").write_text("initial")
    (workspace / "unused").write_text("unchanged")
    collect(workspace, {"original_files": sorted(workspace_paths(workspace))}, tmp_path / "base")
    baseline = tmp_path / "trial/source-baseline"
    make_baseline(tmp_path / "base", baseline, {})
    scope = json.loads((baseline / "manifest.json").read_text())["scope"]
    (workspace / "source").write_text("candidate")
    collect(workspace, scope, tmp_path / "delta", baseline_manifest=baseline / "manifest.json")

    # Give the replacement payload a valid ZIP CRC; the source hashes remain unchanged.
    archive_path = baseline / "source.zip"
    with zipfile.ZipFile(archive_path) as archive:
        contents = [(member, archive.read(member)) for member in archive.infolist()]
    with zipfile.ZipFile(archive_path, "w") as archive:
        for member, payload in contents:
            archive.writestr(
                member, b"corrupted" if member.filename == corrupted_file else payload
            )

    checkpoint = baseline.parent / "checkpoints/one"
    if corrupted_file == "source":
        with pytest.raises(ValueError, match="payload differs"):
            make_candidate(tmp_path / "delta", baseline, checkpoint / "candidate", {})
        assert not (checkpoint / "candidate/manifest.json").exists()
    else:
        make_candidate(tmp_path / "delta", baseline, checkpoint / "candidate", {})
        manifest = json.loads((checkpoint / "candidate/manifest.json").read_text())
        assert manifest["status"] == "ok"
        with pytest.raises(ValueError, match="Baseline archive checksum mismatch"):
            restore(checkpoint, tmp_path / "restored")
        assert not (tmp_path / "restored").exists()


def test_repository_metadata_does_not_follow_replaced_parent(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    (workspace / "app/repo/.git").mkdir(parents=True)
    (workspace / "app/repo/code").write_text("initial source")
    collect(workspace, {"original_files": sorted(workspace_paths(workspace))}, tmp_path / "base")
    baseline = tmp_path / "baseline"
    make_baseline(tmp_path / "base", baseline, {})
    scope = json.loads((baseline / "manifest.json").read_text())["scope"]
    outside = tmp_path / "outside"
    (outside / "repo/.git").mkdir(parents=True)
    shutil.rmtree(workspace / "app")
    (workspace / "app").symlink_to(outside, target_is_directory=True)
    collect(
        workspace,
        scope,
        tmp_path / "delta",
        baseline_manifest=baseline / "manifest.json",
    )
    metadata = json.loads((tmp_path / "delta/metadata.json").read_text())
    assert metadata["files"] == {"app": {"type": "symlink", "target": str(outside)}}
    assert metadata["repositories"] == []


def test_content_changes_with_preserved_size_and_mtime_are_saved(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    path = workspace / "source"
    path.write_bytes(b"before")
    original_stat = path.stat()
    collect(workspace, {"original_files": ["source"]}, tmp_path / "base")
    baseline = tmp_path / "trial/source-baseline"
    make_baseline(tmp_path / "base", baseline, {})
    scope = json.loads((baseline / "manifest.json").read_text())["scope"]

    path.write_bytes(b"AFTER!")
    os.utime(path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    assert path.stat().st_size == original_stat.st_size
    assert path.stat().st_mtime_ns == original_stat.st_mtime_ns
    collect(workspace, scope, tmp_path / "delta", baseline_manifest=baseline / "manifest.json")
    checkpoint = baseline.parent / "checkpoints/one"
    make_candidate(tmp_path / "delta", baseline, checkpoint / "candidate", {})
    restore(checkpoint, tmp_path / "restored")
    assert (tmp_path / "restored/source").read_bytes() == b"AFTER!"


def test_changed_hardlink_restores_when_its_target_is_unchanged(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    target = workspace / "a-target"
    target.write_bytes(b"shared content")
    (workspace / "m-padding").write_bytes(b"unrelated" * 10000)
    alias = workspace / "z-alias"
    os.link(target, alias)
    collect(workspace, {"original_files": sorted(workspace_paths(workspace))}, tmp_path / "base")
    baseline = tmp_path / "trial/source-baseline"
    make_baseline(tmp_path / "base", baseline, {})
    with zipfile.ZipFile(baseline / "source.zip") as archive:
        assert archive.read("z-alias") == archive.read("a-target") == target.read_bytes()
    scope = json.loads((baseline / "manifest.json").read_text())["scope"]

    alias.unlink()
    alias.write_bytes(target.read_bytes())
    alias.chmod(0o755)
    collect(workspace, scope, tmp_path / "delta", baseline_manifest=baseline / "manifest.json")
    checkpoint = baseline.parent / "checkpoints/one"
    make_candidate(tmp_path / "delta", baseline, checkpoint / "candidate", {})
    restore(checkpoint, tmp_path / "restored")
    assert inventory(tmp_path / "restored") == inventory(workspace)


@pytest.mark.parametrize(
    "wrong_type,message",
    [(False, "Required files are absent"), (True, "not a regular file")],
)
def test_incomplete_delta_archive_does_not_publish_candidate(
    tmp_path: Path, wrong_type: bool, message: str
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "source").write_text("initial")
    collect(workspace, {"original_files": ["source"]}, tmp_path / "base")
    baseline = tmp_path / "baseline"
    make_baseline(tmp_path / "base", baseline, {})
    scope = json.loads((baseline / "manifest.json").read_text())["scope"]
    (workspace / "source").write_text("candidate")
    collect(workspace, scope, tmp_path / "delta", baseline_manifest=baseline / "manifest.json")
    with zipfile.ZipFile(tmp_path / "delta/source.zip", "w") as archive:
        if wrong_type:
            member = zipfile.ZipInfo("source")
            member.create_system = 3
            member.external_attr = (stat.S_IFLNK | 0o777) << 16
            archive.writestr(member, b"absent")
    with pytest.raises(ValueError, match=message):
        make_candidate(tmp_path / "delta", baseline, tmp_path / "candidate", {})
    assert not (tmp_path / "candidate/manifest.json").exists()


@pytest.mark.parametrize("marker", ["directory", "gitfile", "symlink"])
def test_root_and_nested_repositories_are_discovered_without_archiving_git(
    tmp_path: Path, marker: str
) -> None:
    workspace = tmp_path / "workspace"
    nested = workspace / "!nested"
    nested.mkdir(parents=True)
    (workspace / "source").write_text("root source")
    (nested / "source").write_text("nested source")
    subprocess.run(["git", "init", "--template=", str(workspace)], check=True, capture_output=True)
    arguments = ["git", "init", "--template="]
    if marker != "directory":
        arguments.append(f"--separate-git-dir={tmp_path / 'git-data'}")
    subprocess.run([*arguments, str(nested)], check=True, capture_output=True)
    if marker == "symlink":
        (nested / ".git").unlink()
        (nested / ".git").symlink_to(tmp_path / "git-data", target_is_directory=True)
    (workspace / "dangling").mkdir()
    (workspace / "dangling/.git").symlink_to(tmp_path / "missing")

    collect(
        workspace,
        {"original_files": ["source", "!nested", "!nested/source"]},
        tmp_path / "export",
    )

    metadata = json.loads((tmp_path / "export/metadata.json").read_text())
    assert [entry["path"] for entry in metadata["repositories"]] == [".", "!nested"]
    assert not any(".git" in Path(name).parts for name in metadata["files"])
    assert metadata["files"]["!nested/source"]["type"] == "file"


def test_directory_ignore_rules_do_not_treat_symlinks_as_directories(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "source").write_text("source")
    (workspace / ".gitignore").write_text("build/\ncache/\n")
    collect(workspace, {"original_files": ["source", ".gitignore"]}, tmp_path / "base")
    baseline = tmp_path / "trial/source-baseline"
    make_baseline(tmp_path / "base", baseline, {})
    scope = json.loads((baseline / "manifest.json").read_text())["scope"]
    (workspace / "build").mkdir()
    (workspace / "build/output").write_text("generated")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "source").write_text("outside source")
    (workspace / "cache").symlink_to(outside, target_is_directory=True)

    collect(workspace, scope, tmp_path / "delta", baseline_manifest=baseline / "manifest.json")
    checkpoint = baseline.parent / "checkpoints/one"
    make_candidate(tmp_path / "delta", baseline, checkpoint / "candidate", {})
    restore(checkpoint, tmp_path / "restored")

    metadata = json.loads((checkpoint / "candidate/manifest.json").read_text())
    assert metadata["files"]["cache"] == {"type": "symlink", "target": str(outside)}
    assert "cache/source" not in metadata["files"]
    assert "build" not in metadata["files"]
    assert (tmp_path / "restored/cache").is_symlink()


def test_delta_rejects_a_baseline_manifest_with_different_bytes(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "source").write_text("initial")
    collect(workspace, {"original_files": ["source"]}, tmp_path / "base")
    baseline = tmp_path / "baseline"
    make_baseline(tmp_path / "base", baseline, {})
    manifest = baseline / "manifest.json"
    scope = json.loads(manifest.read_text())["scope"]
    (workspace / "source").write_text("candidate")
    collect(workspace, scope, tmp_path / "delta", baseline_manifest=manifest)
    # The binding covers the exact saved bytes, including JSON whitespace.
    manifest.write_bytes(manifest.read_bytes() + b"\n")

    with pytest.raises(ValueError, match="different baseline"):
        make_candidate(tmp_path / "delta", baseline, tmp_path / "candidate", {})

    assert not (tmp_path / "candidate/manifest.json").exists()


def test_packaged_files_keep_missing_ignored_ancestors_and_restore_shared_parents(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    directory = workspace / "hidden/parent/child"
    directory.mkdir(parents=True)
    (workspace / ".gitignore").write_text("hidden/\n")
    (directory / "a").write_text("initial a")
    (directory / "b").write_text("initial b")
    (directory / "generated").write_text("ignored")
    (workspace / "hidden").chmod(0o751)
    (workspace / "hidden/parent").chmod(0o750)
    scope = {
        "original_files": [
            ".gitignore",
            "hidden/parent/child",
            "hidden/parent/child/a",
            "hidden/parent/child/b",
        ]
    }
    collect(workspace, scope, tmp_path / "base")
    baseline = tmp_path / "trial/source-baseline"
    make_baseline(tmp_path / "base", baseline, {})
    base = json.loads((baseline / "manifest.json").read_text())
    assert set(base["files"]) == set(scope["original_files"]) | {"hidden", "hidden/parent"}

    (directory / "a").write_text("changed a")
    (directory / "b").write_text("changed b")
    directory.chmod(0o711)
    collect(
        workspace, base["scope"], tmp_path / "delta", baseline_manifest=baseline / "manifest.json"
    )
    checkpoint = baseline.parent / "checkpoints/one"
    make_candidate(tmp_path / "delta", baseline, checkpoint / "candidate", {})
    restored = tmp_path / "restored"
    restore(checkpoint, restored)

    assert (restored / "hidden/parent/child/a").read_text() == "changed a"
    assert (restored / "hidden/parent/child/b").read_text() == "changed b"
    assert (restored / "hidden").stat().st_mode & 0o777 == 0o751
    assert (restored / "hidden/parent").stat().st_mode & 0o777 == 0o750
    assert (restored / "hidden/parent/child").stat().st_mode & 0o777 == 0o711
    assert not (restored / "hidden/parent/child/generated").exists()
