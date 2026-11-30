"""Portable source archives and independent patches; only the standard library is required.

The collector also runs inside a disposable container from the evaluated image.
Diffs compare temporary source trees without creating Git objects or modifying the
agent's workspace. Manifests describe source contents, not Git tracking choices.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
import tempfile
import zipfile
from collections.abc import Iterator
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import quote_from_bytes, unquote_to_bytes

MAX_SOURCE_FILE_BYTES = 10 * 1024 * 1024


def digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def write_json(path: Path, value: Any) -> None:
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    pending.replace(path)


def safe_relative(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if not value or path.is_absolute() or ".." in path.parts or "\x00" in value:
        raise ValueError(f"Expected a path within the workspace: {value!r}")
    if ".git" in path.parts:
        raise ValueError("Git internals cannot be source paths")
    return path


def git_env() -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_OPTIONAL_LOCKS="0")
    return env


def git(cwd: Path, *args: str, env: dict[str, str] | None = None) -> bytes:
    result = subprocess.run(
        ["git", "-c", "core.fsmonitor=false", "-c", f"safe.directory={cwd}", *args],
        cwd=cwd,
        env=env or git_env(),
        capture_output=True,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(f"git {args[0]} failed (exit {result.returncode})")
    return result.stdout


def inventory(root: Path) -> dict[str, dict[str, Any]]:
    entries: dict[str, dict[str, Any]] = {}

    def visit(path: Path) -> None:
        info = path.lstat()
        name = path.relative_to(root).as_posix()
        if stat.S_ISLNK(info.st_mode):
            entries[name] = {"type": "symlink", "target": os.readlink(path)}
        elif stat.S_ISDIR(info.st_mode):
            if name != ".":
                entries[name] = {"type": "directory", "mode": stat.S_IMODE(info.st_mode)}
            for child in sorted(path.iterdir()):
                visit(child)
        elif stat.S_ISREG(info.st_mode):
            entries[name] = {
                "type": "file",
                "mode": stat.S_IMODE(info.st_mode),
                "size": info.st_size,
                "sha256": digest(path),
            }
        else:
            raise ValueError(f"Unsupported source file type: {name}")

    visit(root)
    return entries


def _workspace_entries(
    root: Path, *, skip_workload: bool = False
) -> Iterator[tuple[str, os.DirEntry[str]]]:
    """Visit entries once, exposing .git markers without traversing Git internals."""
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Workspace must be a directory: {root}")

    def visit(directory: str | Path, prefix: str = "") -> Iterator[tuple[str, os.DirEntry[str]]]:
        with os.scandir(directory) as iterator:
            children = sorted(iterator, key=lambda entry: entry.name)
        for child in children:
            name = prefix + child.name
            if skip_workload and name == "workload":
                continue
            yield name, child
            if child.name != ".git" and child.is_dir(follow_symlinks=False):
                yield from visit(child.path, name + "/")

    yield from visit(root)


def workspace_paths(root: Path) -> dict[str, Path]:
    """List one workspace tree without Git internals or following symlinks."""
    return {
        name: Path(entry.path) for name, entry in _workspace_entries(root) if entry.name != ".git"
    }


def _ignored_paths(
    entries: dict[str, Path], rules: dict[str, str], directories: set[str]
) -> set[str]:
    """Apply frozen nested .gitignore rules using Git's own matching semantics."""
    with tempfile.TemporaryDirectory(prefix="perfrace-ignore-") as temporary:
        root = Path(temporary)
        git(root, "init", "--template=", ".")
        for name, contents in rules.items():
            relative = safe_relative(name)
            if relative.name != ".gitignore":
                raise ValueError("Ignore rules must come from .gitignore files")
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(contents, errors="surrogateescape")
        names = [name + ("/" if name in directories else "") for name in entries]
        result = subprocess.run(
            [
                "git",
                "-c",
                f"core.excludesFile={os.devnull}",
                "check-ignore",
                "--no-index",
                "-z",
                "--stdin",
            ],
            cwd=root,
            env=git_env(),
            input=("\0".join(names) + "\0").encode(errors="surrogateescape") if names else b"",
            capture_output=True,
            check=False,
        )
        if result.returncode not in (0, 1):
            raise RuntimeError("Unable to apply workspace ignore rules")
        return {
            name.rstrip("/")
            for name in result.stdout.decode(errors="surrogateescape").split("\0")
            if name
        }


class HashingReader:
    """Hash precisely the bytes consumed by the archive writer or file copy."""

    def __init__(self, stream: Any) -> None:
        self.stream = stream
        self.sha256 = hashlib.sha256()
        self.bytes_read = 0

    def read(self, size: int = -1) -> bytes:
        data = self.stream.read(size)
        self.sha256.update(data)
        self.bytes_read += len(data)
        return data


def _archive_name(name: str) -> str:
    """Use reversible ASCII ZIP paths, including for non-UTF-8 filesystem names."""
    return quote_from_bytes(os.fsencode(name), safe="/")


def pack_sources(
    paths: dict[str, Path], selected: set[str], destination: Path
) -> dict[str, dict[str, Any]]:
    """Write independently compressed files and Unix metadata to an indexed ZIP."""
    files: dict[str, dict[str, Any]] = {}
    with zipfile.ZipFile(
        destination, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1
    ) as archive:
        for name in sorted(selected):
            path = paths[name]
            info = path.lstat()
            mode = stat.S_IMODE(info.st_mode)
            archive_name = _archive_name(name)
            if stat.S_ISREG(info.st_mode):
                with path.open("rb") as stream:
                    reader = HashingReader(stream)
                    with archive.open(
                        archive_name, "w", force_zip64=info.st_size >= zipfile.ZIP64_LIMIT
                    ) as target:
                        shutil.copyfileobj(reader, target, 1024 * 1024)
                if reader.bytes_read != info.st_size:
                    raise ValueError("Source archive payload length mismatch")
                entry = {
                    "type": "file",
                    "mode": mode,
                    "size": reader.bytes_read,
                    "sha256": reader.sha256.hexdigest(),
                }
            elif stat.S_ISLNK(info.st_mode):
                link = os.readlink(path)
                archive.writestr(archive_name, os.fsencode(link), compress_type=zipfile.ZIP_STORED)
                entry = {"type": "symlink", "target": link}
            elif stat.S_ISDIR(info.st_mode):
                archive_name += "/"
                archive.writestr(archive_name, b"", compress_type=zipfile.ZIP_STORED)
                entry = {"type": "directory", "mode": mode}
            else:
                raise ValueError("Unsupported source file type")
            member = archive.getinfo(archive_name)
            member.create_system = 3
            member.external_attr = info.st_mode << 16
            if entry["type"] == "directory":
                member.external_attr |= 0x10
            files[name] = entry
    return files


def inventory_selected(
    paths: dict[str, Path], selected_stats: dict[str, os.stat_result]
) -> dict[str, dict[str, Any]]:
    """Hash selected paths using the attributes already read during size filtering."""
    files: dict[str, dict[str, Any]] = {}
    for name in sorted(selected_stats):
        path = paths[name]
        info = selected_stats[name]
        if stat.S_ISLNK(info.st_mode):
            entry = {"type": "symlink", "target": os.readlink(path)}
        elif stat.S_ISDIR(info.st_mode):
            entry = {"type": "directory", "mode": stat.S_IMODE(info.st_mode)}
        elif stat.S_ISREG(info.st_mode):
            entry = {
                "type": "file",
                "mode": stat.S_IMODE(info.st_mode),
                "size": info.st_size,
                "sha256": digest(path),
            }
        else:
            raise ValueError("Unsupported source file type")
        files[name] = entry
    return files


def _include_parents(paths: set[str]) -> None:
    """Add missing parent directories to a set of workspace-relative paths."""
    for name in list(paths):
        parent = name.rpartition("/")[0]
        while parent and parent not in paths:
            paths.add(parent)
            parent = parent.rpartition("/")[0]


def _needs_patch(previous: dict[str, Any] | None, current: dict[str, Any] | None) -> bool:
    """Read/write-only permission changes are restored from the full manifest."""
    if previous == current:
        return False
    if previous is None or current is None:
        return True
    if previous["type"] == current["type"] == "file":
        return (
            previous["sha256"] != current["sha256"]
            or previous["size"] != current["size"]
            or (previous["mode"] & ~0o666) != (current["mode"] & ~0o666)
        )
    return True


def _is_workload_path(name: str) -> bool:
    return name == "workload" or name.startswith("workload/")


def collect(
    workspace: Path,
    scope: dict[str, Any],
    output: Path,
    *,
    baseline_manifest: Path | None = None,
) -> None:
    """Capture mutable source and reuse the baseline's immutable root workload."""
    output.mkdir(parents=True, exist_ok=False)
    base = None
    baseline_sha256 = None
    if baseline_manifest is not None:
        baseline_bytes = baseline_manifest.read_bytes()
        base = json.loads(baseline_bytes)
        if base["status"] != "ok" or base["scope"] != scope:
            raise ValueError("Delta export requires the baseline's frozen scope")
        baseline_sha256 = hashlib.sha256(baseline_bytes).hexdigest()
    entries: dict[str, Path] = {}
    directories: set[str] = set()
    repository_paths: dict[str, Path] = {}
    for name, item in _workspace_entries(workspace, skip_workload=base is not None):
        path = Path(item.path)
        if item.name == ".git":
            if path.exists():
                repository_paths[str(PurePosixPath(name).parent)] = path.parent
        else:
            entries[name] = path
            if item.is_dir(follow_symlinks=False):
                directories.add(name)
    original = set(scope["original_files"])
    rules = scope.get("ignore_files")
    if rules is None:
        # At baseline creation, establish the package-to-runtime mapping before
        # freezing runtime ignore rules. Setup may have changed file contents.
        missing = original - entries.keys()
        if missing:
            raise ValueError(
                f"Packaged workspace files are absent at runtime: {sorted(missing)[:5]}"
            )
        rules = {
            name: path.read_text(errors="surrogateescape")
            for name, path in entries.items()
            if path.name == ".gitignore"
            and path.is_file()
            and not path.is_symlink()
            and path.stat().st_size <= MAX_SOURCE_FILE_BYTES
        }
    additions = {name: path for name, path in entries.items() if name not in original}
    ignored = _ignored_paths(additions, rules, directories) if additions else set()
    selected = entries.keys() - ignored
    oversized_files: dict[str, int] = {}
    selected_stats: dict[str, os.stat_result] = {}
    for name in selected:
        info = entries[name].lstat()
        if stat.S_ISREG(info.st_mode) and info.st_size > MAX_SOURCE_FILE_BYTES:
            oversized_files[name] = info.st_size
        else:
            selected_stats[name] = info
    selected.difference_update(oversized_files)
    _include_parents(selected)
    for name in selected - selected_stats.keys():
        selected_stats[name] = entries[name].lstat()

    repositories: list[dict[str, Any]] = []
    for name in sorted(repository_paths, key=lambda name: PurePosixPath(name).parts):
        path = repository_paths[name]
        entry: dict[str, Any] = {"path": name}
        try:
            entry["head"] = git(path, "rev-parse", "--verify", "HEAD").decode().strip()
            entry["dirty"] = bool(git(path, "status", "--porcelain", "--untracked-files=normal"))
            try:
                entry["reference"] = git(path, "symbolic-ref", "-q", "HEAD").decode().strip()
            except RuntimeError:
                entry["reference"] = None
        except RuntimeError:
            entry["status"] = "unavailable"
        repositories.append(entry)
    if base is None:
        files = pack_sources(entries, selected, output / "source.zip")
    else:
        files = inventory_selected(entries, selected_stats)
        changed = {name for name in files if _needs_patch(base["files"].get(name), files[name])}
        _include_parents(changed)
        packed = pack_sources(entries, changed, output / "source.zip")
        if any(entry != files[name] for name, entry in packed.items()):
            raise ValueError("Source changed between inventory and packing")
        # Workload is immutable task input, including its modes, links and repositories.
        files.update(
            {name: entry for name, entry in base["files"].items() if _is_workload_path(name)}
        )
        oversized_files.update(
            {
                name: size
                for name, size in base["oversized_files"].items()
                if _is_workload_path(name)
            }
        )
        repositories.extend(
            entry for entry in base["repositories"] if _is_workload_path(entry["path"])
        )
        repositories.sort(key=lambda entry: PurePosixPath(entry["path"]).parts)
    write_json(
        output / "metadata.json",
        {
            "repositories": repositories,
            "scope": {"original_files": sorted(original), "ignore_files": rules},
            "files": files,
            "oversized_files": oversized_files,
            "baseline_sha256": baseline_sha256,
        },
    )


def unpack(archive_path: Path, destination: Path) -> None:
    """Restore ZIP file contents and Unix modes without traversing symlinks."""
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            relative = safe_relative(os.fsdecode(unquote_to_bytes(member.filename)))
            path = destination / relative
            if relative == PurePosixPath("."):
                continue
            if not path.parent.resolve().is_relative_to(destination.resolve()):
                raise ValueError("Archive member traverses a symlink")
            if path.is_symlink():
                raise ValueError("Duplicate archive symlink")
            path.parent.mkdir(parents=True, exist_ok=True)
            mode = member.external_attr >> 16
            if member.is_dir():
                path.mkdir(exist_ok=True)
            elif stat.S_ISLNK(mode):
                path.symlink_to(os.fsdecode(archive.read(member)))
            elif stat.S_IFMT(mode) in (0, stat.S_IFREG):
                with archive.open(member) as stream, path.open("xb") as target:
                    shutil.copyfileobj(stream, target, 1024 * 1024)
                path.chmod(stat.S_IMODE(mode))
            else:
                raise ValueError("Unsupported archive member")
        # Directory modes are applied last so read-only source directories are usable.
        for member in reversed(archive.infolist()):
            if member.is_dir() and member.filename != "./":
                relative = safe_relative(os.fsdecode(unquote_to_bytes(member.filename)))
                (destination / relative).chmod(stat.S_IMODE(member.external_attr >> 16))


def make_baseline(export: Path, destination: Path, identity: dict[str, Any]) -> None:
    metadata = json.loads((export / "metadata.json").read_text())
    if metadata["baseline_sha256"] is not None:
        raise ValueError("A baseline requires a complete source export")
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="perfrace-source-") as temporary:
        tree = Path(temporary) / "tree"
        unpack(export / "source.zip", tree)
        entries = inventory(tree)
    if entries != metadata["files"]:
        raise ValueError("Baseline archive differs from the exported manifest")
    shutil.copyfile(export / "source.zip", destination / "source.zip")
    manifest = {
        **identity,
        "scope": metadata["scope"],
        "status": "ok",
        "files": entries,
        "oversized_files": metadata["oversized_files"],
        "archive_sha256": digest(destination / "source.zip"),
        "source_bytes": sum(entry.get("size", 0) for entry in entries.values()),
        "archive_bytes": (destination / "source.zip").stat().st_size,
        "repositories": metadata["repositories"],
    }
    write_json(destination / "manifest.json", manifest)


def materialize_changes(
    archive_path: Path,
    destination: Path,
    entries: dict[str, dict[str, Any]],
    changed: set[str],
) -> None:
    """Look up changed payloads in the ZIP directory and decompress only those files."""
    destination.mkdir()
    required: list[str] = []
    for name in sorted(changed & entries.keys()):
        entry = entries[name]
        if entry["type"] == "directory":
            continue  # Directory metadata is restored from the complete manifest.
        path = destination / safe_relative(name)
        if not path.parent.resolve().is_relative_to(destination.resolve()):
            raise ValueError("Manifest path traverses a symlink")
        path.parent.mkdir(parents=True, exist_ok=True)
        if entry["type"] == "symlink":
            path.symlink_to(entry["target"])
        else:
            required.append(name)
    if not required:
        return

    with zipfile.ZipFile(archive_path) as archive:
        for name in required:
            try:
                member = archive.getinfo(_archive_name(name))
            except KeyError as exc:
                raise ValueError("Required files are absent from the source archive") from exc
            if member.is_dir() or stat.S_IFMT(member.external_attr >> 16) not in (0, stat.S_IFREG):
                raise ValueError("Required archive entry is not a regular file")
            with archive.open(member) as stream, (destination / name).open("xb") as target:
                reader = HashingReader(stream)
                shutil.copyfileobj(reader, target, 1024 * 1024)
            if (
                reader.sha256.hexdigest() != entries[name]["sha256"]
                or reader.bytes_read != entries[name]["size"]
            ):
                raise ValueError("Archive payload differs from the exported manifest")
            (destination / name).chmod(entries[name]["mode"])


def make_candidate(
    export: Path, baseline: Path, destination: Path, identity: dict[str, Any]
) -> None:
    baseline_bytes = (baseline / "manifest.json").read_bytes()
    baseline_sha256 = hashlib.sha256(baseline_bytes).hexdigest()
    baseline_manifest = json.loads(baseline_bytes)
    if baseline_manifest.get("status") != "ok":
        raise ValueError("Initial source snapshot is unavailable")
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="perfrace-diff-") as temporary:
        root = Path(temporary)
        # With --no-prefix, these names produce paths accepted by git apply.
        original, candidate = root / "a", root / "b"
        metadata = json.loads((export / "metadata.json").read_text())
        if metadata["baseline_sha256"] != baseline_sha256:
            raise ValueError("Delta export belongs to a different baseline")
        entries = metadata["files"]
        previous = baseline_manifest["files"]
        changed_paths = {
            name
            for name in previous.keys() | entries.keys()
            if previous.get(name) != entries.get(name)
        }
        patch_paths = {
            name for name in changed_paths if _needs_patch(previous.get(name), entries.get(name))
        }
        materialize_changes(baseline / "source.zip", original, previous, patch_paths)
        materialize_changes(export / "source.zip", candidate, entries, patch_paths)
        # Preserve raw bytes and compact binary patches, including for large text files.
        attributes = root / "attributes"
        attributes.write_text("* -text -filter -ident -diff\n")
        result = subprocess.run(
            [
                "git",
                "-c",
                f"core.attributesFile={attributes}",
                "diff",
                "--no-index",
                "--no-prefix",
                "--binary",
                "--full-index",
                "--no-ext-diff",
                "--no-textconv",
                "--no-renames",
                "--",
                original.name,
                candidate.name,
            ],
            cwd=root,
            env={
                **git_env(),
                # Keep parent repositories and their attributes out of the comparison.
                "GIT_CEILING_DIRECTORIES": str(root.parent.resolve()),
                "GIT_ATTR_NOSYSTEM": "1",
            },
            capture_output=True,
            check=False,
        )
        # No-index returns 1 for a successful comparison that found differences.
        if result.returncode not in (0, 1):
            raise RuntimeError(f"git diff --no-index failed (exit {result.returncode})")
        patch = result.stdout
    pending = destination / "changes.patch.tmp"
    pending.write_bytes(patch)
    pending.replace(destination / "changes.patch")
    write_json(
        destination / "manifest.json",
        {
            **identity,
            "status": "ok",
            "files": entries,
            "oversized_files": metadata["oversized_files"],
            "baseline_sha256": baseline_sha256,
            "patch_sha256": hashlib.sha256(patch).hexdigest(),
            "patch_bytes": len(patch),
            "changed_entries": len(changed_paths),
            "source_bytes": sum(entry.get("size", 0) for entry in entries.values()),
            "repositories": metadata["repositories"],
        },
    )


def restore(checkpoint: Path, output: Path) -> dict[str, Any]:
    candidate = checkpoint / "candidate"
    baseline = checkpoint.parent.parent / "source-baseline"
    manifest = json.loads((candidate / "manifest.json").read_text())
    base = json.loads((baseline / "manifest.json").read_text())
    if manifest.get("status") != "ok" or base.get("status") != "ok":
        raise ValueError("Snapshot is not recoverable")
    if digest(baseline / "manifest.json") != manifest["baseline_sha256"]:
        raise ValueError("Wrong baseline manifest")
    if digest(baseline / "source.zip") != base["archive_sha256"]:
        raise ValueError("Baseline archive checksum mismatch")
    patch = candidate / "changes.patch"
    if digest(patch) != manifest["patch_sha256"]:
        raise ValueError("Candidate patch checksum mismatch")
    output.mkdir(parents=True, exist_ok=False)
    try:
        unpack(baseline / "source.zip", output)
        directories = []
        for name, entry in _workspace_entries(output):
            if entry.is_dir(follow_symlinks=False):
                mode = stat.S_IMODE(entry.stat(follow_symlinks=False).st_mode)
                (output / name).chmod(mode | 0o700)
                directories.append(name)
        expected = manifest["files"]
        # Git does not track empty directories. Remove obsolete empty ones before
        # applying a patch that may replace them with files or symlinks.
        for name in reversed(directories):
            if expected.get(name, {}).get("type") != "directory":
                try:
                    (output / name).rmdir()
                except OSError:
                    pass  # Tracked children are removed by the patch below.
        if patch.stat().st_size:
            with tempfile.TemporaryDirectory(prefix="perfrace-restore-") as temporary:
                repository = Path(temporary) / "git"
                git(Path(temporary), "init", "--bare", "--template=", str(repository))
                (repository / "info").mkdir(exist_ok=True)
                # Source attributes must not convert the archived bytes during apply.
                (repository / "info" / "attributes").write_text("* -text -filter -ident -diff\n")
                env = {
                    **git_env(),
                    "GIT_DIR": str(repository),
                    "GIT_WORK_TREE": str(output.resolve()),
                }
                git(
                    output,
                    "apply",
                    "--binary",
                    "--whitespace=nowarn",
                    str(patch.resolve()),
                    env=env,
                )
        directories = [
            name
            for name, entry in _workspace_entries(output)
            if entry.is_dir(follow_symlinks=False)
        ]
        for name in reversed(directories):
            if name not in expected:
                (output / name).rmdir()
        for name, entry in sorted(expected.items()):
            path = output / safe_relative(name)
            if not path.parent.resolve().is_relative_to(output.resolve()):
                raise ValueError("Manifest path traverses a symlink")
            if entry["type"] == "directory":
                path.mkdir(parents=True, exist_ok=True)
            if "mode" in entry and entry["type"] != "directory":
                path.chmod(entry["mode"], follow_symlinks=False)
        for name, entry in sorted(expected.items(), reverse=True):
            if entry["type"] == "directory":
                (output / name).chmod(entry["mode"])
        if inventory(output) != expected:
            raise ValueError("Restored source differs from the candidate manifest")
    except BaseException:
        shutil.rmtree(output)
        raise
    return {"status": "ok", "output": str(output), "entries": len(expected)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["collect", "baseline", "candidate"])
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.operation == "collect":
        collect(
            Path(config["workspace"]),
            config["scope"],
            Path(config["output"]),
            baseline_manifest=Path(config["baseline_manifest"])
            if config.get("baseline_manifest")
            else None,
        )
    elif args.operation == "baseline":
        make_baseline(Path(config["export"]), Path(config["destination"]), config["identity"])
    else:
        make_candidate(
            Path(config["export"]),
            Path(config["baseline"]),
            Path(config["destination"]),
            config["identity"],
        )


if __name__ == "__main__":
    main()
