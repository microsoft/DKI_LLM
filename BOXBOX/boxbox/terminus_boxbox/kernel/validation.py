"""Provision the reviewer's Python checks beside the editable harness."""

from __future__ import annotations

import asyncio
import hashlib
import importlib.metadata
import importlib.util
import json
import shlex
import shutil
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

if TYPE_CHECKING:
    from harbor.environments.base import BaseEnvironment


VALIDATION_DIR = "/opt/boxbox/validation"
VALIDATION_PYTHON = f"{VALIDATION_DIR}/python"


def dependency_versions() -> dict[str, str]:
    """Pin the installed runtime's dependency closure, including requested extras."""
    pending = [Requirement(name) for name in ("harbor", "litellm", "tenacity")]
    requested: dict[str, set[str]] = {}
    versions: dict[str, str] = {}
    markers = default_environment()
    while pending:
        requirement = pending.pop()
        name = canonicalize_name(requirement.name)
        distribution = importlib.metadata.distribution(name)
        if requirement.specifier and not requirement.specifier.contains(distribution.version):
            raise RuntimeError(f"Installed {name}=={distribution.version} violates {requirement}")
        extras = set(requirement.extras) | {""}
        if name in requested and extras <= requested[name]:
            continue
        requested.setdefault(name, set()).update(extras)
        versions[name] = distribution.version
        for value in distribution.requires or []:
            dependency = Requirement(value)
            if dependency.marker is None or any(
                dependency.marker.evaluate({**markers, "extra": extra})
                for extra in requested[name]
            ):
                pending.append(dependency)
    return dict(sorted(versions.items()))


def prepare_sources(destination: Path) -> dict:
    """Snapshot pins and local framework sources without copying an installed harness."""
    destination.mkdir(parents=True, exist_ok=False)
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("Reviewer validation setup requires uv on the runner host")
    shutil.copy2(uv, destination / "uv")
    versions = dependency_versions()
    (destination / "requirements.txt").write_text(
        "".join(f"{name}=={version}\n" for name, version in versions.items() if name != "harbor")
    )
    support = destination / "support"
    harbor = importlib.util.find_spec("harbor")
    if harbor is None or not harbor.submodule_search_locations:
        raise RuntimeError("Cannot locate the runner's Harbor source")
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".git")
    shutil.copytree(Path(harbor.submodule_search_locations[0]), support / "harbor", ignore=ignore)
    # Preserve Harbor's distribution identity while using the actual local source,
    # including repository patches rather than the similarly versioned PyPI wheel.
    metadata_dir = support / f"harbor-{versions['harbor']}.dist-info"
    metadata_dir.mkdir()
    metadata = importlib.metadata.distribution("harbor").read_text("METADATA")
    if metadata is None:
        raise RuntimeError("Cannot locate the runner's Harbor metadata")
    (metadata_dir / "METADATA").write_text(metadata)
    shutil.copytree(
        Path(__file__).parent,
        support / "boxbox/terminus_boxbox/kernel",
        ignore=ignore,
    )
    # Some dependencies append the working directory to sys.path. A regular
    # support package takes precedence over the candidate's top-level boxbox.py;
    # a namespace package would yield to that unrelated module during discovery.
    (support / "boxbox/__init__.py").write_text('"""Fixed validation support package."""\n')
    manifest = {
        "python": ".".join(map(str, sys.version_info[:3])),
        "dependencies": versions,
        "support_sha256": {
            str(path.relative_to(support)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(support.rglob("*")) if path.is_file()
        },
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    write_launcher(destination / "python")
    return manifest


def write_launcher(destination: Path) -> None:
    """Select experiment worktrees while keeping framework imports isolated."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Keep selection code in the launcher so replay can refresh it independently
    # of the captured dependencies and framework support package.
    destination.write_text(
        f"#!{VALIDATION_DIR}/venv/bin/python\n"
        + Path(__file__).with_name("validation_python.py").read_text(encoding="utf-8")
    )
    destination.chmod(0o755)


async def refresh_launcher(environment: BaseEnvironment, *, logs: Path) -> None:
    """Refresh interpreter selection without reinstalling captured dependencies."""
    launcher = logs / "validation-python"
    write_launcher(launcher)
    await environment.upload_file(source_path=launcher, target_path=VALIDATION_PYTHON)
    result = await environment.exec(
        f"chown 0:0 {shlex.quote(VALIDATION_PYTHON)} && "
        f"chmod 755 {shlex.quote(VALIDATION_PYTHON)}",
        user="root", timeout_sec=30,
    )
    if result.return_code:
        raise RuntimeError(
            result.stdout or result.stderr or "Failed to refresh validation launcher"
        )


async def setup(environment: BaseEnvironment, *, logs: Path) -> None:
    """Install isolated dependencies and fail setup if candidate imports do not work."""
    sources = logs / "validation-environment"
    manifest = await asyncio.to_thread(prepare_sources, sources)
    created = await environment.exec(
        f"mkdir -p {shlex.quote(VALIDATION_DIR)}", user="root", timeout_sec=30
    )
    if created.return_code:
        raise RuntimeError("Cannot create reviewer validation environment")
    await environment.upload_dir(source_dir=sources, target_dir=VALIDATION_DIR)
    uv = shlex.quote(f"{VALIDATION_DIR}/uv")
    venv = shlex.quote(f"{VALIDATION_DIR}/venv")
    command = (
        "set -e\n"
        "umask 022\n"
        f"export UV_PYTHON_INSTALL_DIR={shlex.quote(VALIDATION_DIR + '/interpreters')}\n"
        f"export UV_CACHE_DIR={shlex.quote(VALIDATION_DIR + '/cache')}\n"
        f"chmod 755 {uv} {shlex.quote(VALIDATION_PYTHON)}\n"
        f"{uv} venv --no-config --no-project --managed-python "
        f"--python {shlex.quote(manifest['python'])} {venv}\n"
        f"{uv} pip install --no-config --no-deps --python {venv}/bin/python "
        f"-r {shlex.quote(VALIDATION_DIR + '/requirements.txt')}\n"
        f"chown -R 0:0 {shlex.quote(VALIDATION_DIR)}\n"
        f"chmod -R go-w,a+rX {shlex.quote(VALIDATION_DIR)}\n"
    )
    installed = await environment.exec(command, user="root", timeout_sec=600)
    (sources / "install.log").write_text((installed.stdout or "") + (installed.stderr or ""))
    if installed.return_code:
        raise RuntimeError(
            "Reviewer dependency installation failed; see validation-environment/install.log"
        )
    harness_dir = Path(VALIDATION_DIR).parent / "harness"
    check = (
        f"{shlex.quote(VALIDATION_PYTHON)} - <<'PY'\n"
        "import importlib.metadata, json, sys\n"
        "from pathlib import Path\n"
        "from harness import Terminus\n"
        "from harness.boxbox import TerminusBoxBox\n"
        "import harness.boxbox\n"
        f"manifest = json.loads(Path({VALIDATION_DIR + '/manifest.json'!r}).read_text())\n"
        "assert '.'.join(map(str, sys.version_info[:3])) == manifest['python']\n"
        "for name, version in manifest['dependencies'].items():\n"
        "    assert importlib.metadata.version(name) == version, name\n"
        "assert Path(harness.boxbox.__file__).resolve() == "
        f"Path({str(harness_dir / 'boxbox.py')!r})\n"
        "assert issubclass(TerminusBoxBox, Terminus)\n"
        "print('Reviewer candidate imports and runtime dependency versions verified')\n"
        "PY\n"
    )
    checked = await environment.exec(
        check, cwd=str(harness_dir), user=environment.default_user, timeout_sec=120
    )
    (sources / "check.log").write_text((checked.stdout or "") + (checked.stderr or ""))
    if checked.return_code:
        raise RuntimeError(
            "Reviewer candidate import check failed; see validation-environment/check.log"
        )
