"""Standalone validation interpreter entry point, also refreshed in saved environments."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def source_identity(source: Path) -> dict:
    """Identify executable source, including edits not represented by Git HEAD."""
    digest = hashlib.sha256()
    for directory, dirs, files in os.walk(source):
        dirs[:] = sorted(name for name in dirs if name not in {".git", ".runtime", "__pycache__"})
        for name in sorted(files):
            if name == ".git" or name.endswith(".pyc"):
                continue
            path = Path(directory) / name
            digest.update(path.relative_to(source).as_posix().encode() + b"\0")
            digest.update(b"x" if path.stat().st_mode & 0o111 else b"-")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    commit = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=False,
    )
    return {
        "path": str(source),
        "commit": commit.stdout.strip() if commit.returncode == 0 else None,
        "sha256": digest.hexdigest(),
    }


def main() -> int:
    directory = Path(__file__).resolve().parent
    arguments = sys.argv[1:]
    variables = dict(os.environ)
    variables.update(
        PYTHONDONTWRITEBYTECODE="1",
        LITELLM_LOCAL_MODEL_COST_MAP="True",
    )
    support = str(directory / "support")
    inherited = variables.get("PYTHONPATH", "")

    if not arguments or arguments[0] != "--harness":
        # Keep ordinary Python invocations and existing worktree selection available.
        variables["PYTHONPATH"] = os.pathsep.join(
            path for path in (support, inherited, str(directory.parent)) if path
        )
        # Isolate this interpreter's imports without changing the import policy
        # of task Python commands launched by LocalEnvironment.
        os.execve(sys.executable, [sys.executable, "-P", *arguments], variables)

    if len(arguments) < 2:
        print("--harness requires a package directory containing __init__.py", file=sys.stderr)
        return 2
    try:
        source = Path(arguments[1]).expanduser().resolve(strict=True)
        if not (source / "__init__.py").is_file():
            raise ValueError(f"Harness directory must contain __init__.py: {source}")
        identity = source_identity(source)
    except (OSError, ValueError) as error:
        print(f"Cannot select harness: {error}", file=sys.stderr)
        return 2

    # A private import root binds the canonical package name to the selected
    # directory, regardless of its basename. Submodules share that package path.
    # The child starts without previously imported candidate modules.
    with tempfile.TemporaryDirectory(prefix="harness-import-") as name:
        (Path(name) / "harness").symlink_to(source, target_is_directory=True)
        variables["PYTHONPATH"] = os.pathsep.join(
            path for path in (support, name, inherited) if path
        )
        print("HARNESS_SOURCE " + json.dumps(identity), file=sys.stderr, flush=True)
        try:
            result = subprocess.run([sys.executable, "-P", *arguments[2:]], env=variables, check=False)
        except KeyboardInterrupt:
            return 130
        return result.returncode if result.returncode >= 0 else 128 - result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
