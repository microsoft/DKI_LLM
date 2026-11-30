"""File collection and content hashing for task packages.

File selection for complete task releases, including task-owned evidence.
"""

import hashlib
from pathlib import Path

import pathspec
from harbor.models.task.paths import TaskPaths

DEFAULT_IGNORES = [
    "__pycache__/",
    "*.pyc",
    ".DS_Store",
    "*.swp",
    "*.swo",
    "*~",
]

PACKAGE_DIRECTORIES = ("environment", "tests", "solution", "steps", "data", "logs")
PRIVATE_DIRECTORIES = frozenset({".dashboard", ".release-checklist"})


class TaskPackager:
    """Collects task files and computes content hashes."""

    @staticmethod
    def is_private_path(relative: Path) -> bool:
        """Operational state and benchmark review files are never task payloads."""
        return bool(PRIVATE_DIRECTORIES.intersection(relative.parts))

    @staticmethod
    def filter_files(task_dir: Path, files: list[Path]) -> list[Path]:
        """Apply task-local exclusions without allowing private state back in."""
        ignore_file = task_dir / ".gitignore"
        patterns = (
            ignore_file.read_text().splitlines() if ignore_file.exists() else DEFAULT_IGNORES
        )
        spec = pathspec.PathSpec.from_lines("gitignore", patterns)
        return [
            path
            for path in files
            if not TaskPackager.is_private_path(path.relative_to(task_dir))
            and not spec.match_file(path.relative_to(task_dir).as_posix())
        ]

    @staticmethod
    def collect_files(task_dir: Path) -> list[Path]:
        """Collect publishable files from a task directory."""
        task_dir = task_dir.resolve()
        paths = TaskPaths(task_dir)

        files: list[Path] = []

        # Single files
        for single in (
            paths.config_path,
            paths.instruction_path,
            paths.readme_path,
            task_dir / "report.md",
        ):
            if single.exists():
                files.append(single)

        # Evidence is archived alongside the runtime files, not copied into the
        # image or mounted as verifier inputs by the release process.
        for name in PACKAGE_DIRECTORIES:
            directory = task_dir / name
            if directory.exists():
                for p in directory.rglob("*"):
                    if p.is_file():
                        files.append(p)

        files.extend(path for path in task_dir.glob("*.log") if path.is_file())
        files = TaskPackager.filter_files(task_dir, files)

        files.sort(key=lambda p: p.relative_to(task_dir).as_posix())
        return files

    @staticmethod
    def compute_file_hash(file_path: Path) -> str:
        """Compute SHA-256 digest for a single file."""
        digest = hashlib.sha256()
        with file_path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def compute_content_hash(task_dir: Path) -> tuple[str, list[Path]]:
        """Collect files and compute SHA-256 content hash for a task directory.

        Returns (content_hash, files).
        """
        task_dir = task_dir.resolve()
        files = TaskPackager.collect_files(task_dir)
        outer = hashlib.sha256()
        for f in files:
            rel = f.relative_to(task_dir).as_posix()
            file_hash = TaskPackager.compute_file_hash(f)
            outer.update(f"{rel}\0{file_hash}\n".encode())
        return outer.hexdigest(), files
