"""Publish a complete PerfRace instance release."""

from __future__ import annotations

import fcntl
import json
import os
import re
import stat
import subprocess
import tempfile
import tomllib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import toml

from perfrace.curate.lint import lint_instance_format, lint_task_toml
from perfrace.curate.report import (
    INSTANCE_ID_PATTERN,
    ReportState,
    read_report,
    read_text,
    update_report_metadata,
    write_text,
)
from perfrace.release.archive import (
    TaskArchive,
    create_task_archive,
    extract_task_archive,
    verify_task_archive,
)
from perfrace.release.catalog import CATALOG_VERSION, ReleaseCatalog
from perfrace.release.oci import ARTIFACT_TYPE, OrasClient
from perfrace.release.records import ReleaseRecord

_IMMUTABLE_IMAGE = re.compile(
    r"^(?P<repository>ghcr\.io/[a-z0-9_.-]+/[a-z0-9_./-]+)"
    r"@(?P<digest>sha256:[0-9a-f]{64})$"
)
_PUSH_DIGEST = re.compile(r"\bdigest:\s*(sha256:[0-9a-f]{64})\b")
_AGENT_SETUP_PROBE = r"""
set -eu
bash --version >/dev/null
git --version >/dev/null
python3 --version >/dev/null
python3 -c 'import ssl; assert ssl.create_default_context().get_ca_certs()'
tmux -V >/dev/null
session="perfrace-release-probe-$$"
tmux new-session -d -e PERFRACE_RELEASE_PROBE=ok -s "$session" sleep 30
test "$(tmux show-environment -t "$session" PERFRACE_RELEASE_PROBE)" \
    = "PERFRACE_RELEASE_PROBE=ok"
tmux kill-session -t "$session"
"""


def utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class ImageRelease:
    reference: str
    repository: str
    manifest_digest: str
    local_image_id: str | None
    size_bytes: int | None


class InstanceValidationError(ValueError):
    """A deterministic instance defect that prevents publication."""


class DockerPublisher:
    """Publish and verify one single-platform image."""

    @staticmethod
    def _run(arguments: list[str]) -> subprocess.CompletedProcess[str]:
        result = subprocess.run(arguments, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip()
            raise RuntimeError(f"Docker command failed: {detail}")
        return result

    def inspect_local(self, local_image: str) -> tuple[str, int]:
        output = self._run(
            [
                "docker",
                "image",
                "inspect",
                local_image,
                "--format",
                "{{.Id}}\t{{.Size}}",
            ]
        ).stdout.strip()
        try:
            image_id, raw_size = output.split("\t", 1)
            return image_id, int(raw_size)
        except ValueError as exc:
            raise RuntimeError("could not parse local Docker image metadata") from exc

    def publish(self, local_image_id: str, repository: str, tag: str) -> ImageRelease:
        inspected_id, size_bytes = self.inspect_local(local_image_id)
        if inspected_id != local_image_id:
            raise RuntimeError("local image identity changed before publication")
        tagged = f"{repository}:{tag}"
        self._run(["docker", "tag", local_image_id, tagged])
        pushed = self._run(["docker", "push", tagged])
        matches = _PUSH_DIGEST.findall(f"{pushed.stdout}\n{pushed.stderr}")
        if not matches:
            raise RuntimeError("docker push did not report a manifest digest")
        manifest_digest = matches[-1]
        reference = f"{repository}@{manifest_digest}"
        manifest = json.loads(
            self._run(["docker", "buildx", "imagetools", "inspect", reference, "--raw"]).stdout
        )
        config = manifest.get("config")
        remote_image_id = config.get("digest") if isinstance(config, dict) else None
        if remote_image_id != local_image_id:
            raise RuntimeError(
                f"published image config {remote_image_id} does not match {local_image_id}"
            )
        return ImageRelease(
            reference=reference,
            repository=repository,
            manifest_digest=manifest_digest,
            local_image_id=local_image_id,
            size_bytes=size_bytes,
        )

    def build(self, context: Path) -> str:
        """Build the frozen environment context and return its immutable local ID."""
        with tempfile.TemporaryDirectory(prefix="perfrace-image-") as temporary:
            iidfile = Path(temporary) / "image-id"
            self._run(["docker", "build", "--iidfile", str(iidfile), str(context)])
            image_id = iidfile.read_text().strip()
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
            raise RuntimeError("docker build did not produce a valid image ID")
        return image_id

    def verify_agent_setup(self, reference: str) -> None:
        """Require the standard candidate-agent tools in the image's default user."""
        self._run(
            [
                "docker",
                "run",
                "--rm",
                "--network",
                "none",
                "--entrypoint",
                "/bin/sh",
                reference,
                "-c",
                _AGENT_SETUP_PROBE,
            ]
        )


def _read_report(instance_dir: Path) -> ReportState:
    try:
        report = read_report(instance_dir / "report.md")
    except (OSError, TypeError, ValueError) as exc:
        raise InstanceValidationError(str(exc)) from exc
    if report is None:
        raise InstanceValidationError("report.md is required")
    return report


def _task_metadata(instance_dir: Path) -> tuple[str, str | None]:
    try:
        data = tomllib.loads(read_text(instance_dir / "task.toml"))
    except (OSError, UnicodeError, tomllib.TOMLDecodeError) as exc:
        raise InstanceValidationError(f"task.toml is unreadable: {exc}") from exc
    task = data.get("task")
    environment = data.get("environment")
    if not isinstance(task, dict) or not isinstance(task.get("name"), str):
        raise InstanceValidationError("task.toml is missing task.name")
    if not isinstance(environment, dict):
        raise InstanceValidationError("task.toml is missing environment")
    image = environment.get("docker_image")
    if image is not None and not isinstance(image, str):
        raise InstanceValidationError("environment.docker_image must be a string")
    return task["name"].split("/", 1)[-1], image


def _write_docker_image(task_path: Path, reference: str) -> None:
    data = tomllib.loads(read_text(task_path))
    data["environment"]["docker_image"] = reference
    write_text(task_path, toml.dumps(data))


def _lint(instance_dir: Path) -> None:
    errors = [*lint_task_toml(instance_dir), *lint_instance_format(instance_dir)]
    if errors:
        raise InstanceValidationError("; ".join(errors))


def _create_archive(instance_dir: Path, destination: Path) -> TaskArchive:
    try:
        return create_task_archive(instance_dir, destination)
    except ValueError as exc:
        raise InstanceValidationError(str(exc)) from exc


def _validate_reviews(report: ReportState) -> None:
    if any(
        status != "APPROVED" for status in (report.realism, report.reliability, report.integrity)
    ):
        raise InstanceValidationError("instance publication requires all reviews to be APPROVED")


class InstancePublisher:
    """Build and publish a frozen snapshot without mutating development tasks."""

    def __init__(
        self,
        *,
        instance_root: Path,
        oras: OrasClient,
        docker: DockerPublisher | None = None,
    ) -> None:
        self.instance_root = instance_root.resolve()
        self.oras = oras
        self.docker = docker or DockerPublisher()
        self.catalog = ReleaseCatalog(self.instance_root)

    @contextmanager
    def _temporary_root(self) -> Iterator[Path]:
        with tempfile.TemporaryDirectory(
            prefix=".release-",
            dir=self.instance_root,
        ) as temporary:
            yield Path(temporary)

    @contextmanager
    def _release_lock(self, instance_id: str) -> Iterator[None]:
        if INSTANCE_ID_PATTERN.fullmatch(instance_id) is None:
            raise InstanceValidationError(f"invalid instance ID: {instance_id}")
        root_fd = os.open(
            self.instance_root,
            os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW,
        )
        cache_fd = -1
        publish_fd = -1
        lock_fd = -1
        try:
            try:
                os.mkdir(".cache", mode=0o775, dir_fd=root_fd)
            except FileExistsError:
                pass
            else:
                os.fsync(root_fd)
            cache_fd = os.open(
                ".cache",
                os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=root_fd,
            )
            try:
                os.mkdir("publish", mode=0o775, dir_fd=cache_fd)
            except FileExistsError:
                pass
            else:
                os.fsync(cache_fd)
            publish_fd = os.open(
                "publish",
                os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=cache_fd,
            )
            lock_fd = os.open(
                f"{instance_id}.lock",
                os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW,
                0o666,
                dir_fd=publish_fd,
            )
            if not stat.S_ISREG(os.fstat(lock_fd).st_mode):
                raise InstanceValidationError("instance release lock is not a regular file")
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            yield
        finally:
            if lock_fd >= 0:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
                os.close(lock_fd)
            if publish_fd >= 0:
                os.close(publish_fd)
            if cache_fd >= 0:
                os.close(cache_fd)
            os.close(root_fd)

    def _validate_location(
        self,
        instance_dir: Path,
        instance_id: str,
        *,
        accepted: bool,
    ) -> None:
        try:
            relative = instance_dir.relative_to(self.instance_root)
        except ValueError as exc:
            raise InstanceValidationError(
                "instance directory must be inside the configured instance root"
            ) from exc
        if accepted:
            if relative.parts != (instance_id,):
                raise InstanceValidationError(
                    "accepted publication requires a direct formal directory matching the ID"
                )
            return
        is_formal = relative.parts == (instance_id,)
        is_staging = len(relative.parts) >= 2 and relative.parts[0] == ".staging"
        if not is_formal and not is_staging:
            raise InstanceValidationError(
                "publication requires the matching formal directory or a staging workspace"
            )
        if is_staging and (self.instance_root / instance_id).exists():
            raise InstanceValidationError(
                f"formal instance path already exists: {self.instance_root / instance_id}"
            )

    def current_release(
        self,
        instance_dir: Path,
        *,
        repository: str,
    ) -> ReleaseRecord | None:
        """Return the latest snapshot at a target, independent of development edits."""
        instance_id, _ = _task_metadata(instance_dir.resolve())
        return self.catalog.get(instance_id, repository)

    def _verify_artifact(
        self,
        *,
        image: ImageRelease,
        artifact_reference: str,
        archive: TaskArchive,
        temporary_root: Path,
        instance_id: str,
    ) -> None:
        manifest = self.oras.fetch_manifest(artifact_reference)
        if manifest.get("artifactType") != ARTIFACT_TYPE:
            raise InstanceValidationError("published task artifact has the wrong artifactType")
        subject = manifest.get("subject")
        subject_digest = subject.get("digest") if isinstance(subject, dict) else None
        if subject_digest != image.manifest_digest:
            raise InstanceValidationError(
                "published task artifact does not reference the image digest"
            )
        pulled = self.oras.pull(artifact_reference, temporary_root / "pull")
        extracted = temporary_root / "extracted"
        try:
            count = verify_task_archive(
                pulled,
                extracted,
                expected_content_hash=archive.content_hash,
                expected_archive_digest=archive.archive_digest,
            )
        except ValueError as exc:
            raise InstanceValidationError(str(exc)) from exc
        if count != archive.file_count:
            raise InstanceValidationError("pulled task package file count does not match")
        _lint(extracted)
        pulled_id, pulled_image = _task_metadata(extracted)
        pulled_report = _read_report(extracted)
        if pulled_id != instance_id or pulled_report.instance != instance_id:
            raise InstanceValidationError(
                "pulled task package identity does not match the release"
            )
        if pulled_image != image.reference:
            raise InstanceValidationError(
                "pulled task package does not pin the artifact subject image"
            )

    def publish(
        self,
        instance_dir: Path,
        *,
        repository: str,
        tag: str = "release",
    ) -> ReleaseRecord:
        instance_dir = instance_dir.resolve()
        instance_id, _ = _task_metadata(instance_dir)
        report = _read_report(instance_dir)
        if report.instance != instance_id:
            raise InstanceValidationError("report.md instance does not match task.name")
        self._validate_location(instance_dir, instance_id, accepted=report.status == "ACCEPT")
        repository = repository.rstrip("/")
        if _IMMUTABLE_IMAGE.fullmatch(repository + "@sha256:" + "0" * 64) is None:
            raise InstanceValidationError("repository must be a lowercase ghcr.io repository")
        with self._release_lock(instance_id):
            # Reject malformed catalogs before any build or remote side effect.
            self.catalog.read()
            report = _read_report(instance_dir)
            _validate_reviews(report)
            if report.status not in {"IN_PROGRESS", "REVISE", "ACCEPT"}:
                raise InstanceValidationError(
                    "publication requires report status IN_PROGRESS, REVISE, or ACCEPT"
                )
            current_id, _ = _task_metadata(instance_dir)
            if current_id != instance_id or report.instance != instance_id:
                raise InstanceValidationError("instance identity changed before publication")
            self._validate_location(instance_dir, instance_id, accepted=report.status == "ACCEPT")
            _lint(instance_dir)
            self.oras.preflight()
            with self._temporary_root() as temporary_root:
                source = _create_archive(instance_dir, temporary_root / "source.tar.gz")
                snapshot = temporary_root / "snapshot"
                extract_task_archive(source.path, snapshot)
                local_image_id = self.docker.build(snapshot / "environment")
                image = self.docker.publish(local_image_id, repository, tag)
                if image.local_image_id != local_image_id:
                    raise RuntimeError("published image does not match the built snapshot image")
                self.docker.verify_agent_setup(image.reference)
                published_at = utc_now()
                _write_docker_image(snapshot / "task.toml", image.reference)
                update_report_metadata(
                    snapshot / "report.md",
                    {"Image": image.reference},
                    updated=published_at,
                )
                _lint(snapshot)
                archive = _create_archive(snapshot, temporary_root / "task.tar.gz")
                artifact = self.oras.attach_task(
                    image_reference=image.reference,
                    archive_path=archive.path,
                    instance_id=instance_id,
                    content_hash=archive.content_hash,
                    created_at=published_at,
                )
                self._verify_artifact(
                    image=image,
                    artifact_reference=artifact.reference,
                    archive=archive,
                    temporary_root=temporary_root,
                    instance_id=instance_id,
                )
                current = _create_archive(instance_dir, temporary_root / "current.tar.gz")
                if (
                    current.content_hash != source.content_hash
                    or current.archive_digest != source.archive_digest
                ):
                    raise RuntimeError("instance changed during publication")
                self._validate_location(
                    instance_dir,
                    instance_id,
                    accepted=report.status == "ACCEPT",
                )
                record = ReleaseRecord(
                    schema_version=CATALOG_VERSION,
                    instance=instance_id,
                    image=image.reference,
                    task_artifact=artifact.reference,
                    task_content_hash=f"sha256:{archive.content_hash}",
                    source_content_hash=f"sha256:{source.content_hash}",
                    archive_digest=f"sha256:{archive.archive_digest}",
                    packaged_files=archive.file_count,
                    published_at=published_at,
                    local_image_id=image.local_image_id,
                    image_size_bytes=image.size_bytes,
                )
                self.catalog.put(record)
                return record


def accepted_instances(instance_root: Path) -> list[Path]:
    """Return direct accepted instance directories."""
    accepted: list[Path] = []
    for path in sorted(instance_root.iterdir()):
        if not path.is_dir() or path.name.startswith("."):
            continue
        try:
            report = read_report(path / "report.md")
        except (OSError, TypeError, ValueError):
            continue
        if report is not None and report.status == "ACCEPT":
            accepted.append(path)
    return accepted
