"""Host-owned source capture, with bounded subprocesses and explicit image ownership."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from time import monotonic
from typing import Any

from harbor.environments.docker.docker import DockerEnvironment

from perfrace.run.services.resources import get_environment_cpu_lease
from perfrace.run.snapshot_source import workspace_paths, write_json
from perfrace.run.verifier.shadow import (
    EvaluationSnapshot,
    _complete_cleanup,
    sanitize_image_tag,
    snapshot_image,
)

SOURCE_WORKER = Path(__file__).with_name("snapshot_source.py")
CAPTURE_TIMEOUT_SEC = 300.0


async def command(*args: str) -> str:
    """Terminate and reap the command and its descendants on cancellation."""
    process = await asyncio.create_subprocess_exec(
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    try:
        stdout, stderr = await process.communicate()
    except BaseException:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        await process.wait()
        raise
    if process.returncode:
        raise RuntimeError(
            f"{Path(args[0]).name} failed ({process.returncode}): "
            + stderr.decode(errors="replace")[-2000:]
        )
    return stdout.decode()


class SnapshotRecorder:
    """Persist a baseline once, then patches from immutable evaluated images."""

    def __init__(
        self,
        *,
        task_dir: Path,
        environment: DockerEnvironment,
        trial_dir: Path,
        task_checksum: str,
        logger: logging.Logger,
    ) -> None:
        self.task_dir = task_dir
        self.environment = environment
        self.trial_dir = trial_dir
        self.task_checksum = task_checksum
        self.logger = logger
        self.workspace = environment.task_env_config.workdir
        self.timeout_sec = CAPTURE_TIMEOUT_SEC

    async def validate_mounts(self) -> None:
        """Docker commit omits volumes; don't promise snapshots of mounted source."""
        if not self.workspace or not PurePosixPath(self.workspace).is_absolute():
            raise ValueError("Source capture requires an absolute environment.workdir")
        root = PurePosixPath(self.workspace)
        if root == PurePosixPath("/") or ".." in root.parts:
            raise ValueError("Source capture requires a non-root workspace without '..'")
        container = await self.environment.resolve_service_container_id()
        if container is None:
            raise ValueError("Cannot locate the main container for source capture")
        mounts = json.loads(
            await command("docker", "inspect", container, "--format", "{{json .Mounts}}")
        )
        for mount in mounts:
            target = PurePosixPath(mount["Destination"])
            if root == target or root in target.parents or target in root.parents:
                raise ValueError(f"Snapshot workspace {root} overlaps container mount {target}")

    async def initialize(self) -> None:
        try:
            await asyncio.wait_for(self.validate_mounts(), self.timeout_sec)
        except Exception as exc:
            self.failed(self.trial_dir / "source-baseline", exc, stage="setup")
            return
        await self.capture_current(name=None)

    async def capture_current(self, *, name: str | None) -> None:
        """Baseline and reused-score captures need an image only for recording."""
        tag = sanitize_image_tag(
            f"perfrace-source-{self.environment.session_id}-{name or 'baseline'}"
        )
        destination = (
            self.trial_dir / "checkpoints" / name / "candidate"
            if name
            else self.trial_dir / "source-baseline"
        )
        started = monotonic()
        started_at = datetime.now(timezone.utc).isoformat()
        image_sec = 0.0
        cleanup_started: float | None = None
        stage = "image_capture"
        try:
            async with snapshot_image(
                self.environment, tag=tag, timeout_sec=self.timeout_sec
            ) as image:
                image_sec = monotonic() - started
                try:
                    async with asyncio.timeout(max(0.0, self.timeout_sec - image_sec)):
                        await self.capture(image, name=name)
                finally:
                    cleanup_started = monotonic()
                stage = "image_cleanup"
        except Exception as exc:
            self.failed(destination, exc, stage=stage)
        finally:
            try:
                timing_path = destination / "timing.json"
                timing = json.loads(timing_path.read_text()) if timing_path.exists() else {}
                manifest = json.loads((destination / "manifest.json").read_text())
                timing.update(
                    image_sec=image_sec,
                    image_cleanup_sec=monotonic() - cleanup_started
                    if cleanup_started is not None
                    else 0.0,
                    total_sec=monotonic() - started,
                    started_at=started_at,
                    finished_at=datetime.now(timezone.utc).isoformat(),
                    status=manifest["status"],
                )
                write_json(timing_path, timing)
            except (OSError, ValueError):
                self.logger.warning(
                    "Unable to persist full source preparation timing at %s", destination
                )

    def failed(self, destination: Path, exc: BaseException, *, stage: str) -> None:
        self.logger.warning("Source snapshot failed at %s: %s", stage, exc)
        try:
            destination.mkdir(parents=True, exist_ok=True)
            write_json(
                destination / "manifest.json",
                {
                    "status": "failed",
                    "stage": stage,
                    "error": type(exc).__name__,
                    "task_checksum": self.task_checksum,
                },
            )
        except OSError:
            self.logger.warning("Unable to persist failed snapshot status at %s", destination)

    async def capture(self, snapshot: EvaluationSnapshot, *, name: str | None) -> float:
        destination = (
            self.trial_dir / "checkpoints" / name / "candidate"
            if name is not None
            else self.trial_dir / "source-baseline"
        )
        started = monotonic()
        timing: dict[str, Any] = {
            "started_at": datetime.now(timezone.utc).isoformat(),
            "status": "failed",
            "export_sec": 0.0,
            "transfer_sec": 0.0,
            "archive_sec": 0.0,
            "cleanup_sec": 0.0,
        }
        stage = "export"
        try:
            async with asyncio.timeout(self.timeout_sec):
                destination.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(prefix="perfrace-capture-") as temporary:
                    temporary_path = Path(temporary)
                    image = await self._export(
                        snapshot, temporary_path, timing, baseline=name is None
                    )
                    stage = "archive"
                    archive_started = monotonic()
                    spec = {
                        "export": str(temporary_path / "export"),
                        "destination": str(destination.resolve()),
                        "baseline": str((self.trial_dir / "source-baseline").resolve()),
                        "identity": {
                            "task_checksum": self.task_checksum,
                            "image_id": image,
                            "workspace": self.workspace,
                        },
                    }
                    spec_path = temporary_path / "archive.json"
                    write_json(spec_path, spec)
                    try:
                        await command(
                            sys.executable,
                            "-I",
                            "-S",
                            str(SOURCE_WORKER),
                            "candidate" if name else "baseline",
                            str(spec_path),
                        )
                    finally:
                        timing["archive_sec"] = monotonic() - archive_started
                    manifest = json.loads((destination / "manifest.json").read_text())
                    for key in ("patch_bytes", "source_bytes", "changed_entries"):
                        if key in manifest:
                            timing[key] = manifest[key]
                    timing["entries"] = len(manifest["files"])
                    timing["status"] = "ok"
        except BaseException as exc:
            timing["error"] = type(exc).__name__
            timing["stage"] = stage
            self.failed(destination, exc, stage=stage)
            if not isinstance(exc, Exception):
                raise
        finally:
            timing["total_sec"] = monotonic() - started
            timing["finished_at"] = datetime.now(timezone.utc).isoformat()
            try:
                write_json(destination / "timing.json", timing)
            except OSError:
                self.logger.warning("Unable to persist source snapshot timing at %s", destination)
        return monotonic() - started

    async def _export(
        self,
        snapshot: EvaluationSnapshot,
        temporary: Path,
        timing: dict[str, Any],
        *,
        baseline: bool,
    ) -> str:
        started = monotonic()
        if baseline:
            original = workspace_paths(self.task_dir / "environment" / "workspace")
            if not original:
                raise ValueError("Packaged workspace is empty; cannot establish source scope")
            scope = {"original_files": sorted(original)}
        else:
            manifest = json.loads(
                (self.trial_dir / "source-baseline" / "manifest.json").read_text()
            )
            if manifest.get("status") != "ok":
                raise ValueError("Initial source snapshot is unavailable")
            scope = manifest["scope"]
        spec_path = temporary / "collect.json"
        spec: dict[str, Any] = {
            "workspace": self.workspace,
            "scope": scope,
            "output": "/__perfrace_output",
        }
        mounts: list[str] = []
        if not baseline:
            baseline_path = (self.trial_dir / "source-baseline/manifest.json").resolve()
            spec["baseline_manifest"] = "/__perfrace_baseline.json"
            mounts = [
                "--mount",
                f"type=bind,src={baseline_path},dst=/__perfrace_baseline.json,readonly",
            ]
        write_json(spec_path, spec)
        lease = get_environment_cpu_lease(self.environment)
        cpu_options = ["--cpuset-cpus", ",".join(map(str, lease.cpus))] if lease else []
        # Name the container before creating it, so interrupted creation is still cleaned up.
        name = sanitize_image_tag(temporary.name)
        created = False
        try:
            await command(
                "docker",
                "create",
                "--name",
                name,
                "--label",
                f"perfrace.trial-dir={self.trial_dir.resolve()}",
                "--network",
                "none",
                "--user",
                "0:0",
                "--workdir",
                "/",
                "--entrypoint",
                "python3",
                *cpu_options,
                "--mount",
                f"type=bind,src={SOURCE_WORKER},dst=/__perfrace_snapshot.py,readonly",
                "--mount",
                f"type=bind,src={spec_path},dst=/__perfrace_config.json,readonly",
                *mounts,
                snapshot.tag,
                "-I",
                "-S",
                "/__perfrace_snapshot.py",
                "collect",
                "/__perfrace_config.json",
            )
            created = True
            image = (await command("docker", "inspect", name, "--format", "{{.Image}}")).strip()
            await command("docker", "start", "--attach", name)
            exit_code = (
                await command("docker", "inspect", name, "--format", "{{.State.ExitCode}}")
            ).strip()
            if exit_code != "0":
                raise RuntimeError(f"Source collector exited with status {exit_code}")
            timing["export_sec"] = monotonic() - started
            transfer_started = monotonic()
            (temporary / "export").mkdir()
            try:
                await command(
                    "docker", "cp", f"{name}:/__perfrace_output/.", str(temporary / "export")
                )
            finally:
                timing["transfer_sec"] = monotonic() - transfer_started
            return image
        finally:
            if not timing["export_sec"]:
                timing["export_sec"] = monotonic() - started
            cleanup_started = monotonic()
            try:
                if created:
                    await _complete_cleanup(
                        asyncio.wait_for(command("docker", "rm", "--force", name), 60)
                    )
                else:
                    # Creation may have succeeded server-side just before cancellation.
                    found = await _complete_cleanup(
                        asyncio.wait_for(
                            command(
                                "docker", "ps", "--all", "--quiet", "--filter", f"name=^{name}$"
                            ),
                            60,
                        )
                    )
                    if found.strip():
                        await _complete_cleanup(
                            asyncio.wait_for(command("docker", "rm", "--force", name), 60)
                        )
            except BaseException:
                snapshot.cleanup_failed = True
                raise
            finally:
                timing["cleanup_sec"] = monotonic() - cleanup_started
