"""Save and restore controller state, a Docker image, and independent file archives."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from harbor.environments.docker.docker import DockerEnvironment
from harbor.utils.env import is_sensitive_env_key

from perfrace.run.snapshot_source import write_json
from perfrace.run.snapshots import command
from perfrace.run.verifier.shadow import (
    _complete_cleanup,
    _set_container_paused,
    remove_snapshot,
)

if TYPE_CHECKING:
    from harbor.trial.trial import Trial


logger = logging.getLogger(__name__)
CLEANUP_TIMEOUT_SEC = 60.0


async def _file_record(path: Path, destination: Path) -> dict[str, Any]:
    checksum = (await command("sha256sum", "--zero", "--", str(path))).split()[0]
    return {
        "path": str(path.relative_to(destination)),
        "sha256": checksum,
        "size_bytes": path.stat().st_size,
    }


async def _archive(
    source: Path,
    archive: Path,
    *,
    exclude: Sequence[Path],
    destination: Path,
) -> dict[str, Any]:
    source = source.resolve(strict=True)
    if not (source.is_file() or source.is_dir()):
        raise ValueError(f"Capture source is not a regular file or directory: {source}")
    if source.is_relative_to(destination):
        raise ValueError("Capture cannot archive its own output")
    exclusions = []
    for path in [destination, *exclude]:
        if path.is_relative_to(source):
            exclusions.append(f"--exclude={source.name}/{path.relative_to(source)}")
    archive.parent.mkdir(parents=True, exist_ok=True)
    # Do not use source-snapshot filters: replay needs Git, ignored files, modes,
    # symlinks, and files of any size. Tar errors invalidate the whole capture.
    await command(
        "tar",
        "--create",
        "--format=pax",
        "--numeric-owner",
        "--acls",
        "--xattrs",
        "--sparse",
        "--anchored",
        "--no-wildcards",
        *exclusions,
        "--file",
        str(archive),
        "--directory",
        str(source.parent),
        "--",
        source.name,
    )
    return {
        **await _file_record(archive, destination),
        "source": str(source),
        "root": source.name,
    }


async def capture(
    environment: DockerEnvironment,
    destination: Path,
    *,
    state: dict[str, Any],
    evidence: Mapping[str, Path] | None = None,
    exclude: Sequence[Path] = (),
    timeout_sec: float = 300.0,
) -> bool:
    """Save once at a quiescent controller boundary; never overwrite a capture.

    The caller supplies serializable state/configuration without credentials,
    selects additional host evidence, and excludes earlier capture directories.
    Container mounts must be local, host-readable bind mounts or volumes. The
    image preserves the container filesystem; mount archives preserve contents
    omitted by Docker commit. No process or shell-local state is saved.

    Call inside the trial's pause_agent_time() scope to exclude all capture and
    cleanup time from its budget. Ordinary failures return False with a failed
    manifest when writable. Cancellation propagates after cleanup; inability to
    unpause the task container raises rather than attempting to continue review.
    """
    if not math.isfinite(timeout_sec) or timeout_sec <= 0:
        raise ValueError("Capture timeout must be finite and positive")
    destination = destination.resolve()
    try:
        destination.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise
    except OSError:
        logger.warning("Unable to create capture directory at %s", destination)
        return False
    excluded = [path.resolve() for path in exclude]
    tag = f"perfrace-capture-{uuid4().hex}"
    started = monotonic()
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "status": "capturing",
        "started_at": datetime.now(UTC).isoformat(),
        "image": {"tag": tag},
        "mounts": [],
        "evidence": {},
        "errors": [],
    }
    failure: BaseException | None = None
    resume_error: Exception | None = None
    container: str | None = None
    pause_requested = False
    commit_requested = False
    stage = "state"

    def failed(error: BaseException, where: str) -> None:
        nonlocal failure
        if failure is None or isinstance(error, asyncio.CancelledError):
            failure = error
        manifest["errors"].append(
            {"stage": where, "type": type(error).__name__, "message": str(error)}
        )

    try:
        async with asyncio.timeout(timeout_sec):
            write_json(destination / "manifest.json", manifest)
            # Reject non-JSON state before creating an image or pausing work.
            payload = json.dumps(state, allow_nan=False, indent=2) + "\n"
            (destination / "state.json").write_text(payload)
            manifest["state"] = await _file_record(destination / "state.json", destination)
            stage = "pause"
            container = await environment.resolve_service_container_id()
            if not container:
                raise ValueError("Cannot locate the task container for capture")
            pause_requested = True
            await _set_container_paused(container, paused=True)
            stage = "mounts"
            mounts = json.loads(
                await command(
                    "docker",
                    "inspect",
                    container,
                    "--format",
                    "{{json .Mounts}}",
                )
            )
            for mount in mounts:
                if mount["Type"] not in {"bind", "volume"}:
                    raise ValueError(
                        f"Cannot capture mount type {mount['Type']}: {mount['Destination']}"
                    )
            stage = "image"
            commit_requested = True
            # Captures must outlive `compose down --rmi local`, which selects
            # images by inherited project labels even when they have custom tags.
            # Detach Compose ownership; the container is already paused above.
            commit = asyncio.create_task(command(
                "docker", "commit", "--pause=false",
                "--change", 'LABEL com.docker.compose.project="" com.docker.compose.service=""',
                container, tag,
            ))
            # Docker commit may continue server-side if its client is killed.
            # Let it finish before removing the image when capture is cancelled.
            try:
                await asyncio.shield(commit)
            except asyncio.CancelledError:
                try:
                    await _complete_cleanup(asyncio.wait_for(commit, CLEANUP_TIMEOUT_SEC))
                except BaseException as error:  # noqa: BLE001 -- Record cleanup failure before propagating cancellation.
                    failed(error, "image_creation_cleanup")
                raise
            manifest["image"]["id"] = (
                await command(
                    "docker",
                    "image",
                    "inspect",
                    tag,
                    "--format",
                    "{{.Id}}",
                )
            ).strip()
            stage = "mounts"
            for index, mount in enumerate(mounts):
                record = await _archive(
                    Path(mount["Source"]),
                    destination / "mounts" / f"{index:04d}.tar",
                    exclude=excluded,
                    destination=destination,
                )
                manifest["mounts"].append(
                    {
                        **record,
                        "target": mount["Destination"],
                        "read_only": not mount["RW"],
                    }
                )
            stage = "evidence"
            for index, (name, source) in enumerate((evidence or {}).items()):
                manifest["evidence"][name] = await _archive(
                    source,
                    destination / "evidence" / f"{index:04d}.tar",
                    exclude=excluded,
                    destination=destination,
                )
    except BaseException as error:  # noqa: BLE001 -- Clean up capture resources before propagating interruptions.
        failed(error, stage)

    # Each cleanup has a separate bound and completes before cancellation is
    # propagated. Attempt unpause even if the pause command was interrupted.
    if pause_requested:
        try:
            await _complete_cleanup(
                asyncio.wait_for(
                    _set_container_paused(container, paused=False),
                    CLEANUP_TIMEOUT_SEC,
                )
            )
        except BaseException as error:  # noqa: BLE001 -- Image and file cleanup must still run if unpause fails.
            failed(error, "unpause")
            if isinstance(error, Exception):
                resume_error = error

    if failure is None:
        manifest.update(status="ready", elapsed_sec=monotonic() - started)
        try:
            write_json(destination / "manifest.json", manifest)
            return True
        except OSError as error:
            failed(error, "manifest")

    if commit_requested:
        try:
            # remove_snapshot owns its timeout and subprocess termination.
            await _complete_cleanup(remove_snapshot(tag))
        except BaseException as error:  # noqa: BLE001 -- Preserve cleanup errors without skipping file cleanup.
            failed(error, "image_cleanup")
    try:
        await _complete_cleanup(
            asyncio.wait_for(
                command(
                    "rm",
                    "-rf",
                    "--",
                    str(destination / "mounts"),
                    str(destination / "evidence"),
                    str(destination / "state.json"),
                ),
                CLEANUP_TIMEOUT_SEC,
            )
        )
    except BaseException as error:  # noqa: BLE001 -- Persist the failure and re-raise interruptions below.
        failed(error, "file_cleanup")
    manifest.update(
        status="cancelled" if isinstance(failure, asyncio.CancelledError) else "failed",
        elapsed_sec=monotonic() - started,
    )
    try:
        write_json(destination / "manifest.json", manifest)
    except OSError:
        logger.warning("Unable to write failed capture manifest at %s", destination)
    logger.warning("Capture failed at %s: %s", destination, manifest["errors"])
    if failure is not None and not isinstance(failure, Exception):
        raise failure
    if resume_error is not None:
        raise RuntimeError("Capture could not resume the task container") from resume_error
    return False


async def _checked_file(source: Path, record: dict[str, Any]) -> Path:
    relative = Path(record["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Invalid capture file path: {relative}")
    path = (source / relative).resolve(strict=True)
    if not path.is_relative_to(source) or not path.is_file():
        raise ValueError(f"Capture file must be inside its capture directory: {relative}")
    actual = await _file_record(path, source)
    if any(actual[key] != record[key] for key in ("sha256", "size_bytes")):
        raise ValueError(f"Capture file checksum or size mismatch: {relative}")
    return path


async def _extract(archive: Path, directory: Path, root: str) -> Path:
    if not root or root in {".", ".."} or Path(root).name != root:
        raise ValueError(f"Invalid capture archive root: {root}")
    directory.mkdir(parents=True, exist_ok=False)
    # Each archive gets an empty directory. Keep tar's default protections
    # against '..' paths and traversal through an archived directory symlink.
    await command(
        "tar",
        "--extract",
        "--file",
        str(archive),
        "--directory",
        str(directory),
        "--same-permissions",
        "--no-same-owner",
        "--acls",
        "--xattrs",
    )
    restored = directory / root
    if restored.is_symlink() or not (restored.is_dir() or restored.is_file()):
        raise ValueError(f"Capture archive is missing its file or directory root: {root}")
    return restored


async def restore(
    source: Path,
    destination: Path,
    *,
    timeout_sec: float = 300.0,
) -> dict[str, Any]:
    """Prepare independent replay files from one ready capture on this host.

    Return ``state``, ``image_id``, Docker bind ``mounts``, and named ``evidence``
    paths. All returned file paths refer to new copies inside destination;
    original host source paths are never reopened. Files retain permissions and
    links, with ownership assigned to the restoring user. The retained image is
    checked by immutable ID and remains owned by the capture.

    Destination must not exist or overlap source. Validate all payloads before
    extracting; errors and cancellation remove this invocation's partial files
    and propagate. The caller owns container startup, Kernel restoration, and
    the resulting files. No container, terminal, or model call starts here.
    """
    if not math.isfinite(timeout_sec) or timeout_sec <= 0:
        raise ValueError("Restore timeout must be finite and positive")
    source = source.resolve(strict=True)
    if destination.is_symlink():
        raise FileExistsError(destination)
    destination = destination.resolve()
    if destination.is_relative_to(source) or source.is_relative_to(destination):
        raise ValueError("Restore destination must not overlap the capture directory")
    created = False
    try:
        async with asyncio.timeout(timeout_sec):
            manifest = json.loads((source / "manifest.json").read_text())
            if type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1:
                raise ValueError("Unsupported capture version")
            if manifest.get("status") != "ready":
                raise ValueError("Capture is not ready for restoration")
            records = [manifest["state"], *manifest["mounts"], *manifest["evidence"].values()]
            files = {record["path"]: await _checked_file(source, record) for record in records}
            payload = files[manifest["state"]["path"]].read_bytes()
            state = json.loads(payload)
            if not isinstance(state, dict):
                raise TypeError("Capture state must be a dictionary")
            image_id = manifest["image"]["id"]
            if not isinstance(image_id, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
                raise ValueError("Capture must reference an immutable Docker image ID")
            actual_image = await command(
                "docker", "image", "inspect", image_id, "--format", "{{.Id}}"
            )
            if actual_image.strip() != image_id:
                raise ValueError("Capture image ID mismatch")

            destination.mkdir(parents=True, exist_ok=False)
            created = True
            (destination / "state.json").write_bytes(payload)
            mounts = []
            for index, record in enumerate(manifest["mounts"]):
                path = await _extract(
                    files[record["path"]], destination / "mounts" / f"{index:04d}", record["root"]
                )
                mount = {"type": "bind", "source": str(path), "target": record["target"]}
                if record["read_only"]:
                    mount["read_only"] = True
                mounts.append(mount)
            evidence = {}
            for index, (name, record) in enumerate(manifest["evidence"].items()):
                path = await _extract(
                    files[record["path"]],
                    destination / "evidence" / f"{index:04d}",
                    record["root"],
                )
                evidence[name] = str(path)
            return {"state": state, "image_id": image_id, "mounts": mounts, "evidence": evidence}
    except BaseException:
        if created:
            try:
                await _complete_cleanup(
                    asyncio.wait_for(
                        command("rm", "-rf", "--", str(destination)), CLEANUP_TIMEOUT_SEC
                    )
                )
            except Exception:
                logger.exception("Unable to remove partial restoration at %s", destination)
        raise


def capture_configuration(value: Any, *, env: bool = False) -> Any:
    """Retain replay settings while leaving credentials for the new invocation."""
    if isinstance(value, dict):
        return {
            key: capture_configuration(item, env=key in {"env", "extra_env"})
            for key, item in value.items()
            if not (
                (env and is_sensitive_env_key(key))
                or key.lower()
                .replace("-", "_")
                .endswith(
                    (
                        "api_key",
                        "secret",
                        "password",
                        "credential",
                        "credentials",
                        "authorization",
                        "access_token",
                        "refresh_token",
                        "private_key",
                    )
                )
            )
        }
    if isinstance(value, list):
        return [capture_configuration(item) for item in value]
    return value


async def capture_trial(
    trial: Trial,
    destination: Path,
    snapshot: dict[str, Any],
    exclude: Sequence[Path],
) -> bool:
    """Add host configuration and evidence without interpreting agent state."""
    with trial.pause_agent_time():
        try:
            state = {
                "agent": snapshot,
                "trial_config": capture_configuration(trial.config.model_dump(mode="json")),
                "task_config": capture_configuration(trial.task.config.model_dump(mode="json")),
                "task_checksum": trial.task.checksum,
            }
            evidence = {"task": trial.task.task_dir}
            for name in ("checkpoints", "source-baseline"):
                path = trial.paths.trial_dir / name
                if path.exists():
                    evidence[name] = path
            run_config = trial.paths.trial_dir.parent / "perfrace" / "config"
            if run_config.exists():
                evidence["run-config"] = run_config
        except Exception as error:  # noqa: BLE001 -- A failed state export must not prevent the agent's next step.
            trial.logger.warning("Capture state preparation failed: %s", error)
            try:
                destination.mkdir(parents=True, exist_ok=False)
                write_json(
                    destination / "manifest.json",
                    {
                        "schema_version": 1,
                        "status": "failed",
                        "errors": [
                            {
                                "stage": "state",
                                "type": type(error).__name__,
                                "message": str(error),
                            }
                        ],
                    },
                )
            except OSError:
                trial.logger.warning("Unable to record failed capture at %s", destination)
            return False
        return await capture(
            trial.agent_environment,
            destination,
            state=state,
            evidence=evidence,
            exclude=exclude,
        )
