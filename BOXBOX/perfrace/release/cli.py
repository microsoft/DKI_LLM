"""CLI for publishing frozen PerfRace task snapshots."""

from __future__ import annotations

import json
import re
import tomllib
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer

from perfrace.paths import resolve_instance_root
from perfrace.release.catalog import ReleaseCatalog
from perfrace.release.oci import OrasClient
from perfrace.release.publisher import InstancePublisher, accepted_instances


def _default_tag() -> str:
    return datetime.now(UTC).strftime("release-%Y%m%d-%H%M%S")


def _target_repository(path: Path, namespace: str) -> str:
    data = tomllib.loads((path / "task.toml").read_text())
    instance = data["task"]["name"].split("/", 1)[-1]
    return f"{namespace}/perfrace-{instance}"


def publish(
    path: Annotated[
        Path | None,
        typer.Argument(help="One task directory to publish."),
    ] = None,
    *,
    namespace: Annotated[
        str,
        typer.Option("--namespace", help="GHCR owner namespace, e.g. ghcr.io/<user>."),
    ],
    tag: Annotated[
        str | None,
        typer.Option("--tag", help="Image tag used while publishing the snapshot."),
    ] = None,
    all_accepted: Annotated[
        bool,
        typer.Option("--all-accepted", help="Publish the accepted tasks under the task root."),
    ] = False,
    instance_root: Annotated[
        Path | None,
        typer.Option("--instance-root", help="Benchmark task and release-catalog root."),
    ] = None,
    oras_command: Annotated[
        str,
        typer.Option("--oras-command", help="Pinned ORAS 1.3.3 executable."),
    ] = "oras",
    batch_size: Annotated[
        int | None,
        typer.Option("--batch-size", min=1, help="Limit a batch; by default publish all."),
    ] = None,
) -> None:
    """Build and publish snapshots, then update their target records in the catalog."""
    namespace = namespace.rstrip("/").lower()
    if re.fullmatch(r"ghcr\.io/[a-z0-9_.-]+", namespace) is None:
        raise typer.BadParameter("--namespace must be ghcr.io/<user>")
    if all_accepted:
        if path is not None:
            raise typer.BadParameter("--all-accepted cannot be combined with a task path")
    elif path is None:
        raise typer.BadParameter("a task path or --all-accepted is required")
    elif batch_size is not None:
        raise typer.BadParameter("--batch-size requires --all-accepted")

    root = resolve_instance_root(instance_root)
    publisher = InstancePublisher(instance_root=root, oras=OrasClient(oras_command))
    publish_tag = tag or _default_tag()
    if all_accepted:
        selected = accepted_instances(root)
        if batch_size is not None:
            selected = selected[:batch_size]
        typer.echo(f"Publishing {len(selected)} accepted instances")
        failures = 0
        for instance in selected:
            try:
                record = publisher.publish(
                    instance,
                    repository=_target_repository(instance, namespace),
                    tag=publish_tag,
                )
            except (OSError, RuntimeError, ValueError, TypeError) as exc:
                failures += 1
                typer.echo(f"FAILED {instance.name}: {exc}", err=True)
            else:
                typer.echo(f"PUBLISHED {instance.name} {record.task_artifact}")
        if failures:
            raise typer.Exit(code=1)
        return

    assert path is not None
    path = path.expanduser().resolve()
    record = publisher.publish(
        path,
        repository=_target_repository(path, namespace),
        tag=publish_tag,
    )
    typer.echo(json.dumps(asdict(record), indent=2, sort_keys=True))


def export_releases(
    instance_root: Annotated[
        Path | None,
        typer.Option("--instance-root", help="Benchmark task and release-catalog root."),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output", help="Copy destination; defaults to the canonical release catalog."
        ),
    ] = None,
) -> None:
    """Export the versioned catalog without rebuilding it from local operational files."""
    catalog = ReleaseCatalog(resolve_instance_root(instance_root))
    destination = output.expanduser().resolve() if output is not None else catalog.path
    instances = catalog.export(destination)
    typer.echo(f"Exported releases for {len(instances)} tasks to {destination}")
