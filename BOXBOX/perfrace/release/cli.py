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
from httpx import HTTPError

from perfrace.paths import resolve_instance_root
from perfrace.release.catalog import ReleaseCatalog
from perfrace.release.huggingface import HfTaskPackages
from perfrace.release.oci import OrasClient
from perfrace.release.packages import GhcrTaskPackages, TaskPackageStore
from perfrace.release.publisher import InstancePublisher, accepted_instances

app = typer.Typer(no_args_is_help=True, help="Publish images and frozen task packages.")

_REPOSITORY_COMPONENT = r"[a-z0-9]+(?:(?:[._]|__|-+)[a-z0-9]+)*"
_NAMESPACE = re.compile(rf"ghcr\.io/{_REPOSITORY_COMPONENT}(?:/{_REPOSITORY_COMPONENT})*")

TaskPath = Annotated[Path | None, typer.Argument(help="One task directory to publish.")]
Namespace = Annotated[
    str,
    typer.Option(
        "--namespace", help="GHCR repository prefix, e.g. ghcr.io/<user>/perfrace-bench."
    ),
]
ImageTag = Annotated[
    str | None, typer.Option("--tag", help="Mutable image tag; recorded images use digests.")
]
AllAccepted = Annotated[
    bool, typer.Option("--all-accepted", help="Publish accepted tasks under the task root.")
]
InstanceRoot = Annotated[
    Path | None, typer.Option("--instance-root", help="Benchmark task and release-catalog root.")
]
BatchSize = Annotated[
    int | None, typer.Option("--batch-size", min=1, help="Limit a batch; by default publish all.")
]


def _default_tag() -> str:
    return datetime.now(UTC).strftime("release-%Y%m%d-%H%M%S")


def _target_repository(path: Path, namespace: str) -> str:
    data = tomllib.loads((path / "task.toml").read_text())
    instance = data["task"]["name"].split("/", 1)[-1]
    return f"{namespace}/{instance}"


@app.command("ghcr")
def publish_ghcr(
    path: TaskPath = None,
    *,
    namespace: Namespace,
    tag: ImageTag = None,
    all_accepted: AllAccepted = False,
    instance_root: InstanceRoot = None,
    oras_command: Annotated[
        str,
        typer.Option("--oras-command", help="Pinned ORAS 1.3.3 executable."),
    ] = "oras",
    batch_size: BatchSize = None,
) -> None:
    """Upload both images and task packages to GHCR."""
    _publish(
        path,
        namespace=namespace,
        tag=tag,
        all_accepted=all_accepted,
        instance_root=instance_root,
        batch_size=batch_size,
        packages=GhcrTaskPackages(OrasClient(oras_command)),
    )


@app.command("hf")
def publish_hf(
    path: TaskPath = None,
    *,
    namespace: Namespace,
    dataset: Annotated[
        str, typer.Option("--dataset", help="Existing HF Dataset: <user-or-org>/<dataset>.")
    ],
    tag: ImageTag = None,
    all_accepted: AllAccepted = False,
    instance_root: InstanceRoot = None,
    batch_size: BatchSize = None,
) -> None:
    """Upload images to GHCR and task packages to a Hugging Face Dataset."""
    try:
        packages = HfTaskPackages(dataset)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--dataset") from exc
    _publish(
        path,
        namespace=namespace,
        tag=tag,
        all_accepted=all_accepted,
        instance_root=instance_root,
        batch_size=batch_size,
        packages=packages,
    )


def _publish(
    path: Path | None,
    *,
    namespace: str,
    tag: str | None,
    all_accepted: bool,
    instance_root: Path | None,
    batch_size: int | None,
    packages: TaskPackageStore,
) -> None:
    namespace = namespace.rstrip("/").lower()
    if _NAMESPACE.fullmatch(namespace) is None:
        raise typer.BadParameter("--namespace must be ghcr.io/<user>[/<path>]")
    if all_accepted:
        if path is not None:
            raise typer.BadParameter("--all-accepted cannot be combined with a task path")
    elif path is None:
        raise typer.BadParameter("a task path or --all-accepted is required")
    elif batch_size is not None:
        raise typer.BadParameter("--batch-size requires --all-accepted")

    root = resolve_instance_root(instance_root)
    publisher = InstancePublisher(instance_root=root, packages=packages)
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
            except (OSError, RuntimeError, ValueError, TypeError, HTTPError) as exc:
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
