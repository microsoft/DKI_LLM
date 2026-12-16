"""Typer-facing entry point for harness debugging."""

import json
from pathlib import Path
from typing import Annotated

import typer

from perfrace.debug.config import load_debug
from perfrace.debug.runner import run


def debug(
    config: Annotated[Path, typer.Option("-c", "--config", help="Debug YAML/JSON config.")],
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print resolved debug config without executing.")
    ] = False,
) -> None:
    """Capture review entries or replay one saved entry."""
    try:
        loaded = load_debug(config)
        if dry_run:
            typer.echo(
                json.dumps(
                    loaded.model_dump(mode="json", by_alias=True, exclude_none=True), indent=2
                )
            )
            return
        code = run(loaded)
    except ValueError as error:
        typer.echo(f"perfrace debug: {error}", err=True)
        raise typer.Exit(2) from error
    raise typer.Exit(code)
