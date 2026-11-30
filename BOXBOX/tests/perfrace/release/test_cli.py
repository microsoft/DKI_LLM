from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from perfrace.release.catalog import ReleaseCatalog
from perfrace.release.cli import export_releases
from perfrace.release.records import ReleaseRecord


@pytest.mark.parametrize("explicit_output", [False, True])
def test_export_releases_writes_deterministic_catalog(
    tmp_path: Path, explicit_output: bool
) -> None:
    root = tmp_path / "instances"
    record = ReleaseRecord(
        schema_version=2,
        instance="project--workload",
        image="ghcr.io/example/project@sha256:" + "a" * 64,
        task_artifact="ghcr.io/example/project@sha256:" + "b" * 64,
        task_content_hash="sha256:" + "c" * 64,
        archive_digest="sha256:" + "d" * 64,
        packaged_files=3,
        published_at="2026-09-02T00:00:00Z",
    )
    ReleaseCatalog(root).put(record)
    output = (
        tmp_path / "catalog.json"
        if explicit_output
        else root / "releases" / "instance-releases.json"
    )
    kwargs = {"output": output} if explicit_output else {}

    export_releases(instance_root=root, **kwargs)
    first = output.read_bytes()
    export_releases(instance_root=root, **kwargs)

    assert output.read_bytes() == first
    assert json.loads(first) == {
        "schema_version": 2,
        "instances": {"project--workload": {record.repository: asdict(record)}},
    }


def test_export_releases_uses_environment_instance_root(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "benchmark"
    monkeypatch.setenv("PERFRACE_INSTANCE_ROOT", str(root))

    export_releases()

    output = root / "releases" / "instance-releases.json"
    assert json.loads(output.read_text()) == {"schema_version": 2, "instances": {}}


@pytest.fixture
def publish_cli(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import typer
    from typer.testing import CliRunner

    from perfrace.release import cli

    calls = []

    class Publisher:
        def __init__(self, **kwargs):
            pass

        def publish(self, path, **kwargs):
            calls.append((path, kwargs))
            if path.name == "broken--task":
                raise RuntimeError("build failed")
            return ReleaseRecord(
                schema_version=2,
                instance=path.name,
                image=kwargs["repository"] + "@sha256:" + "a" * 64,
                task_artifact=kwargs["repository"] + "@sha256:" + "b" * 64,
                task_content_hash="sha256:" + "c" * 64,
                archive_digest="sha256:" + "d" * 64,
                packaged_files=1,
                published_at="2026-11-03T00:00:00Z",
            )

    monkeypatch.setattr(cli, "InstancePublisher", Publisher)
    app = typer.Typer()
    app.command()(cli.publish)

    def task(dirname, task_id=None):
        path = tmp_path / dirname
        path.mkdir(parents=True)
        (path / "task.toml").write_text(f'[task]\nname = "perfrace/{task_id or dirname}"\n')
        return path

    return SimpleNamespace(app=app, runner=CliRunner(), calls=calls, task=task, module=cli)


@pytest.mark.parametrize("dirname", ["project--task", ".staging/session/workspace"])
def test_namespace_uses_task_id(publish_cli, dirname):
    c = publish_cli
    path = c.task(dirname, "project--task")
    result = c.runner.invoke(c.app, [str(path), "--namespace", "ghcr.io/Example-Owner"])
    assert result.exit_code == 0, result.output
    assert c.calls[0][1]["repository"] == "ghcr.io/example-owner/perfrace-project--task"


@pytest.mark.parametrize(
    "option,value", [("--repository", "ghcr.io/example/custom"), ("--image", "local:test")]
)
def test_removed_overrides_are_rejected(publish_cli, option, value):
    c = publish_cli
    path = c.task("project--task")
    result = c.runner.invoke(
        c.app, [str(path), "--namespace", "ghcr.io/example", option, value]
    )
    assert result.exit_code == 2
    assert "No such option" in result.output
    assert not c.calls


@pytest.mark.parametrize("limit", [None, 1])
def test_batch_continues_after_failure_and_honors_limit(publish_cli, monkeypatch, limit):
    c = publish_cli
    tasks = [c.task("broken--task"), c.task("good--task")]
    monkeypatch.setattr(c.module, "accepted_instances", lambda root: tasks)
    args = ["--all-accepted", "--namespace", "ghcr.io/example-owner"]
    if limit:
        args += ["--batch-size", str(limit)]
    result = c.runner.invoke(c.app, args)
    assert result.exit_code == 1
    assert len(c.calls) == (limit or 2)
    assert "FAILED broken--task" in result.output
    if limit is None:
        assert "PUBLISHED good--task" in result.output


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["project--task"],
        ["--all-accepted"],
        ["--namespace", "ghcr.io/example"],
        ["project--task", "--namespace", "ghcr.io/example", "--all-accepted"],
        ["project--task", "--namespace", "ghcr.io/example", "--batch-size", "1"],
        ["--namespace", "docker.io/example", "--all-accepted"],
    ],
)
def test_invalid_target_arguments_fail_before_publish(publish_cli, args):
    result = publish_cli.runner.invoke(publish_cli.app, args)
    assert result.exit_code == 2
    assert not publish_cli.calls
