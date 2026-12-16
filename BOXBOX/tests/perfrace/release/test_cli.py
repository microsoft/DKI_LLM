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


@pytest.fixture(params=["ghcr", "hf"])
def publish_cli(monkeypatch, tmp_path, request):
    from types import SimpleNamespace

    from typer.testing import CliRunner

    from perfrace.release import cli

    calls = []

    class Publisher:
        failure_type = RuntimeError

        def __init__(self, **kwargs):
            pass

        def publish(self, path, **kwargs):
            calls.append((path, kwargs))
            if path.name == "broken--task":
                raise self.failure_type("build failed")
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
    app = cli.app
    runner = CliRunner()

    def invoke(args):
        target = ["--dataset", "example/benchmark"] if request.param == "hf" else []
        return runner.invoke(app, [request.param, *args, *target])

    def task(dirname, task_id=None):
        path = tmp_path / dirname
        path.mkdir(parents=True)
        (path / "task.toml").write_text(f'[task]\nname = "perfrace/{task_id or dirname}"\n')
        return path

    return SimpleNamespace(
        app=app,
        runner=runner,
        calls=calls,
        task=task,
        module=cli,
        mode=request.param,
        invoke=invoke,
        publisher_type=Publisher,
    )


@pytest.mark.parametrize("dirname", ["project--task", ".staging/session/workspace"])
@pytest.mark.parametrize(
    "namespace,expected",
    [
        ("ghcr.io/Example-Owner", "ghcr.io/example-owner/project--task"),
        (
            "ghcr.io/Example-Owner/PerfRace-Bench/",
            "ghcr.io/example-owner/perfrace-bench/project--task",
        ),
        (
            "ghcr.io/example-owner/benchmarks/perfrace.v2",
            "ghcr.io/example-owner/benchmarks/perfrace.v2/project--task",
        ),
    ],
)
def test_namespace_uses_task_id(publish_cli, dirname, namespace, expected):
    c = publish_cli
    path = c.task(dirname, "project--task")
    result = c.invoke([str(path), "--namespace", namespace])
    assert result.exit_code == 0, result.output
    assert c.calls[0][1]["repository"] == expected


def test_root_cli_routes_publish_mode(publish_cli):
    from perfrace.cli import app

    c = publish_cli
    path = c.task("project--task")
    args = ["publish", c.mode, str(path), "--namespace", "ghcr.io/example/benchmark"]
    if c.mode == "hf":
        args.extend(["--dataset", "example/benchmark"])

    result = c.runner.invoke(app, args)

    assert result.exit_code == 0, result.output
    assert len(c.calls) == 1
    assert c.calls[0][0] == path
    assert c.calls[0][1]["repository"] == "ghcr.io/example/benchmark/project--task"


@pytest.mark.parametrize(
    "option,value", [("--repository", "ghcr.io/example/custom"), ("--image", "local:test")]
)
def test_removed_overrides_are_rejected(publish_cli, option, value):
    c = publish_cli
    path = c.task("project--task")
    result = c.invoke([str(path), "--namespace", "ghcr.io/example", option, value])
    assert result.exit_code == 2
    assert "No such option" in result.output
    assert not c.calls


@pytest.mark.parametrize("network_failure", [False, True])
@pytest.mark.parametrize("limit", [None, 1])
def test_batch_continues_after_failure_and_honors_limit(
    publish_cli, monkeypatch, limit, network_failure
):
    c = publish_cli
    if network_failure:
        from httpx import ConnectError

        c.publisher_type.failure_type = ConnectError
    tasks = [c.task("broken--task"), c.task("good--task")]
    monkeypatch.setattr(c.module, "accepted_instances", lambda root: tasks)
    args = ["--all-accepted", "--namespace", "ghcr.io/example-owner/perfrace-bench"]
    if limit:
        args += ["--batch-size", str(limit)]
    result = c.invoke(args)
    assert result.exit_code == 1
    assert len(c.calls) == (limit or 2)
    assert c.calls[0][1]["repository"] == "ghcr.io/example-owner/perfrace-bench/broken--task"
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
    result = publish_cli.invoke(args)
    assert result.exit_code == 2
    assert not publish_cli.calls


@pytest.mark.parametrize(
    "namespace",
    [
        "ghcr.io/",
        "ghcr.io/example//perfrace-bench",
        "ghcr.io/example/.",
        "ghcr.io/example/../perfrace-bench",
        "ghcr.io/example/perfrace..bench",
        "ghcr.io/example/perfrace-bench:latest",
        "ghcr.io/example/perfrace-bench@sha256:abcd",
        "https://ghcr.io/example/perfrace-bench",
    ],
)
def test_invalid_repository_prefix_is_rejected_before_publish(publish_cli, namespace):
    result = publish_cli.invoke(["--all-accepted", "--namespace", namespace])
    assert result.exit_code == 2
    assert "--namespace" in result.output
    assert not publish_cli.calls


def test_publish_requires_explicit_mode(publish_cli):
    c = publish_cli
    path = c.task("project--task")
    result = c.runner.invoke(c.app, [str(path), "--namespace", "ghcr.io/example"])
    assert result.exit_code == 2
    assert not c.calls


@pytest.mark.parametrize("dataset", [None, "benchmark", "../benchmark", "a/b/c"])
def test_hf_requires_valid_dataset_before_publish(publish_cli, dataset):
    c = publish_cli
    args = ["hf", "--all-accepted", "--namespace", "ghcr.io/example"]
    if dataset is not None:
        args += ["--dataset", dataset]
    result = c.runner.invoke(c.app, args)
    assert result.exit_code == 2
    assert not c.calls


def test_hf_does_not_accept_oras_option(publish_cli):
    result = publish_cli.runner.invoke(
        publish_cli.app,
        [
            "hf",
            "--all-accepted",
            "--namespace",
            "ghcr.io/example",
            "--dataset",
            "example/benchmark",
            "--oras-command",
            "oras",
        ],
    )
    assert result.exit_code == 2
    assert not publish_cli.calls


@pytest.mark.parametrize("mode", ["ghcr", "hf"])
@pytest.mark.parametrize("namespace", ["ghcr.io/example", "ghcr.io/example/perfrace-bench"])
def test_cli_publishes_to_selected_backend(tmp_path, monkeypatch, mode, namespace):
    from typer.testing import CliRunner

    from perfrace.release import cli, huggingface, publisher

    from .test_huggingface import FakeHfApi
    from .test_publisher import FakeDocker, FakeOras, _instance

    instance = _instance(tmp_path, status="ACCEPT")
    docker = FakeDocker()
    oras = FakeOras()
    hf = FakeHfApi()
    monkeypatch.setattr(publisher, "DockerPublisher", lambda: docker)
    monkeypatch.setattr(cli, "OrasClient", lambda executable: oras)
    monkeypatch.setattr(huggingface, "HfApi", lambda: hf)
    args = [
        mode,
        str(instance),
        "--instance-root",
        str(tmp_path),
        "--namespace",
        namespace,
    ]
    if mode == "hf":
        args += ["--dataset", "example/benchmark"]
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    record = json.loads(result.output)
    assert record["image"].startswith(f"{namespace}/project--workload@sha256:")
    if mode == "hf":
        assert record["task_artifact"].startswith("hf://datasets/example/benchmark@")
        assert len(hf.archives) == 1
        assert oras.attach_count == 0
    else:
        assert record["task_artifact"].startswith(f"{namespace}/project--workload@")
        assert oras.attach_count == 1
        assert not hf.archives
