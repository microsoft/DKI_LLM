from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml
from typer.testing import CliRunner

from perfrace.cli import app
from perfrace.debug import cli, runner
from perfrace.debug.agent import unwrap
from perfrace.debug.config import load_debug
from perfrace.run.config import load_run
from perfrace.run.runner import _prepare_job


def capture_config(tmp_path, **updates):
    run_path = tmp_path / "run.yaml"
    run_path.write_text(
        yaml.safe_dump(
            {
                "task_budget_sec": 600,
                "job": {
                    "jobs_dir": str(tmp_path / "runs"),
                    "job_name": "capture",
                    "tasks": [{"path": str(tmp_path / "task")}],
                    "agents": [{"name": "terminus-boxbox", "model_name": "test-model"}],
                },
            }
        )
    )
    path = tmp_path / "debug.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "mode": "capture",
                "run_config": str(run_path),
                **updates,
            }
        )
    )
    return path, run_path


def test_capture_entry_reuses_run_configuration_and_only_enables_candidate_capture(
    tmp_path, monkeypatch
):
    path, run_path = capture_config(tmp_path)
    before = run_path.read_bytes()
    run = MagicMock(return_value=0)
    monkeypatch.setattr(runner, "run_job", run)
    result = CliRunner().invoke(app, ["debug", "-c", str(path)])
    assert result.exit_code == 0, result.output
    run.assert_called_once()
    loaded = run.call_args.args[0]
    assert loaded.job.tasks[0].path == tmp_path / "task"
    assert loaded.job.agents[0].task_budget_sec == 600
    assert loaded.job.agents[0].model_name == "test-model"
    job = _prepare_job(loaded)
    assert job.agents[0].name == "nop"
    assert job.agents[1].import_path == "perfrace.debug.agent:DebugAgent"
    assert unwrap(job.agents[1]) == load_run(run_path).job.agents[0]
    assert run_path.read_bytes() == before
    assert "wrapped_agent" not in load_run(run_path).job.agents[0].kwargs
    assert "debug" not in loaded.to_json_dict()


def test_debug_dry_run_serializes_its_own_configuration(tmp_path, monkeypatch):
    path, run_path = capture_config(tmp_path)
    run = MagicMock(side_effect=AssertionError("dry run must not execute"))
    monkeypatch.setattr(cli, "run", run)
    result = CliRunner().invoke(app, ["debug", "-c", str(path), "--dry-run"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"mode": "capture", "run_config": str(run_path)}
    resolved = tmp_path / "resolved.json"
    resolved.write_text(result.stdout)
    assert load_debug(resolved) == load_debug(path)
    run.assert_not_called()


@pytest.mark.parametrize(
    "updates",
    [
        {"mode": "other"},
        {"mode": ["capture", "replay"]},
        {"run_config": None},
        {"from": "capture"},
        {"until": "REVIEW_DONE"},
        {"task_budget_sec": 600},
        {"output_dir": "debug"},
        {"harness_source": "harness"},
        {"debug": {"mode": "capture"}},
    ],
)
def test_capture_configuration_is_exclusive_and_reuses_run_settings(tmp_path, updates):
    path, _ = capture_config(tmp_path, **updates)
    with pytest.raises(ValueError):
        load_debug(path)


@pytest.mark.parametrize(
    "settings",
    [
        {"job": {"agents": [{"name": "oracle", "task_budget_sec": 600}]}},
        {"job": {"tasks": [{"path": "task"}]}},
        {"job": {"tasks": [{"path": "task"}], "agents": [{"name": "oracle"}]}},
        {
            "job": {
                "tasks": [{"path": "task"}],
                "agents": [{"name": "oracle", "task_budget_sec": 0}],
            }
        },
    ],
)
def test_capture_rejects_missing_task_agent_or_budget_before_execution(
    tmp_path, monkeypatch, settings
):
    path, run_path = capture_config(tmp_path)
    run_path.write_text(yaml.safe_dump(settings))
    run = MagicMock()
    monkeypatch.setattr(runner, "run_job", run)
    result = CliRunner().invoke(app, ["debug", "-c", str(path)])
    assert result.exit_code == 2
    run.assert_not_called()


def test_run_entry_keeps_task_selection(tmp_path, monkeypatch):
    from perfrace.run import runner as run_runner

    _, run_path = capture_config(tmp_path)
    run = MagicMock(return_value=0)
    monkeypatch.setattr(run_runner, "run", run)
    result = CliRunner().invoke(
        app,
        [
            "run",
            "-c",
            str(run_path),
            "--path",
            str(tmp_path),
            "--include-task-name",
            "example-*",
        ],
    )
    assert result.exit_code == 0, result.output
    loaded = run.call_args.args[0]
    assert not loaded.job.tasks
    assert loaded.job.datasets[0].path == tmp_path
    assert loaded.job.datasets[0].task_names == ["example-*"]


def test_debug_paths_are_workspace_relative(tmp_path):
    path, _ = capture_config(tmp_path, run_config="exp/config.yaml")
    root = Path(__file__).resolve().parents[3]
    assert load_debug(path).run_config == root / "exp/config.yaml"
