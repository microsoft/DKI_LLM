"""Exercise generated launchers without inherited credentials or model calls."""

import json
import os
import subprocess
import sys

import pytest

from perfrace import settings as operator_settings
from perfrace.curate.dashboard import session as launcher


@pytest.mark.parametrize(
    "context", ["perfrace-test", "context 'quoted'; $(touch injected)\nnext line"]
)
def test_pair_runner_loads_private_settings_from_clean_environment(tmp_path, monkeypatch, context):
    settings = tmp_path / "private ' settings.yaml"
    settings.write_text(
        "api_gateway:\n  base_url: http://127.0.0.1:9/v1\n"
        "  api_key: private-test-key\n"
    )
    settings.chmod(0o600)
    monkeypatch.setenv("PERFRACE_SETTINGS", str(settings))
    monkeypatch.setenv("DOCKER_CONTEXT", context)
    capture = operator_settings.runtime_environment
    monkeypatch.setattr(
        operator_settings, "runtime_environment",
        lambda: {**capture(), "EXECUTION_TEST_OPTION": "runner value"},
    )
    cli = tmp_path / "bin" / "perfrace"
    cli.parent.mkdir()
    cli.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "from perfrace.run.config import load_run\n"
        "run = load_run(sys.argv[sys.argv.index('--config') + 1])\n"
        "print(json.dumps({'key_matches': run.api_gateway.api_key == 'private-test-key', "
        "'option': os.environ.get('EXECUTION_TEST_OPTION'), "
        "'context': os.environ.get('DOCKER_CONTEXT'), 'argv': sys.argv[1:]}))\n"
        "sys.exit(23)\n"
    )
    cli.chmod(0o755)
    monkeypatch.setattr(launcher, "_perfrace_cli_dir", lambda: cli.parent)
    _, session_dir = launcher.create_session(
        "https://github.com/example/project", "test-model",
        tmp_path / "instances", session_root=tmp_path / "sessions",
        candidate_model="test-model",
    )
    runner = session_dir / "run-pair.sh"
    assert "private-test-key" not in runner.read_text()
    assert "private-test-key" not in (session_dir / "run.yaml").read_text()
    # Mirrors a tool-created tmux session with neither secret vars nor venv PATH.
    env = {"HOME": os.environ["HOME"], "PATH": "/usr/bin:/bin"}
    names = []
    for _ in range(2):
        result = subprocess.run(
            [str(runner), "--dry-run", "--note", "two words"],
            cwd=tmp_path, env=env, capture_output=True, text=True, check=False,
        )
        assert result.returncode == 23, result.stderr
        assert "private-test-key" not in result.stdout + result.stderr
        output = json.loads(result.stdout)
        assert output["key_matches"]
        assert output["context"] == context
        assert output["option"] == "runner value"
        args = output["argv"]
        assert args[-3:] == ["--dry-run", "--note", "two words"]
        names.append(args[args.index("--job-name") + 1])
    assert names[0] != names[1]
    assert not (tmp_path / "injected").exists()

    settings.unlink()
    failed = subprocess.run(
        [str(runner)], cwd=tmp_path, env=env, capture_output=True, text=True, check=False,
    )
    assert failed.returncode != 0
    assert not failed.stdout  # Credential resolution fails before invoking PerfRace.


def test_other_candidate_launchers_do_not_require_copilot_credentials(tmp_path, monkeypatch):
    cli = tmp_path / "perfrace"
    cli.write_text("#!/bin/sh\nexit 17\n")
    cli.chmod(0o755)
    monkeypatch.setattr(launcher, "_perfrace_cli_dir", lambda: cli.parent)
    monkeypatch.delenv("PERFRACE_SETTINGS")
    _, session_dir = launcher.create_session(
        "https://github.com/example/project", "test-model",
        tmp_path / "instances", session_root=tmp_path / "sessions",
        candidate_agent="other-agent", candidate_model="test-model",
    )
    result = subprocess.run(
        [str(session_dir / "run-pair.sh")],
        env={"HOME": os.environ["HOME"], "PATH": "/usr/bin:/bin"},
        capture_output=True, check=False,
    )
    assert result.returncode == 17
