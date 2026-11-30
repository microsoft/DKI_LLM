"""Operator environment handoff; no Docker, tmux, or model calls."""

import os

from perfrace import settings as operator_settings


def test_environment_captures_only_public_settings_and_normalizes_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PERFRACE_SETTINGS", "private settings.yaml")
    monkeypatch.setenv("DOCKER_CONTEXT", "experiment-docker")
    monkeypatch.setenv("LLM_API_KEY", "private-test-secret")
    monkeypatch.setenv("COPILOT_PROVIDER_API_KEY", "another-test-secret")
    monkeypatch.setenv("UNRELATED_SETTING", "not-forwarded")
    before = dict(os.environ)

    assert operator_settings.runtime_environment() == {
        "PERFRACE_SETTINGS": str(tmp_path / "private settings.yaml"),
        "DOCKER_CONTEXT": "experiment-docker",
    }
    assert dict(os.environ) == before


def test_missing_or_empty_settings_do_not_select_a_docker(monkeypatch):
    monkeypatch.delenv("PERFRACE_SETTINGS", raising=False)
    monkeypatch.delenv("DOCKER_CONTEXT", raising=False)
    assert operator_settings.runtime_environment() == {}

    monkeypatch.setenv("PERFRACE_SETTINGS", "")
    monkeypatch.setenv("DOCKER_CONTEXT", "")
    assert operator_settings.runtime_environment() == {}


def test_environment_is_captured_per_launch(monkeypatch):
    monkeypatch.setenv("DOCKER_CONTEXT", "first")
    first = operator_settings.runtime_environment()
    monkeypatch.setenv("DOCKER_CONTEXT", "second")
    assert first["DOCKER_CONTEXT"] == "first"
    assert operator_settings.runtime_environment()["DOCKER_CONTEXT"] == "second"
