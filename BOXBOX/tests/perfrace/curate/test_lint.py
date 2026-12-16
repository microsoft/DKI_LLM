from __future__ import annotations

from pathlib import Path

import pytest

from perfrace.curate.lint import lint_cli, lint_instance_format, lint_task_toml

_MINIMAL_WALLCLOCK = """
schema_version = "1.3"

[task]
name = "perfrace/some-instance"

[perfrace.measurement]
measurement = "wall-clock"
direction = "minimize"
unit = "seconds"

[agent]
timeout_sec = 3600

[verifier]
timeout_sec = 900

[environment]
network_mode = "no-network"
cpus = 2
memory_mb = 4096
workdir = "/home/user/workspace"
"""


def _write(task_dir: Path, content: str) -> Path:
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "task.toml").write_text(content, encoding="utf-8")
    return task_dir


def _write_format(task_dir: Path) -> Path:
    project = task_dir / "environment" / "workspace" / "project"
    workload = task_dir / "environment" / "workspace" / "workload"
    verifier_workload = task_dir / "tests" / "workload"
    project.mkdir(parents=True)
    workload.mkdir()
    (project.parent / ".gitignore").write_text("build/\n")
    verifier_workload.mkdir(parents=True)
    (project / "source.txt").write_text("source\n")
    (workload / "fixture.txt").write_text("fixture\n")
    (task_dir / "environment" / "Dockerfile").write_text(
        "FROM scratch\nCOPY workspace/ /home/user/workspace/\nWORKDIR /home/user/workspace\n"
    )
    run_script = workload / "run.sh"
    run_script.write_text("#!/bin/sh\nexit 0\n")
    run_script.chmod(0o755)
    (verifier_workload / "fixture.txt").write_text("fixture\n")
    for script_name in ("test.sh", "test_correctness.sh", "test_performance.sh"):
        script = task_dir / "tests" / script_name
        script.write_text("#!/bin/sh\nexit 0\n")
        script.chmod(0o755)
    (task_dir / "instruction.md").write_text(
        "# Optimize project\n\nBuild the source under `project/`, then run `workload/run.sh`.\n"
    )
    (task_dir / "report.md").write_text(
        "---\n"
        "schema: 1\n"
        "instance: project--workload\n"
        "status: IN_PROGRESS\n"
        "realism: PENDING\n"
        "reliability: PENDING\n"
        "integrity: PENDING\n"
        "updated: 2026-08-29T00:00:00Z\n"
        "---\n"
    )
    return task_dir


def test_minimal_wallclock_instance_passes(tmp_path: Path) -> None:
    task_dir = _write(tmp_path, _MINIMAL_WALLCLOCK)

    assert lint_task_toml(task_dir) == []


def test_invalid_report_front_matter_is_rejected(tmp_path: Path) -> None:
    task_dir = _write_format(_write(tmp_path, _MINIMAL_WALLCLOCK))
    report_path = task_dir / "report.md"
    report_path.write_text(
        report_path.read_text().replace(
            "reliability: PENDING",
            "reliability: APPROVED_WITH_LIMITATION",
        )
    )

    errors = lint_instance_format(task_dir)

    assert "invalid report.md reliability: APPROVED_WITH_LIMITATION" in errors


def test_missing_task_toml_reports_not_found(tmp_path: Path) -> None:
    errors = lint_task_toml(tmp_path)

    assert len(errors) == 1
    assert "not found" in errors[0]


def test_invalid_toml_is_reported(tmp_path: Path) -> None:
    task_dir = _write(tmp_path, "not [valid toml")

    errors = lint_task_toml(task_dir)

    assert len(errors) == 1
    assert "invalid TOML" in errors[0]


def test_stray_top_level_table_is_rejected(tmp_path: Path) -> None:
    task_dir = _write(
        tmp_path,
        _MINIMAL_WALLCLOCK + '\n[metadata]\nname = "some-instance"\n',
    )

    errors = lint_task_toml(task_dir)

    assert any("stray top-level table" in e and "metadata" in e for e in errors)


def test_empty_solution_table_is_rejected(tmp_path: Path) -> None:
    task_dir = _write(tmp_path, _MINIMAL_WALLCLOCK + "\n[solution]\n")

    errors = lint_task_toml(task_dir)

    assert any("[solution] is declared but empty" in e for e in errors)


def test_missing_task_name_is_rejected(tmp_path: Path) -> None:
    task_dir = _write(
        tmp_path,
        _MINIMAL_WALLCLOCK.replace('name = "perfrace/some-instance"', ""),
    )

    errors = lint_task_toml(task_dir)

    assert any("[task].name is required" in e for e in errors)


@pytest.mark.parametrize(
    "name",
    ['"other/some-instance"', '"some-instance"', '"perfrace/"', '"perfrace/ "', "123"],
)
def test_invalid_task_namespace_is_rejected(tmp_path: Path, name: str) -> None:
    task_dir = _write(
        tmp_path,
        _MINIMAL_WALLCLOCK.replace('"perfrace/some-instance"', name),
    )

    errors = lint_task_toml(task_dir)

    assert "[task].name must use the perfrace/<instance-id> namespace" in errors


def test_missing_perfrace_table_is_rejected(tmp_path: Path) -> None:
    task_dir = _write(
        tmp_path,
        """
schema_version = "1.3"

[task]
name = "perfrace/some-instance"

[agent]
timeout_sec = 3600

[verifier]
timeout_sec = 900

[environment]
network_mode = "no-network"
""",
    )

    errors = lint_task_toml(task_dir)

    assert errors == ["[perfrace] table is required (at minimum, [perfrace.measurement])"]


def test_stray_perfrace_subtable_is_rejected(tmp_path: Path) -> None:
    task_dir = _write(
        tmp_path,
        _MINIMAL_WALLCLOCK + '\n[perfrace.baseline]\ncommand = "run.sh"\n',
    )

    errors = lint_task_toml(task_dir)

    assert any("stray [perfrace.*] table" in e and "baseline" in e for e in errors)


def test_missing_measurement_table_is_rejected(tmp_path: Path) -> None:
    task_dir = _write(
        tmp_path,
        """
schema_version = "1.3"

[task]
name = "perfrace/some-instance"

[perfrace.llm]
model = "gpt-5.5"

[agent]
timeout_sec = 3600

[verifier]
timeout_sec = 900

[environment]
network_mode = "public"
""",
    )

    errors = lint_task_toml(task_dir)

    assert any("[perfrace.measurement] is required" in e for e in errors)


def test_llm_tokens_measurement_requires_llm_table(tmp_path: Path) -> None:
    task_dir = _write(
        tmp_path,
        """
schema_version = "1.3"

[task]
name = "perfrace/some-instance"

[perfrace.measurement]
measurement = "llm-tokens"
direction = "minimize"
unit = "total_tokens"

[agent]
timeout_sec = 3600

[verifier]
timeout_sec = 900

[environment]
network_mode = "public"
""",
    )

    errors = lint_task_toml(task_dir)

    assert errors == ['[perfrace.llm] is required when measurement == "llm-tokens"']


def test_llm_tokens_measurement_with_llm_table_passes(tmp_path: Path) -> None:
    task_dir = _write(
        tmp_path,
        """
schema_version = "1.3"

[task]
name = "perfrace/some-instance"

[perfrace.measurement]
measurement = "llm-tokens"
direction = "minimize"
unit = "total_tokens"

[perfrace.llm]
model = "gpt-5.5"

[agent]
timeout_sec = 3600

[verifier]
timeout_sec = 900

[environment]
network_mode = "public"
""",
    )

    assert lint_task_toml(task_dir) == []


def test_llm_cost_measurement_requires_pricing(tmp_path: Path) -> None:
    task_dir = _write(
        tmp_path,
        """
schema_version = "1.3"

[task]
name = "perfrace/some-instance"

[perfrace.measurement]
measurement = "llm-cost"
direction = "minimize"
unit = "USD"

[perfrace.llm]
model = "gpt-5.5"

[agent]
timeout_sec = 3600

[verifier]
timeout_sec = 900

[environment]
network_mode = "public"
""",
    )

    assert lint_task_toml(task_dir) == [
        '[perfrace.llm.pricing] is required when measurement == "llm-cost"'
    ]


def test_wallclock_measurement_does_not_require_llm_table(tmp_path: Path) -> None:
    task_dir = _write(tmp_path, _MINIMAL_WALLCLOCK)

    assert lint_task_toml(task_dir) == []


def test_invalid_network_mode_is_caught_via_harbor_schema(tmp_path: Path) -> None:
    task_dir = _write(
        tmp_path,
        _MINIMAL_WALLCLOCK.replace('network_mode = "no-network"', 'network_mode = "egress"'),
    )

    errors = lint_task_toml(task_dir)

    assert any("fails Harbor's TaskConfig" in e for e in errors)


def test_verifier_timeout_is_capped_at_twenty_minutes(tmp_path: Path) -> None:
    task_dir = _write(
        tmp_path,
        _MINIMAL_WALLCLOCK.replace("timeout_sec = 900", "timeout_sec = 1201"),
    )

    errors = lint_task_toml(task_dir)

    assert "[verifier].timeout_sec must be within 1200 seconds" in errors


def test_fractional_verifier_timeout_is_capped_at_twenty_minutes(tmp_path: Path) -> None:
    task_dir = _write(
        tmp_path,
        _MINIMAL_WALLCLOCK.replace("timeout_sec = 900", "timeout_sec = 1200.5"),
    )

    errors = lint_task_toml(task_dir)

    assert "[verifier].timeout_sec must be within 1200 seconds" in errors


def test_instance_format_accepts_application_and_multiple_source_trees(tmp_path: Path) -> None:
    task_dir = _write_format(_write(tmp_path, _MINIMAL_WALLCLOCK))
    workspace = task_dir / "environment" / "workspace"
    app = workspace / "app"
    app.mkdir()
    (workspace / "compiler").mkdir()
    (workspace / "workload" / "run.sh").rename(app / "run.sh")
    (task_dir / "tests" / "test_correctness.sh").unlink()
    (task_dir / "tests" / "test_performance.sh").unlink()
    (task_dir / "environment" / "Dockerfile").write_text(
        "FROM scratch AS builder\nFROM scratch\n"
        "COPY --from=builder /prepared/ /app/\nWORKDIR /app\n"
    )
    (task_dir / "instruction.md").write_text(
        "Optimize the proof verifier in `project/` and `compiler/`. Run `app/run.sh`.\n"
    )

    assert lint_instance_format(task_dir) == []


def test_instance_format_requires_package_files_and_entrypoint(tmp_path: Path) -> None:
    task_dir = _write(tmp_path, _MINIMAL_WALLCLOCK)

    errors = lint_instance_format(task_dir)

    assert "report.md is required" in errors
    assert "instruction.md is required" in errors
    assert "environment/Dockerfile is required" in errors
    assert "environment/workspace/.gitignore is required" in errors
    assert "tests/test.sh is required" in errors


@pytest.mark.parametrize("invalid", ["missing", "nested_only", "empty", "symlink", "encoding"])
def test_instance_format_requires_usable_workspace_ignore(tmp_path: Path, invalid: str) -> None:
    task_dir = _write_format(_write(tmp_path, _MINIMAL_WALLCLOCK))
    workspace = task_dir / "environment" / "workspace"
    ignore = workspace / ".gitignore"
    ignore.unlink()
    if invalid in ("nested_only", "symlink"):
        (workspace / "project" / ".gitignore").write_text("build/\n")
    if invalid == "symlink":
        ignore.symlink_to("project/.gitignore")
    elif invalid == "empty":
        ignore.write_text("")
    elif invalid == "encoding":
        ignore.write_bytes(b"\xff")

    errors = lint_instance_format(task_dir)

    assert len(errors) == 1
    assert errors[0].startswith("environment/workspace/.gitignore ")


def test_instance_format_requires_executable_verifier_entrypoint(tmp_path: Path) -> None:
    task_dir = _write_format(_write(tmp_path, _MINIMAL_WALLCLOCK))
    (task_dir / "tests" / "test.sh").chmod(0o644)

    assert "tests/test.sh must be executable" in lint_instance_format(task_dir)


def test_lint_cli_returns_zero_when_all_pass(tmp_path: Path) -> None:
    task_dir = _write_format(_write(tmp_path, _MINIMAL_WALLCLOCK))

    exit_code = lint_cli([task_dir])

    assert exit_code == 0


def test_lint_cli_returns_one_when_any_fails(tmp_path: Path) -> None:
    good = _write_format(_write(tmp_path / "good", _MINIMAL_WALLCLOCK))
    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    bad = _write_format(_write(bad_dir, _MINIMAL_WALLCLOCK + "\n[metadata]\n"))

    exit_code = lint_cli([good, bad])

    assert exit_code == 1


def test_lint_cli_defaults_to_configured_instance_root(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    instance_root = tmp_path / "external-instances"
    task_dir = _write_format(_write(instance_root / "example", _MINIMAL_WALLCLOCK))
    monkeypatch.setenv("PERFRACE_INSTANCE_ROOT", str(instance_root))

    exit_code = lint_cli()

    assert exit_code == 0
    assert f"PASS {task_dir}" in capsys.readouterr().out
