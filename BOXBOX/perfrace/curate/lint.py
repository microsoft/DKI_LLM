"""Lint a PerfRace instance package and its Harbor task configuration.

This is a stricter, error-surfacing companion to
:meth:`perfrace.run.types.PerfRaceConfig.from_task_dir`: that loader is
deliberately lenient (it swallows validation errors and tolerant of
not-yet-migrated instances, since ``report.py``/``job.py``/``verifier.py`` must
not crash on a malformed or in-progress ``task.toml``). This module is the
opposite -- it exists to be run by a human (or CI) authoring or migrating an
instance, and reports every deviation from the settled minimal schema:

    schema_version (optional, Harbor default) + [task] (required, explicit
    perfrace/ name -- PerfRace instances must not rely on Harbor's directory-name
    fallback) + [verifier] + [agent] + [environment] (all Harbor-native,
    optional) + [perfrace.measurement] (required) + [perfrace.llm]
    (required iff measurement is "llm-tokens" or "llm-cost"; the latter also
    requires [perfrace.llm.pricing]) + [solution] (optional, must not be
    declared empty).

Curation-phase-only content ([metadata], [metadata.*], [perfrace.tags],
[perfrace.correctness], [perfrace.source], [perfrace.baseline],
[perfrace.hardware], etc.) belongs in the instance's report.md, not
task.toml -- any such stray top-level or [perfrace.*] table is a lint error.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

from harbor.models.task.config import TaskConfig
from pydantic import ValidationError

from perfrace.curate.report import read_report
from perfrace.paths import resolve_instance_root
from perfrace.run.types import LlmConfig, MeasurementConfig

ALLOWED_TOP_LEVEL_KEYS = frozenset(
    {"schema_version", "task", "verifier", "agent", "environment", "perfrace", "solution"}
)
ALLOWED_PERFRACE_KEYS = frozenset({"measurement", "llm"})


def lint_instance_format(task_dir: Path) -> list[str]:
    """Check required package files and the public verification entry point."""
    errors: list[str] = []
    report_path = task_dir / "report.md"
    if not report_path.is_file():
        errors.append("report.md is required")
    else:
        try:
            read_report(report_path)
        except (OSError, TypeError, ValueError) as exc:
            errors.append(str(exc))

    for relative in (
        "instruction.md",
        "environment/Dockerfile",
        "environment/workspace/.gitignore",
    ):
        path = task_dir / relative
        if not path.is_file():
            errors.append(f"{relative} is required")
            continue
        if path.name == ".gitignore" and path.is_symlink():
            errors.append(f"{relative} must be a regular file, not a symlink")
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            errors.append(f"{relative} is unreadable: {exc}")
        else:
            if not content.strip():
                errors.append(f"{relative} must not be empty")

    entrypoint = task_dir / "tests" / "test.sh"
    if not entrypoint.is_file():
        errors.append("tests/test.sh is required")
    elif entrypoint.stat().st_mode & 0o111 == 0:
        errors.append("tests/test.sh must be executable")

    return errors


def lint_task_toml(task_dir: Path) -> list[str]:
    """Return every schema violation found in ``task_dir/task.toml``.

    An empty list means the file is fully compliant with the minimal schema.
    Never raises -- unreadable/unparsable files are reported as a single
    error, not an exception.
    """
    task_toml_path = task_dir / "task.toml"
    if not task_toml_path.is_file():
        return [f"{task_toml_path}: not found"]

    try:
        raw_text = task_toml_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        return [f"{task_toml_path}: unreadable: {exc}"]

    try:
        data = tomllib.loads(raw_text)
    except tomllib.TOMLDecodeError as exc:
        return [f"{task_toml_path}: invalid TOML: {exc}"]

    errors: list[str] = []

    stray_top_level = set(data) - ALLOWED_TOP_LEVEL_KEYS
    if stray_top_level:
        errors.append(
            f"stray top-level table(s) {sorted(stray_top_level)} -- only "
            f"{sorted(ALLOWED_TOP_LEVEL_KEYS)} are allowed; curation-phase "
            f"content (e.g. [metadata]) belongs in report.md"
        )

    if "solution" in data and not data["solution"]:
        errors.append("[solution] is declared but empty -- drop it entirely if unused")

    # Harbor's own schema. Also catches drift like invalid enum values
    # (e.g. network_mode = "egress", never a valid NetworkMode) that a
    # top-level-keys-only check would miss.
    try:
        TaskConfig.model_validate_toml(raw_text)
    except Exception as exc:  # noqa: BLE001 - surface any Harbor-side rejection verbatim
        errors.append(f"fails Harbor's TaskConfig.model_validate_toml(): {exc}")

    task_table = data.get("task")
    if not isinstance(task_table, dict) or not task_table.get("name"):
        errors.append(
            "[task].name is required -- PerfRace instances must declare it "
            "explicitly rather than relying on Harbor's directory-name fallback"
        )
    else:
        task_name = task_table["name"]
        if (
            not isinstance(task_name, str)
            or not task_name.startswith("perfrace/")
            or not task_name.removeprefix("perfrace/").strip()
        ):
            errors.append("[task].name must use the perfrace/<instance-id> namespace")

    verifier_table = data.get("verifier")
    if isinstance(verifier_table, dict):
        verifier_timeout = verifier_table.get("timeout_sec")
        if (
            isinstance(verifier_timeout, (int, float))
            and not isinstance(verifier_timeout, bool)
            and verifier_timeout > 1200
        ):
            errors.append("[verifier].timeout_sec must be within 1200 seconds")

    perfrace = data.get("perfrace")
    if not isinstance(perfrace, dict):
        errors.append("[perfrace] table is required (at minimum, [perfrace.measurement])")
        return errors

    stray_perfrace = set(perfrace) - ALLOWED_PERFRACE_KEYS
    if stray_perfrace:
        errors.append(
            f"stray [perfrace.*] table(s) {sorted(stray_perfrace)} -- only "
            f"{sorted(ALLOWED_PERFRACE_KEYS)} are allowed; [perfrace.baseline]/"
            f"[perfrace.correctness]/[perfrace.tags]/[perfrace.source]/"
            f"[perfrace.hardware] etc. belong in report.md"
        )

    measurement_data = perfrace.get("measurement")
    measurement: MeasurementConfig | None = None
    if measurement_data is None:
        errors.append("[perfrace.measurement] is required")
    else:
        try:
            measurement = MeasurementConfig.model_validate(measurement_data)
        except ValidationError as exc:
            errors.append(f"[perfrace.measurement] fails to validate: {exc}")

    llm_data = perfrace.get("llm")
    requires_pricing = measurement is not None and measurement.measurement == "llm-cost"
    llm: LlmConfig | None = None
    if llm_data is None:
        if measurement is not None and measurement.measurement == "llm-tokens":
            errors.append('[perfrace.llm] is required when measurement == "llm-tokens"')
        elif measurement is not None and measurement.measurement == "llm-cost":
            errors.append('[perfrace.llm] is required when measurement == "llm-cost"')
    else:
        try:
            llm = LlmConfig.model_validate(llm_data)
        except ValidationError as exc:
            errors.append(f"[perfrace.llm] fails to validate: {exc}")
    if requires_pricing and (llm is None or llm.pricing is None):
        errors.append('[perfrace.llm.pricing] is required when measurement == "llm-cost"')

    return errors


def lint_cli(paths: list[Path] | None = None) -> int:
    """Lint explicit directories or every task under the resolved instance root.

    Returns the process exit code (0 if every instance passes, 1 otherwise)
    so both the standalone script and the ``perfrace lint`` subcommand can
    share one implementation.
    """
    if paths:
        task_dirs = paths
    else:
        task_dirs = sorted(p.parent for p in resolve_instance_root().glob("**/task.toml"))

    failed = 0
    for task_dir in task_dirs:
        errors = [*lint_task_toml(task_dir), *lint_instance_format(task_dir)]
        if errors:
            failed += 1
            print(f"FAIL {task_dir}")
            for error in errors:
                print(f"  - {error}")
        else:
            print(f"PASS {task_dir}")

    print(f"\n{len(task_dirs) - failed}/{len(task_dirs)} instances pass")
    return 1 if failed else 0
