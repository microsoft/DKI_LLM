from __future__ import annotations

import asyncio
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from harbor.environments.base import ExecResult

from boxbox.terminus_boxbox.kernel import KernelState, lifecycle, validation
from perfrace.installed.terminus_boxbox import TerminusBoxBoxAgent


def test_runtime_dependency_pins_include_transitive_extras(monkeypatch) -> None:
    distributions = {
        "harbor": ("0.20.0", ["shared>=2", "litellm[transport]"]),
        "litellm": ("1.0", ["shared>=2", "transport==3; extra == 'transport'"]),
        "tenacity": ("9.0", ["unsupported; python_version < '3.0'"]),
        "shared": ("2.1", []),
        "transport": ("3", []),
    }

    def distribution(name):
        version, requires = distributions[name]
        return SimpleNamespace(version=version, requires=requires)

    monkeypatch.setattr(validation.importlib.metadata, "distribution", distribution)
    assert validation.dependency_versions() == {
        name: version for name, (version, _) in distributions.items()
    }
    distributions["shared"] = ("1.0", [])
    with pytest.raises(RuntimeError, match="violates shared"):
        validation.dependency_versions()


def test_validation_sources_preserve_local_framework_without_installed_harness(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(validation.shutil, "which", lambda _: "/bin/true")
    source = tmp_path / "environment"
    monkeypatch.setattr(validation, "VALIDATION_DIR", str(source))
    manifest = validation.prepare_sources(source)
    interpreter = source / "venv/bin/python"
    interpreter.parent.mkdir(parents=True)
    interpreter.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n')
    interpreter.chmod(0o755)
    support = source / "support"

    assert (support / "harbor/agents/terminus_2/terminus_2.py").is_file()
    assert (support / "boxbox/terminus_boxbox/kernel/interfaces.py").is_file()
    assert not (support / "boxbox/terminus_boxbox/terminus").exists()
    assert not (support / "harness").exists()
    assert not list(support.rglob("*.pyc"))
    assert "harbor" in manifest["dependencies"]
    requirements = (source / "requirements.txt").read_text()
    assert "\nharbor==" not in "\n" + requirements
    assert "litellm==" in requirements
    candidate = tmp_path / "selected-harness"
    shutil.copytree(
        Path("boxbox/terminus_boxbox/terminus"), candidate,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    probe = subprocess.run(
        [str(source / "python"), "--harness", str(candidate), "-c", (
            "from pathlib import Path; import harness.boxbox, harness.validation; "
            "assert Path(harness.boxbox.__file__).resolve() == Path.cwd() / 'boxbox.py'; "
            "assert Path(harness.validation.__file__).resolve() == Path.cwd() / 'validation.py'; "
            "runtime = object.__new__(harness.boxbox.TerminusBoxBox); "
            "runtime._system_prompt = 'offline check'; "
            "runtime._pending_chat_state = {'messages': [{'role': 'system', 'content': 'old'}]}; "
            "runtime._review_feedback_ready = True; "
            "runtime._boxbox_enabled = True; runtime._review_eligible = False; "
            "assert '.runtime/review-feedback.txt' in runtime.prepare_resume('Continue target research.'); "
            "assert runtime._review_feedback_ready is False"
        )],
        cwd=candidate,
        capture_output=True, text=True, timeout=30, check=False,
    )
    assert probe.returncode == 0, probe.stderr
    with pytest.raises(FileExistsError):
        validation.prepare_sources(source)


def test_validation_python_selects_worktrees_without_shadowing_framework(
    tmp_path: Path, monkeypatch,
) -> None:
    source = tmp_path / "validation"
    monkeypatch.setattr(validation, "VALIDATION_DIR", str(source))
    monkeypatch.setattr(validation.shutil, "which", lambda _: "/bin/true")
    validation.prepare_sources(source)
    python = source / "venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n')
    python.chmod(0o755)
    cwd = tmp_path / "unrelated"
    cwd.mkdir()
    (cwd / "boxbox.py").write_text('raise AssertionError("cwd shadowed framework")\n')
    for revision in ("baseline", "candidate"):
        worktree = tmp_path / revision
        package = worktree / "harness"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text(f"revision = {revision!r}\n")
        (worktree / "boxbox.py").write_text(
            'raise AssertionError("worktree shadowed framework")\n'
        )
        probe = subprocess.run(
            [str(source / "python"), "-c", (
                "import json, harness, boxbox; "
                "print(json.dumps([harness.revision, harness.__file__, boxbox.__file__]))"
            )],
            cwd=cwd, env={**os.environ, "PYTHONPATH": str(worktree)},
            capture_output=True, text=True, timeout=30, check=False,
        )
        assert probe.returncode == 0, probe.stderr
        actual_revision, harness_file, framework_file = json.loads(probe.stdout)
        assert actual_revision == revision
        assert Path(harness_file) == package / "__init__.py"
        assert Path(framework_file) == source / "support/boxbox/__init__.py"


@pytest.fixture
def validation_launcher(tmp_path, monkeypatch):
    directory = tmp_path / "validation"
    monkeypatch.setattr(validation, "VALIDATION_DIR", str(directory))
    interpreter = directory / "venv/bin/python"
    interpreter.parent.mkdir(parents=True)
    interpreter.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n')
    interpreter.chmod(0o755)
    framework = directory / "support/boxbox"
    framework.mkdir(parents=True)
    (framework / "__init__.py").write_text("identity = 'fixed-framework'\n")
    launcher = directory / "python"
    validation.write_launcher(launcher)
    return launcher


def test_validation_python_finds_the_adjacent_harness_from_an_unrelated_directory(
    tmp_path, validation_launcher,
):
    package = validation_launcher.parent.parent / "harness"
    package.mkdir()
    (package / "__init__.py").write_text("identity = 'live-harness'\n")
    cwd = tmp_path / "unrelated"
    cwd.mkdir()
    (cwd / "harness.py").write_text('raise AssertionError("cwd shadowed harness")\n')
    probe = subprocess.run(
        [str(validation_launcher), "-c", "import harness; print(harness.identity)"],
        cwd=cwd, env={**os.environ, "PYTHONPATH": ""},
        capture_output=True, text=True, timeout=30, check=False,
    )
    assert probe.returncode == 0, probe.stderr
    assert probe.stdout.strip() == "live-harness"


@pytest.mark.parametrize("invocation", ["script", "stdin", "command", "module"])
def test_explicit_harness_selects_whole_package_before_experiment_imports(
    tmp_path, validation_launcher, invocation,
):
    packages = [tmp_path / "baseline source", tmp_path / "active/harness"]
    program = (
        "import json, sys, harness, harness.validation, boxbox; "
        "from pathlib import Path; "
        "print(json.dumps([harness.identity, harness.validation.identity, "
        "str(Path(harness.__file__).resolve().parent), boxbox.identity, sys.argv[-1]]))"
    )
    for name, package in zip(("baseline", "candidate"), packages, strict=True):
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("from .agent import identity\n")
        (package / "agent.py").write_text(f"identity = {name!r}\n")
        (package / "validation.py").write_text("from .agent import identity\n")
        (package / "boxbox.py").write_text("raise AssertionError('shadowed framework')\n")
        (package / "probe.py").write_text(program)
    script = tmp_path / "check.py"
    script.write_text(program)
    arguments = {
        "script": [str(script)], "stdin": ["-"],
        "command": ["-c", program], "module": ["-m", "harness.probe"],
    }[invocation]
    for name, package in zip(("baseline", "candidate"), packages, strict=True):
        probe = subprocess.run(
            [str(validation_launcher), "--harness", str(package), *arguments, "experiment-arg"],
            cwd=packages[1], env={**os.environ, "PYTHONPATH": str(packages[1].parent)},
            input=program if invocation == "stdin" else None,
            capture_output=True, text=True, timeout=30,
        )
        assert probe.returncode == 0, probe.stderr
        assert json.loads(probe.stdout) == [name, name, str(package), "fixed-framework", "experiment-arg"]
        record = json.loads(probe.stderr.removeprefix("HARNESS_SOURCE "))
        assert record["path"] == str(package)
        assert record["commit"] is None
        assert len(record["sha256"]) == 64


@pytest.mark.parametrize("failure", ["argument", "missing", "not_package", "import", "submodule"])
def test_explicit_harness_never_falls_back_to_active_candidate(
    tmp_path, validation_launcher, failure,
):
    active = tmp_path / "active/harness"
    active.mkdir(parents=True)
    (active / "__init__.py").write_text("identity = 'wrong-candidate'\n")
    (active / "agent.py").write_text("identity = 'wrong-candidate'\n")
    selected = tmp_path / "baseline"
    if failure not in {"argument", "missing"}:
        selected.mkdir()
    if failure in {"import", "submodule"}:
        (selected / "__init__.py").write_text(
            "raise RuntimeError('broken baseline')\n" if failure == "import" else ""
        )
    marker = tmp_path / "executed"
    program = f"import harness.agent; from pathlib import Path; Path({str(marker)!r}).touch()"
    arguments = ["--harness"]
    if failure != "argument":
        arguments += [str(selected), "-c", program]
    probe = subprocess.run(
        [str(validation_launcher), *arguments],
        env={**os.environ, "PYTHONPATH": str(active.parent)}, cwd=active,
        capture_output=True, text=True, timeout=30,
    )
    assert probe.returncode != 0
    assert not marker.exists()
    if failure == "import":
        assert "broken baseline" in probe.stderr
    elif failure == "submodule":
        assert "harness.agent" in probe.stderr


def test_explicit_harness_records_uncommitted_source_and_preserves_exit_status(
    tmp_path, validation_launcher,
):
    source = tmp_path / "baseline"
    source.mkdir()
    module = source / "__init__.py"
    module.write_text("value = 1\n")
    for args in (["init", "-q"], ["add", "."], [
        "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "baseline",
    ]):
        subprocess.run(["git", "-C", str(source), *args], check=True)
    commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    fingerprints = []
    for value in (1, 2):
        module.write_text(f"value = {value}\n")
        probe = subprocess.run(
            [str(validation_launcher), "--harness", str(source), "-c",
             "import harness; print(harness.value); raise SystemExit(7)"],
            capture_output=True, text=True, timeout=30,
        )
        assert probe.returncode == 7
        assert probe.stdout.strip() == str(value)
        record = json.loads(probe.stderr.removeprefix("HARNESS_SOURCE "))
        assert record["commit"] == commit
        fingerprints.append(record["sha256"])
    assert fingerprints[0] != fingerprints[1]


@pytest.mark.parametrize("task_venv_active", [False, True])
def test_validation_python_preserves_environment_command_selection(
    tmp_path: Path, monkeypatch, task_venv_active: bool,
) -> None:
    source = tmp_path / "validation"
    monkeypatch.setattr(validation, "VALIDATION_DIR", str(source))
    interpreter = source / "venv/bin/python"
    interpreter.parent.mkdir(parents=True)
    interpreter.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n')
    interpreter.chmod(0o755)
    validation.write_launcher(source / "python")

    task_bin = tmp_path / "task/bin"
    task_bin.mkdir(parents=True)
    task_python = task_bin / "python"
    task_python.write_text("#!/bin/sh\nprintf 'task-interpreter\\n'\n")
    task_python.chmod(0o755)
    variables = {**os.environ, "PATH": f"{task_bin}{os.pathsep}{os.environ['PATH']}"}
    variables.pop("VIRTUAL_ENV", None)
    if task_venv_active:
        variables["VIRTUAL_ENV"] = str(task_bin.parent)

    probe = subprocess.run(
        [str(source / "python"), "-c", (
            "import json, os, subprocess, sys; "
            "child = subprocess.check_output("
            "['python', '-c', 'import sys; print(sys.executable)'], "
            "stdin=subprocess.DEVNULL, text=True).strip(); "
            "print(json.dumps({'interpreter': sys.executable, 'child': child, "
            "'path': os.environ['PATH'], 'virtual_env': os.getenv('VIRTUAL_ENV')}))"
        )],
        env=variables, capture_output=True, text=True, timeout=30, check=True,
    )
    actual = json.loads(probe.stdout)
    assert actual["interpreter"] == sys.executable
    assert actual["child"] == "task-interpreter"
    assert actual["path"] == variables["PATH"]
    assert actual["virtual_env"] == variables.get("VIRTUAL_ENV")


@pytest.mark.parametrize("select_harness", [False, True])
@pytest.mark.parametrize("inherited_safe_path", [False, True])
def test_validation_import_isolation_does_not_change_task_python_imports(
    tmp_path, validation_launcher, select_harness, inherited_safe_path,
):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "task_module.py").write_text("value = 'task-local-module'\n")
    package = tmp_path / "selected"
    package.mkdir()
    (package / "__init__.py").write_text("")
    child = (
        "import importlib.util, json, sys; "
        "spec = importlib.util.find_spec('task_module'); "
        "print(json.dumps({'safe_path': sys.flags.safe_path, "
        "'task_module_visible': spec is not None}))"
    )
    program = (
        "import importlib.util, json, os, subprocess, sys; "
        f"child = subprocess.check_output([sys.executable, '-c', {child!r}], text=True); "
        "print(json.dumps({'safe_path': sys.flags.safe_path, "
        "'task_module_visible': importlib.util.find_spec('task_module') is not None, "
        "'inherited_policy': os.environ.get('PYTHONSAFEPATH'), 'child': json.loads(child)}))"
    )
    variables = dict(os.environ)
    variables.pop("PYTHONSAFEPATH", None)
    variables.pop("PYTHONPATH", None)
    if inherited_safe_path:
        variables["PYTHONSAFEPATH"] = "1"
    arguments = ["--harness", str(package)] if select_harness else []
    probe = subprocess.run(
        [str(validation_launcher), *arguments, "-c", program],
        cwd=workspace, env=variables, capture_output=True, text=True, timeout=30,
        check=True,
    )
    actual = json.loads(probe.stdout)
    assert actual["safe_path"] is True
    assert actual["task_module_visible"] is False
    assert actual["inherited_policy"] == ("1" if inherited_safe_path else None)
    assert actual["child"] == {
        "safe_path": inherited_safe_path,
        "task_module_visible": not inherited_safe_path,
    }


def test_restored_agent_refreshes_worktree_selection_without_reinstalling(
    tmp_path: Path, monkeypatch,
) -> None:
    validation_dir = tmp_path / "validation"
    launcher = validation_dir / "python"
    monkeypatch.setattr(validation, "VALIDATION_DIR", str(validation_dir))
    monkeypatch.setattr(validation, "VALIDATION_PYTHON", str(launcher))
    python = validation_dir / "venv/bin/python"
    python.parent.mkdir(parents=True)
    interpreter = f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n'
    python.write_text(interpreter)
    python.chmod(0o755)
    dependencies = validation_dir / "requirements.txt"
    dependencies.write_text("captured dependency versions\n")
    for revision in ("captured", "baseline", "candidate"):
        package = tmp_path / revision / "harness"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text(f"revision = {revision!r}\n")
    # The captured launcher ignores the worktree requested by the caller.
    launcher.write_text(
        f"#!/bin/sh\nexport PYTHONPATH={shlex.quote(str(tmp_path / 'captured'))}\n"
        f'exec {shlex.quote(str(python))} "$@"\n'
    )
    launcher.chmod(0o755)

    def imported_revision(revision):
        return subprocess.check_output(
            [str(launcher), "-c", "import harness; print(harness.revision)"],
            cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(tmp_path / revision)},
            text=True, timeout=30,
        ).strip()

    assert imported_revision("baseline") == "captured"

    async def upload_file(*, source_path, target_path):
        shutil.copy2(source_path, target_path)

    environment = SimpleNamespace(
        task_env_config=SimpleNamespace(workdir="/workspace"),
        upload_file=upload_file,
        exec=AsyncMock(return_value=ExecResult(return_code=0, stdout="", stderr="")),
    )
    runtime = SimpleNamespace(setup=AsyncMock())
    agent = TerminusBoxBoxAgent(logs_dir=tmp_path / "logs", model_name="openai/test")
    agent._kernel = SimpleNamespace(state=KernelState.REVIEW_READY, active_runtime=runtime)
    asyncio.run(agent.setup(environment))

    assert imported_revision("baseline") == "baseline"
    assert imported_revision("candidate") == "candidate"
    # The saved support tree has no new launcher module; the refreshed entry
    # point must select sources without importing anything from that tree.
    selected = tmp_path / "baseline/harness"
    probe = subprocess.run(
        [str(launcher), "--harness", str(selected), "-c",
         "import harness; print(harness.revision)"],
        env={**os.environ, "PYTHONPATH": str(tmp_path / "candidate")},
        capture_output=True, text=True, timeout=30, check=True,
    )
    assert probe.stdout.strip() == "baseline"
    assert json.loads(probe.stderr.removeprefix("HARNESS_SOURCE "))["path"] == str(selected)
    assert python.read_text() == interpreter
    assert dependencies.read_text() == "captured dependency versions\n"
    runtime.setup.assert_awaited_once_with(environment)


def test_restored_agent_stops_when_launcher_refresh_fails(tmp_path: Path) -> None:
    environment = SimpleNamespace(
        task_env_config=SimpleNamespace(workdir="/workspace"),
        upload_file=AsyncMock(),
        exec=AsyncMock(return_value=ExecResult(
            return_code=1, stdout="", stderr="cannot secure launcher",
        )),
    )
    runtime = SimpleNamespace(setup=AsyncMock())
    agent = TerminusBoxBoxAgent(logs_dir=tmp_path / "logs", model_name="openai/test")
    agent._kernel = SimpleNamespace(state=KernelState.REVIEW_READY, active_runtime=runtime)

    with pytest.raises(RuntimeError, match="cannot secure launcher"):
        asyncio.run(agent.setup(environment))
    runtime.setup.assert_not_awaited()


@pytest.mark.parametrize("user", ["task-user", 1201, None])
@pytest.mark.parametrize("failure", [None, "install", "import"])
def test_setup_checks_the_candidate_as_reviewer_and_reports_failures(
    tmp_path: Path, monkeypatch, failure: str | None, user,
) -> None:
    def prepare(destination):
        destination.mkdir()
        return {"python": "3.13.13"}

    monkeypatch.setattr(validation, "prepare_sources", prepare)
    environment = SimpleNamespace(default_user=user, exec=AsyncMock(), upload_dir=AsyncMock())
    success = ExecResult(stdout="ok", stderr="", return_code=0)
    failed = ExecResult(stdout="", stderr="dependency failure", return_code=1)
    environment.exec.side_effect = [
        success,
        failed if failure == "install" else success,
        failed if failure == "import" else success,
    ]

    if failure:
        with pytest.raises(RuntimeError, match="failed; see validation-environment"):
            asyncio.run(validation.setup(environment, logs=tmp_path))
        logfile = "install.log" if failure == "install" else "check.log"
        assert "dependency failure" in (tmp_path / "validation-environment" / logfile).read_text()
    else:
        asyncio.run(validation.setup(environment, logs=tmp_path))
        check = environment.exec.await_args_list[-1]
        assert check.kwargs["user"] == user
        assert check.kwargs["cwd"] == "/opt/boxbox/harness"
        assert "from harness.boxbox import TerminusBoxBox" in check.args[0]
    assert environment.exec.await_count == (2 if failure == "install" else 3)


@pytest.mark.parametrize("user", ["task-user", 1201, None])
def test_harness_ownership_uses_the_task_users_actual_uid_and_gid(user):
    environment = SimpleNamespace(default_user=user, exec=AsyncMock(side_effect=[
        ExecResult(return_code=0, stdout="1201\n1402\n"),
        ExecResult(return_code=0),
    ]))
    asyncio.run(lifecycle.prepare_harness_permissions(environment))
    identify, assign = environment.exec.await_args_list
    assert identify.kwargs["user"] == user
    assert assign.kwargs["user"] == "root"
    assert assign.args[0] == "chown -R 1201:1402 /opt/boxbox/harness"


@pytest.mark.parametrize("failure", ["identity", "malformed", "ownership"])
def test_harness_permission_errors_stop_setup(failure):
    environment = SimpleNamespace(default_user="task-user", exec=AsyncMock(side_effect=[
        ExecResult(return_code=int(failure == "identity"),
                   stdout="bad identity" if failure == "malformed" else "1201\n1402\n"),
        ExecResult(return_code=1, stderr="cannot assign ownership"),
    ]))
    with pytest.raises(RuntimeError, match="ownership|UID and GID"):
        asyncio.run(lifecycle.prepare_harness_permissions(environment))
    assert environment.exec.await_count == (2 if failure == "ownership" else 1)
