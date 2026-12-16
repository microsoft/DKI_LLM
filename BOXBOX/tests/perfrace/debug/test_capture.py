from __future__ import annotations

import asyncio
import hashlib
import io
import json
import shutil
import tarfile
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from harbor.agents.factory import AgentFactory
from harbor.environments.docker.docker import DockerEnvironment
from harbor.models.task.config import TaskConfig as TaskDefinition
from harbor.models.trial.config import AgentConfig, TaskConfig, TrialConfig, VerifierConfig
from harbor.models.trial.paths import TrialPaths

from boxbox.terminus_boxbox.kernel import KernelState
from perfrace.debug import capture as capture_module
from perfrace.debug.agent import wrap
from perfrace.run.snapshots import command
from perfrace.run.trial import CheckpointTrial


@pytest.fixture
def docker(monkeypatch):
    engine = SimpleNamespace(
        mounts=[], paused=False, events=[], commands=[], commit=AsyncMock(),
    )
    engine.environment = SimpleNamespace(
        resolve_service_container_id=AsyncMock(return_value="main"),
    )

    async def pause(container, *, paused):
        assert container == "main"
        engine.paused = paused
        engine.events.append("pause" if paused else "unpause")

    async def run(*args):
        engine.commands.append(args)
        if args[:2] == ("docker", "inspect"):
            return json.dumps(engine.mounts)
        if args[:3] == ("docker", "image", "inspect"):
            return "sha256:" + "a" * 64
        if args[:2] == ("docker", "commit"):
            assert engine.paused
            return await engine.commit(*args[2:])
        if args[:2] == ("tar", "--create"):
            assert engine.paused
        return await command(*args)

    engine.remove = AsyncMock()
    monkeypatch.setattr(capture_module, "_set_container_paused", pause)
    monkeypatch.setattr(capture_module, "command", run)
    monkeypatch.setattr(capture_module, "remove_snapshot", engine.remove)
    return engine


def read_manifest(destination):
    return json.loads((destination / "manifest.json").read_text())


def archive_files(path: Path) -> dict[str, bytes]:
    with tarfile.open(path) as archive:
        return {
            member.name: archive.extractfile(member).read()
            for member in archive.getmembers()
            if member.isfile()
        }


def test_capture_preserves_files_and_boundary_without_recursive_archives(tmp_path, docker):
    logs = tmp_path / "agent"
    (logs / ".git").mkdir(parents=True)
    (logs / ".git/HEAD").write_text("ref: refs/heads/main\n")
    script = logs / "probe.sh"
    script.write_text("exit 0\n")
    script.chmod(0o755)
    (logs / "link").symlink_to("probe.sh")
    previous = logs / "transitions/0001/capture"
    previous.mkdir(parents=True)
    (previous / "large.tar").write_bytes(b"do not copy prior captures")
    api_log = tmp_path / "calls.jsonl"
    api_log.write_text("first call\n")
    judge = tmp_path / "checkpoints"
    judge.mkdir()
    (judge / "measurement.json").write_text('{"value": 2}')
    destination = logs / "transitions/0002/capture"
    docker.mounts = [
        {"Type": "bind", "Source": str(logs), "Destination": "/logs/agent", "RW": True},
        {
            "Type": "bind",
            "Source": str(api_log),
            "Destination": "/logs/model-calls.jsonl",
            "RW": False,
        },
    ]
    state = {"state": "REVIEW_READY", "sequence": 2, "runtime": {"messages": ["history"]}}

    assert asyncio.run(
        capture_module.capture(
            docker.environment,
            destination,
            state=state,
            evidence={"judge": judge},
            exclude=[previous],
        )
    )
    manifest = read_manifest(destination)
    assert manifest["status"] == "ready"
    assert docker.events == ["pause", "unpause"]
    assert not docker.paused
    docker.remove.assert_not_awaited()
    docker.commit.assert_awaited_once_with(
        "--pause=false",
        "--change", 'LABEL com.docker.compose.project="" com.docker.compose.service=""',
        "main", manifest["image"]["tag"],
    )
    assert manifest["image"]["id"] == "sha256:" + "a" * 64
    assert json.loads((destination / manifest["state"]["path"]).read_text()) == state
    assert [mount["read_only"] for mount in manifest["mounts"]] == [False, True]
    for record in [manifest["state"], *manifest["mounts"], *manifest["evidence"].values()]:
        payload = (destination / record["path"]).read_bytes()
        assert record["sha256"] == hashlib.sha256(payload).hexdigest()
        assert record["size_bytes"] == len(payload)
    archive_path = destination / manifest["mounts"][0]["path"]
    entries = archive_files(archive_path)
    assert entries["agent/.git/HEAD"] == b"ref: refs/heads/main\n"
    assert entries["agent/probe.sh"] == b"exit 0\n"
    with tarfile.open(archive_path) as archive:
        assert not any("/capture" in name for name in archive.getnames())
        assert archive.getmember("agent/probe.sh").mode == 0o755
        assert archive.getmember("agent/link").issym()
    api_log.write_text("first call\nfuture call\n")
    state["runtime"]["messages"].append("future message")
    assert archive_files(destination / manifest["mounts"][1]["path"]) == {
        "calls.jsonl": b"first call\n",
    }
    assert "future message" not in (destination / "state.json").read_text()
    assert archive_files(destination / manifest["evidence"]["judge"]["path"]) == {
        "checkpoints/measurement.json": b'{"value": 2}',
    }
    before = (destination / "manifest.json").read_bytes()
    with pytest.raises(FileExistsError):
        asyncio.run(capture_module.capture(docker.environment, destination, state={}))
    assert (destination / "manifest.json").read_bytes() == before


@pytest.mark.parametrize("failure", ["image", "mounts", "manifest"])
def test_failed_capture_removes_partial_data_and_image(tmp_path, docker, monkeypatch, failure):
    destination = tmp_path / "capture"
    if failure == "image":
        docker.commit.side_effect = OSError("image failed")
    elif failure == "mounts":
        docker.mounts = [
            {
                "Type": "bind",
                "Source": str(tmp_path / "missing"),
                "Destination": "/data",
                "RW": True,
            }
        ]
    else:
        write_json = capture_module.write_json

        def write(path, value):
            if value.get("status") == "ready":
                raise OSError("disk full")
            write_json(path, value)

        monkeypatch.setattr(capture_module, "write_json", write)
    assert not asyncio.run(capture_module.capture(docker.environment, destination, state={}))
    manifest = read_manifest(destination)
    assert manifest["status"] == "failed"
    assert manifest["errors"][0]["stage"] == failure
    assert not docker.paused
    docker.remove.assert_awaited_once_with(manifest["image"]["tag"])
    assert list(destination.iterdir()) == [destination / "manifest.json"]


def test_unsupported_mount_fails_instead_of_omitting_state(tmp_path, docker):
    docker.mounts = [{"Type": "tmpfs", "Destination": "/data"}]
    destination = tmp_path / "capture"
    assert not asyncio.run(capture_module.capture(docker.environment, destination, state={}))
    assert read_manifest(destination)["status"] == "failed"
    assert not docker.paused
    docker.commit.assert_not_awaited()


@pytest.mark.parametrize("cancel", [False, True])
def test_capture_timeout_and_cancellation_clean_up(tmp_path, docker, monkeypatch, cancel):
    entered = asyncio.Event()
    cancelled = []
    docker.mounts = [{"Type": "bind", "Source": str(tmp_path), "Destination": "/data", "RW": True}]
    destination = tmp_path / "capture"

    async def archive(*args, **kwargs):
        try:
            entered.set()
            await asyncio.Future()
        finally:
            cancelled.append(True)

    monkeypatch.setattr(capture_module, "_archive", archive)
    monkeypatch.setattr(capture_module, "_file_record", AsyncMock(return_value={}))

    async def exercise():
        task = asyncio.create_task(
            capture_module.capture(
                docker.environment,
                destination,
                state={},
                timeout_sec=10 if cancel else 0.02,
            )
        )
        if cancel:
            await entered.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            assert not await task

    asyncio.run(exercise())
    assert cancelled == [True]
    assert not docker.paused
    docker.remove.assert_awaited_once()
    assert read_manifest(destination)["status"] == ("cancelled" if cancel else "failed")


def test_unpause_failure_is_fatal_and_never_publishes_ready(tmp_path, docker, monkeypatch):
    pause = capture_module._set_container_paused

    async def cannot_resume(container, *, paused):
        if not paused:
            raise OSError("daemon unavailable")
        await pause(container, paused=paused)

    monkeypatch.setattr(capture_module, "_set_container_paused", cannot_resume)
    destination = tmp_path / "capture"
    with pytest.raises(RuntimeError, match="could not resume"):
        asyncio.run(capture_module.capture(docker.environment, destination, state={}))
    assert read_manifest(destination)["status"] == "failed"
    assert read_manifest(destination)["errors"][0]["stage"] == "unpause"
    docker.remove.assert_awaited_once()


def test_cancellation_waits_for_unpause(tmp_path, docker, monkeypatch):
    entered, release = asyncio.Event(), asyncio.Event()
    pause = capture_module._set_container_paused

    async def slow_unpause(container, *, paused):
        if not paused:
            entered.set()
            await release.wait()
        await pause(container, paused=paused)

    monkeypatch.setattr(capture_module, "_set_container_paused", slow_unpause)
    destination = tmp_path / "capture"

    async def exercise():
        task = asyncio.create_task(
            capture_module.capture(docker.environment, destination, state={})
        )
        await entered.wait()
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(exercise())
    assert not docker.paused
    assert read_manifest(destination)["status"] == "cancelled"
    docker.remove.assert_awaited_once()


def test_cancellation_waits_for_image_creation_before_cleanup(tmp_path, docker):
    entered, release = asyncio.Event(), asyncio.Event()
    events = []

    async def commit(*args):
        entered.set()
        await release.wait()
        events.append("image created")

    async def remove(tag):
        events.append("image removed")

    docker.commit.side_effect = commit
    docker.remove.side_effect = remove
    destination = tmp_path / "capture"

    async def exercise():
        task = asyncio.create_task(
            capture_module.capture(docker.environment, destination, state={})
        )
        await entered.wait()
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(exercise())
    assert events == ["image created", "image removed"]
    assert not docker.paused
    assert read_manifest(destination)["status"] == "cancelled"


def test_directory_creation_failure_never_pauses_container(tmp_path, docker):
    parent = tmp_path / "not-a-directory"
    parent.write_text("keep this file")
    assert not asyncio.run(
        capture_module.capture(docker.environment, parent / "capture", state={})
    )
    assert not docker.events
    docker.commit.assert_not_awaited()


def test_invalid_state_fails_before_pausing_container(tmp_path, docker):
    destination = tmp_path / "capture"
    assert not asyncio.run(
        capture_module.capture(
            docker.environment,
            destination,
            state={"non_json": object()},
        )
    )
    assert read_manifest(destination)["status"] == "failed"
    assert not docker.events


def test_image_cleanup_failure_records_retained_image_reference(tmp_path, docker):
    docker.mounts = [
        {"Type": "bind", "Source": str(tmp_path / "missing"), "Destination": "/data", "RW": True}
    ]
    docker.remove.side_effect = OSError("image is busy")
    destination = tmp_path / "capture"
    assert not asyncio.run(capture_module.capture(docker.environment, destination, state={}))
    manifest = read_manifest(destination)
    assert manifest["status"] == "failed"
    assert [error["stage"] for error in manifest["errors"]] == ["mounts", "image_cleanup"]
    assert manifest["image"]["tag"] == docker.commit.await_args.args[-1]
    assert not docker.paused


def test_interrupted_image_creation_cleanup_is_bounded(tmp_path, docker, monkeypatch):
    entered = asyncio.Event()
    cancelled = []
    monkeypatch.setattr(capture_module, "CLEANUP_TIMEOUT_SEC", 0.03)

    async def commit(*args):
        try:
            entered.set()
            await asyncio.Future()
        finally:
            cancelled.append(True)

    docker.commit.side_effect = commit
    destination = tmp_path / "capture"

    async def exercise():
        task = asyncio.create_task(
            capture_module.capture(docker.environment, destination, state={})
        )
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1)

    asyncio.run(exercise())
    assert cancelled == [True]
    assert not docker.paused
    manifest = read_manifest(destination)
    assert manifest["status"] == "cancelled"
    assert any(error["stage"] == "image_creation_cleanup" for error in manifest["errors"])
    docker.remove.assert_awaited_once()


@pytest.fixture
def saved(tmp_path, docker):
    live = tmp_path / "live"
    agent = live / "agent"
    (agent / ".git").mkdir(parents=True)
    (agent / ".git/HEAD").write_text("ref: refs/heads/main\n")
    (agent / "probe.sh").write_text("exit 0\n")
    (agent / "probe.sh").chmod(0o751)
    (agent / "alias.sh").hardlink_to(agent / "probe.sh")
    (agent / "link").symlink_to("probe.sh")
    (agent / "container-link").symlink_to("/work/cache")
    calls = live / "calls.jsonl"
    calls.write_text("call at capture\n")
    judge = live / "checkpoints"
    judge.mkdir()
    (judge / "measurement.json").write_text('{"value": 2}')
    docker.mounts = [
        {"Type": "volume", "Source": str(agent), "Destination": "/logs/agent", "RW": True},
        {
            "Type": "bind",
            "Source": str(calls),
            "Destination": "/logs/model-calls.jsonl",
            "RW": False,
        },
    ]
    source = tmp_path / "capture"
    assert asyncio.run(
        capture_module.capture(
            docker.environment,
            source,
            state={"agent": {"state": "REVIEW_READY", "sequence": 2}},
            evidence={"judge": judge},
        )
    )
    docker.commands.clear()
    return source


def test_restore_uses_saved_files_and_independent_mounts(tmp_path, docker, saved):
    original = {p.relative_to(saved): p.read_bytes() for p in saved.rglob("*") if p.is_file()}
    # Restoration must not depend on the original run still existing.
    shutil.rmtree(tmp_path / "live")
    results = [
        asyncio.run(capture_module.restore(saved, tmp_path / name)) for name in ("one", "two")
    ]
    for name, result in zip(("one", "two"), results, strict=True):
        output = tmp_path / name
        assert result["state"] == {"agent": {"state": "REVIEW_READY", "sequence": 2}}
        assert json.loads((output / "state.json").read_text()) == result["state"]
        assert result["image_id"] == "sha256:" + "a" * 64
        writable, read_only = result["mounts"]
        assert writable["type"] == read_only["type"] == "bind"
        assert writable["target"] == "/logs/agent"
        assert not writable.get("read_only", False)
        assert read_only["target"] == "/logs/model-calls.jsonl"
        assert read_only["read_only"] is True
        paths = [Path(m["source"]) for m in result["mounts"]]
        paths.extend(Path(p) for p in result["evidence"].values())
        assert all(p.is_relative_to(output) for p in paths)
        agent = Path(writable["source"])
        script = agent / "probe.sh"
        assert script.read_text() == "exit 0\n"
        assert script.stat().st_mode & 0o777 == 0o751
        assert script.stat().st_ino == (agent / "alias.sh").stat().st_ino
        assert (agent / "link").readlink() == Path("probe.sh")
        assert (agent / "container-link").readlink() == Path("/work/cache")
        assert (agent / ".git/HEAD").read_text() == "ref: refs/heads/main\n"
        assert Path(read_only["source"]).read_text() == "call at capture\n"
        assert (
            Path(result["evidence"]["judge"]) / "measurement.json"
        ).read_text() == '{"value": 2}'
    Path(results[0]["mounts"][1]["source"]).write_text("replay one call\n")
    assert Path(results[1]["mounts"][1]["source"]).read_text() == "call at capture\n"
    assert original == {
        p.relative_to(saved): p.read_bytes() for p in saved.rglob("*") if p.is_file()
    }
    docker_commands = [args for args in docker.commands if args[0] == "docker"]
    assert (
        docker_commands
        == [("docker", "image", "inspect", results[0]["image_id"], "--format", "{{.Id}}")] * 2
    )
    docker.remove.assert_not_awaited()


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", 2),
        ("schema_version", True),
        ("status", "capturing"),
        ("status", "failed"),
        ("status", "cancelled"),
    ],
)
def test_restore_requires_a_supported_ready_capture(tmp_path, docker, saved, field, value):
    manifest = read_manifest(saved)
    manifest[field] = value
    (saved / "manifest.json").write_text(json.dumps(manifest))
    output = tmp_path / "restored"
    with pytest.raises(ValueError):
        asyncio.run(capture_module.restore(saved, output))
    assert not output.exists()
    assert not docker.commands


@pytest.mark.parametrize("record", ["state.json", "mounts/0000.tar", "evidence/0000.tar"])
@pytest.mark.parametrize("damage", ["size", "checksum", "missing"])
def test_restore_validates_all_files_before_extraction(tmp_path, docker, saved, record, damage):
    path = saved / record
    if damage == "missing":
        path.unlink()
    elif damage == "size":
        path.write_bytes(path.read_bytes() + b"extra")
    else:
        original = path.read_bytes()
        path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    output = tmp_path / "restored"
    with pytest.raises((ValueError, FileNotFoundError)):
        asyncio.run(capture_module.restore(saved, output))
    assert not output.exists()
    assert not any(args[0] in {"tar", "docker"} for args in docker.commands)


@pytest.mark.parametrize("failure", ["missing", "wrong", "tag"])
def test_restore_requires_the_saved_image_id(tmp_path, monkeypatch, docker, saved, failure):
    run = capture_module.command

    async def unavailable(*args):
        if args[:3] == ("docker", "image", "inspect"):
            if failure == "missing":
                raise RuntimeError("No such image")
            return "sha256:" + "b" * 64
        return await run(*args)

    if failure == "tag":
        manifest = read_manifest(saved)
        manifest["image"]["id"] = manifest["image"]["tag"]
        (saved / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(capture_module, "command", unavailable)
    output = tmp_path / "restored"
    with pytest.raises((ValueError, RuntimeError)):
        asyncio.run(capture_module.restore(saved, output))
    assert not output.exists()
    docker.remove.assert_not_awaited()


def test_restore_never_overwrites_existing_output_or_capture(tmp_path, saved):
    output = tmp_path / "existing"
    output.mkdir()
    keep = output / "keep"
    keep.write_text("keep")
    with pytest.raises(FileExistsError):
        asyncio.run(capture_module.restore(saved, output))
    assert keep.read_text() == "keep"
    for overlap in (saved, saved / "restored", saved.parent):
        with pytest.raises(ValueError, match="overlap"):
            asyncio.run(capture_module.restore(saved, overlap))
    link = tmp_path / "output-link"
    link.symlink_to(tmp_path / "missing")
    with pytest.raises(FileExistsError):
        asyncio.run(capture_module.restore(saved, link))
    assert link.is_symlink()
    assert not (tmp_path / "missing").exists()


@pytest.mark.parametrize("failure", ["error", "cancel", "timeout"])
def test_restore_cleans_partial_files_and_propagates_interruption(
    tmp_path,
    monkeypatch,
    docker,
    saved,
    failure,
):
    entered = asyncio.Event()
    run = capture_module.command

    async def interrupted(*args):
        if args[:2] == ("tar", "--extract"):
            # Leave real extracted files so cleanup has more than an empty directory.
            await run(*args)
            entered.set()
            if failure == "error":
                raise RuntimeError("extraction failed")
            await asyncio.Future()
        return await run(*args)

    monkeypatch.setattr(capture_module, "command", interrupted)
    output = tmp_path / "restored"

    async def exercise():
        task = asyncio.create_task(
            capture_module.restore(
                saved,
                output,
                timeout_sec=0.1 if failure == "timeout" else 10,
            )
        )
        if failure == "cancel":
            await entered.wait()
            task.cancel()
        error = {"cancel": asyncio.CancelledError, "timeout": TimeoutError, "error": RuntimeError}[
            failure
        ]
        with pytest.raises(error):
            await task

    asyncio.run(exercise())
    assert entered.is_set()
    assert not output.exists()
    assert read_manifest(saved)["status"] == "ready"
    docker.remove.assert_not_awaited()


@pytest.mark.parametrize("escape", ["parent", "symlink"])
def test_restore_archive_cannot_write_outside_its_directory(tmp_path, saved, escape):
    outside = tmp_path / "keep"
    outside.write_text("original")
    archive_path = saved / "mounts/0000.tar"
    with tarfile.open(archive_path, "w") as archive:
        if escape == "symlink":
            link = tarfile.TarInfo("agent")
            link.type = tarfile.SYMTYPE
            link.linkname = str(tmp_path)
            archive.addfile(link)
            name = "agent/keep"
        else:
            name = "../../../../keep"
        member = tarfile.TarInfo(name)
        member.size = 7
        archive.addfile(member, io.BytesIO(b"changed"))
    manifest = read_manifest(saved)
    manifest["mounts"][0].update(asyncio.run(capture_module._file_record(archive_path, saved)))
    (saved / "manifest.json").write_text(json.dumps(manifest))
    output = tmp_path / "restored"
    with pytest.raises((ValueError, RuntimeError)):
        asyncio.run(capture_module.restore(saved, output))
    assert outside.read_text() == "original"
    assert not output.exists()


@pytest.fixture
def checkpoint_base(tmp_path, monkeypatch):
    """Use real trial initialization and phase timing with mocked environment I/O."""

    def initialize(self, config, **kwargs):
        self.config = config
        self._agent_timeout_sec = 600
        self._agent_phase_timeout = None
        self._agent_phase_paused = False
        self._agent_phase_paused_sec = 0.0
        self._result = SimpleNamespace(step_results=[])
        self._log_callbacks = []
        self.task = SimpleNamespace(task_dir=tmp_path / "task", checksum="task")
        self.paths = TrialPaths(trial_dir=tmp_path / "trial")
        self.agent = AgentFactory.create_agent_from_config(
            config.agent, logs_dir=self.paths.agent_dir
        )
        self.logger = MagicMock()
        self.agent_environment = MagicMock(spec=DockerEnvironment)
        self.agent_environment.task_env_config = SimpleNamespace(workdir="/workspace")
        self._network_plan = MagicMock(
            return_value=SimpleNamespace(
                agent_env_baseline="agent",
                agent_phase="agent",
            )
        )
        self._emit = AsyncMock()
        self._reset_agent_logs_for_checkpoint = AsyncMock()
        self._sync_agent_output = AsyncMock()
        self._upload_agent_logs = AsyncMock()

    monkeypatch.setattr("harbor.trial.trial.Trial.__init__", initialize)


@pytest.mark.parametrize("saved", [False, True])
def test_capture_wrapper_saves_configuration_and_excludes_its_time(
    tmp_path,
    monkeypatch,
    saved,
    checkpoint_base,
):
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    config = TrialConfig(
        task=TaskConfig(path=task_dir),
        agent=wrap(
            AgentConfig(
                import_path="perfrace.installed.terminus_boxbox:TerminusBoxBoxAgent",
                model_name="test-model",
                task_budget_sec=600,
                env={"LLM_API_KEY": "agent-credential", "OMP_NUM_THREADS": "4"},
                kwargs={
                    "reasoning_effort": "high",
                    "llm_kwargs": {
                        "api_key": "model-credential",
                        "max_tokens": 123,
                        "extra_headers": {
                            "X-Api-Key": "header-credential",
                            "Authorization": "bearer-credential",
                        },
                    },
                },
            )
        ),
        verifier=VerifierConfig(
            kwargs={"gateway_secret": "gateway-credential", "n_repetitions": 2}
        ),
    )
    trial = CheckpointTrial(config, _task_download_result=None)
    assert trial.agent.trial is trial
    adapter = trial.agent.agent
    trial.task = SimpleNamespace(
        task_dir=task_dir, checksum="original-task", config=TaskDefinition()
    )
    (trial.paths.trial_dir / "source-baseline").mkdir(parents=True)
    run_config = trial.paths.trial_dir.parent / "perfrace/config"
    run_config.mkdir(parents=True)
    destination = trial.paths.agent_dir / "transitions/0003/capture"
    earlier = trial.paths.agent_dir / "transitions/0002/capture"
    earlier.mkdir(parents=True)
    recorded = []
    runtime_timing = []

    @contextmanager
    def pause_runtime():
        runtime_timing.append("paused")
        try:
            yield
        finally:
            runtime_timing.append("resumed")

    boundary = SimpleNamespace(execution_state=KernelState.TASK_READY)
    monkeypatch.setattr(
        type(adapter), "execution_state", property(lambda self: boundary.execution_state)
    )
    adapter.pause_time = pause_runtime
    adapter.run = AsyncMock(side_effect=AssertionError("debug must use step"))

    async def exercise():
        loop = asyncio.get_running_loop()
        clock = [loop.time()]

        def snapshot():
            assert trial._agent_phase_paused
            assert runtime_timing == ["paused"]
            clock[0] += 10
            return {"sequence": 3}

        async def save(environment, path, **kwargs):
            assert environment is trial.agent_environment
            assert path == destination
            assert trial._agent_phase_paused
            assert runtime_timing == ["paused"]
            recorded.append(kwargs)
            clock[0] += 100
            return saved

        async def step(instruction, environment, context, *, initial_task):
            clock[0] += 2 if initial_task else 3
            boundary.execution_state = (
                KernelState.REVIEW_READY if initial_task else KernelState.TASK_READY
            )

        monkeypatch.setattr("perfrace.debug.capture.capture", save)
        adapter.snapshot = snapshot
        adapter.step = AsyncMock(side_effect=step)
        with monkeypatch.context() as patch:
            patch.setattr(loop, "time", lambda: clock[0])
            return await CheckpointTrial._run_agent_iteration(
                trial,
                name="checkpoint-01",
                instruction="task",
                timeout_sec=10,
                resume=False,
            )

    _, succeeded, elapsed = asyncio.run(exercise())
    assert succeeded
    assert elapsed == 5
    assert trial._agent_phase_paused_sec == 110
    assert runtime_timing == ["paused", "resumed"]
    adapter.run.assert_not_awaited()
    (payload,) = recorded
    state = payload["state"]
    assert state["agent"] == {"sequence": 3}
    assert state["task_checksum"] == "original-task"
    agent = state["trial_config"]["agent"]
    assert agent["model_name"] == "test-model"
    assert agent["import_path"] == "perfrace.debug.agent:DebugAgent"
    assert agent["kwargs"] == {
        "wrapped_agent": {
            "name": None,
            "import_path": "perfrace.installed.terminus_boxbox:TerminusBoxBoxAgent",
        },
        "reasoning_effort": "high",
        "llm_kwargs": {"max_tokens": 123, "extra_headers": {}},
    }
    assert agent["env"] == {"OMP_NUM_THREADS": "4"}
    assert state["trial_config"]["verifier"]["kwargs"] == {"n_repetitions": 2}
    assert "credential" not in json.dumps(state)
    assert payload["exclude"] == [earlier]
    assert payload["evidence"] == {
        "task": task_dir,
        "checkpoints": trial.paths.trial_dir / "checkpoints",
        "source-baseline": trial.paths.trial_dir / "source-baseline",
        "run-config": run_config,
    }


def test_configuration_failure_records_unusable_capture_without_storage_call(tmp_path, monkeypatch):
    trial = SimpleNamespace(
        pause_agent_time=MagicMock(return_value=nullcontext()),
        logger=MagicMock(),
        config=SimpleNamespace(model_dump=MagicMock(side_effect=ValueError("invalid config"))),
    )
    storage = AsyncMock()
    monkeypatch.setattr("perfrace.debug.capture.capture", storage)
    snapshot = {"sequence": 1}
    destination = tmp_path / "capture"
    assert not asyncio.run(capture_module.capture_trial(trial, destination, snapshot, []))
    manifest = json.loads((destination / "manifest.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["errors"][0]["stage"] == "state"
    storage.assert_not_awaited()
