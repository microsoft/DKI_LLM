from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from harbor.environments.docker.docker import DockerEnvironment
from harbor.models.job.config import RetryConfig
from harbor.models.job.lock import TaskLock, TrialLock
from harbor.models.trial.config import AgentConfig, TaskConfig, TrialConfig
from harbor.models.trial.paths import TrialPaths
from harbor.models.trial.result import AgentInfo, ExceptionInfo, TrialResult
from harbor.trial.hooks import TrialEvent, TrialHookEvent

from perfrace.run.isolation import (
    ControllerHookError,
    ControllerMemoryLimitError,
    ProcessIsolatedTrial,
    ProcessIsolatedTrialQueue,
    _run_trial,
)
from perfrace.run.services.resources import (
    CpuCore,
    HostCpuAllocator,
    get_environment_cpu_lease,
)


def _allocator(tmp_path):
    return HostCpuAllocator(
        tuple(
            CpuCore(logical_cpus=(n, n + 1), core_id=n // 2, socket_id=0, numa_node=0)
            for n in (0, 2)
        ),
        lock_dir=tmp_path / "locks",
    )


def _config(tmp_path: Path, trial_name: str = "task-a__trial") -> TrialConfig:
    return TrialConfig(
        task=TaskConfig(path=tmp_path / "task-a"),
        trial_name=trial_name,
        trials_dir=tmp_path / "trials",
        agent=AgentConfig(name="nop"),
    )


def _event(config: TrialConfig, event: TrialEvent) -> TrialHookEvent:
    result = TrialResult(
        task_name="perfrace/task-a",
        trial_name=config.trial_name,
        trial_uri=(config.trials_dir / config.trial_name).resolve().as_uri(),
        task_id=config.task.get_task_id(),
        task_checksum="sha256:" + "0" * 64,
        config=config,
        agent_info=AgentInfo(name="nop", version="1.0.0"),
    )
    lock = TrialLock(
        task=TaskLock(
            name=result.task_name,
            type="local",
            digest="sha256:" + "0" * 64,
        ),
        agent=config.agent,
        environment=config.environment,
        verifier=config.verifier,
    )
    return TrialHookEvent(
        event=event,
        task_name=result.task_name,
        config=config,
        result=result,
        lock=lock,
    )


def test_worker_command_applies_memory_limit_and_redirects_output(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "perfrace.run.isolation.shutil.which",
        lambda command: f"/usr/bin/{command}",
    )
    trial = ProcessIsolatedTrial(
        _config(tmp_path),
        controller_memory_mb=8192,
    )

    allocator = _allocator(tmp_path)
    trial._cpu_lease = asyncio.run(allocator.acquire(2))
    command = trial._worker_command()
    asyncio.run(trial._cpu_lease.release())

    assert "--scope" in command
    assert "MemoryMax=8192M" in command
    assert "MemorySwapMax=0" in command
    assert not any(value.startswith("StandardOutput=") for value in command)
    assert not any(value.startswith("StandardError=") for value in command)
    assert "perfrace.run.isolation" in command
    assert "worker" in command
    assert command[command.index("/usr/bin/taskset") + 1 :][:2] == ["--cpu-list", "0,1"]


def test_systemctl_operations_target_scope_unit(tmp_path: Path, monkeypatch) -> None:
    commands: list[tuple[str, ...]] = []

    class FakeProcess:
        returncode = 0

        async def wait(self) -> int:
            return self.returncode

        async def communicate(self) -> tuple[bytes, bytes]:
            return b"inactive\n", b""

    async def create_subprocess_exec(*command: str, **_kwargs) -> FakeProcess:
        commands.append(command)
        return FakeProcess()

    async def sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr(
        "perfrace.run.isolation.shutil.which",
        lambda command: f"/usr/bin/{command}",
    )
    monkeypatch.setattr(
        "perfrace.run.isolation.asyncio.create_subprocess_exec",
        create_subprocess_exec,
    )
    monkeypatch.setattr("perfrace.run.isolation.asyncio.sleep", sleep)
    trial = ProcessIsolatedTrial(
        _config(tmp_path),
        controller_memory_mb=8192,
    )

    async def exercise_systemctl() -> None:
        await trial._stop_unit()
        await trial._unit_property("ActiveState")
        await trial._reset_unit()

    asyncio.run(exercise_systemctl())

    assert commands
    assert all(trial._scope_unit_name in command for command in commands)
    assert all(trial._unit_name not in command for command in commands)


def test_event_relay_invokes_parent_hook_and_acknowledges_worker(
    tmp_path: Path,
) -> None:
    trial = ProcessIsolatedTrial(
        _config(tmp_path),
        controller_memory_mb=8192,
    )
    trial._event_dir.mkdir(parents=True)
    event = _event(trial.config, TrialEvent.START)
    event_path = trial._event_dir / "0000-start.json"
    event_path.write_text(event.model_dump_json(), encoding="utf-8")
    seen: list[TrialEvent] = []

    async def hook(hook_event: TrialHookEvent) -> None:
        seen.append(hook_event.event)

    trial.add_hook(TrialEvent.START, hook)
    asyncio.run(trial._relay_events(SimpleNamespace(returncode=0)))

    assert seen == [TrialEvent.START]
    assert event_path.with_suffix(".ack").is_file()


def test_memory_limit_failure_writes_result_and_emits_end(tmp_path: Path) -> None:
    trial = ProcessIsolatedTrial(
        _config(tmp_path),
        controller_memory_mb=8192,
    )
    trial._last_event = _event(trial.config, TrialEvent.START)
    seen: list[TrialEvent] = []

    async def hook(hook_event: TrialHookEvent) -> None:
        seen.append(hook_event.event)

    trial.add_hook(TrialEvent.END, hook)
    result = asyncio.run(
        trial._synthesize_failure(
            exception_type=ControllerMemoryLimitError.__name__,
            message="memory limit exceeded",
            details="Finished with result: oom-kill",
        )
    )

    assert result.exception_info is not None
    assert result.exception_info.exception_type == "ControllerMemoryLimitError"
    assert result.exception_info.exception_message == "memory limit exceeded"
    assert seen == [TrialEvent.END]
    persisted = TrialResult.model_validate_json(trial.paths.result_path.read_text())
    assert persisted.exception_info == result.exception_info


def test_failure_before_start_uses_precomputed_lock(tmp_path: Path) -> None:
    config = _config(tmp_path)
    trial_lock = _event(config, TrialEvent.START).lock
    trial = ProcessIsolatedTrial(
        config,
        controller_memory_mb=8192,
        trial_lock=trial_lock,
        task_name="perfrace/task-a",
        task_checksum="real-task-checksum",
    )
    seen: list[TrialEvent] = []

    async def hook(event: TrialHookEvent) -> None:
        seen.append(event.event)

    trial.add_hook(TrialEvent.START, hook)
    trial.add_hook(TrialEvent.END, hook)
    result = asyncio.run(
        trial._synthesize_failure(
            exception_type="ControllerWorkerError",
            message="worker failed before start",
            details="native crash",
        )
    )

    assert result.task_name == "perfrace/task-a"
    assert result.task_checksum == "real-task-checksum"
    assert result.exception_info is not None
    assert result.exception_info.exception_type == "ControllerWorkerError"
    assert seen == [TrialEvent.START, TrialEvent.END]
    assert trial.paths.lock_path.is_file()


def test_parent_hook_failure_becomes_trial_result(tmp_path: Path, monkeypatch) -> None:
    trial = ProcessIsolatedTrial(
        _config(tmp_path),
        controller_memory_mb=8192,
    )
    trial._event_dir.mkdir(parents=True)
    event = _event(trial.config, TrialEvent.AGENT_START)
    (trial._event_dir / "0000-agent-start.json").write_text(
        event.model_dump_json(),
        encoding="utf-8",
    )
    stopped = asyncio.Event()
    seen_end = False

    class FakeProcess:
        returncode: int | None = None

        async def wait(self) -> int:
            await stopped.wait()
            assert self.returncode is not None
            return self.returncode

    process = FakeProcess()

    async def create_subprocess_exec(*_args, **_kwargs) -> FakeProcess:
        return process

    async def stop_unit() -> None:
        process.returncode = -15
        stopped.set()

    async def noop() -> None:
        return None

    async def fail_hook(_event: TrialHookEvent) -> None:
        raise OSError("progress write failed")

    async def end_hook(_event: TrialHookEvent) -> None:
        nonlocal seen_end
        seen_end = True

    monkeypatch.setattr(
        "perfrace.run.isolation.asyncio.create_subprocess_exec",
        create_subprocess_exec,
    )
    monkeypatch.setattr(trial, "_stop_unit", stop_unit)
    monkeypatch.setattr(trial, "_cleanup_trial_runtime", noop)
    monkeypatch.setattr(trial, "_wait_for_unit_settle", noop)
    monkeypatch.setattr(trial, "_reset_unit", noop)
    monkeypatch.setattr(trial, "_unit_property", AsyncMock(return_value="inactive"))
    trial.add_hook(TrialEvent.AGENT_START, fail_hook)
    trial.add_hook(TrialEvent.END, end_hook)

    allocator = _allocator(tmp_path)
    trial._task_cpus = 2
    monkeypatch.setattr("perfrace.run.isolation.get_host_cpu_allocator", lambda: allocator)
    result = asyncio.run(trial.run())

    assert result.exception_info is not None
    assert result.exception_info.exception_type == ControllerHookError.__name__
    assert "progress write failed" in result.exception_info.exception_message
    assert seen_end is True


def test_memory_failure_retries_without_cancelling_sibling(
    tmp_path: Path,
    monkeypatch,
) -> None:
    calls: dict[str, int] = {}

    class FakeProcessTrial:
        def __init__(
            self,
            config: TrialConfig,
            *,
            controller_memory_mb: int,
            trial_lock,
            task_name: str,
            task_checksum: str,
            task_cpus: int,
        ) -> None:
            self.config = config
            self.paths = TrialPaths(config.trials_dir / config.trial_name)
            self._hooks = {event: [] for event in TrialEvent}
            assert controller_memory_mb == 8192
            assert trial_lock == locks[config.trial_name]
            assert task_name == "perfrace/task-a"
            assert task_checksum == "real-task-checksum"
            assert task_cpus == 2

        def add_hook(self, event: TrialEvent, hook) -> None:
            self._hooks[event].append(hook)

        async def run(self) -> TrialResult:
            calls[self.config.trial_name] = calls.get(self.config.trial_name, 0) + 1
            result = _event(self.config, TrialEvent.END).result
            if self.config.trial_name == "oom-trial" and calls[self.config.trial_name] == 1:
                result.exception_info = ExceptionInfo(
                    exception_type=ControllerMemoryLimitError.__name__,
                    exception_message="memory limit exceeded",
                    exception_traceback="oom-kill",
                    occurred_at=datetime.now(),
                )
            return result

    monkeypatch.setattr(
        "perfrace.run.isolation.ProcessIsolatedTrial",
        FakeProcessTrial,
    )
    oom = _config(tmp_path, "oom-trial")
    sibling = _config(tmp_path, "sibling-trial")
    locks = {config.trial_name: _event(config, TrialEvent.START).lock for config in (oom, sibling)}
    queue = ProcessIsolatedTrialQueue(
        n_concurrent=2,
        retry_config=RetryConfig(max_retries=1, min_wait_sec=0),
        controller_memory_mb=8192,
        trial_locks=locks,
        trial_task_metadata={
            config.trial_name: ("perfrace/task-a", "real-task-checksum", 2)
            for config in (oom, sibling)
        },
    )

    async def run() -> list[TrialResult]:
        return list(await asyncio.gather(*queue.submit_batch([oom, sibling])))

    results = asyncio.run(run())

    assert [result.exception_info for result in results] == [None, None]
    assert calls == {"oom-trial": 2, "sibling-trial": 1}


@pytest.mark.parametrize("fails", [False, True])
def test_trial_worker_holds_lease_through_run_and_hook_acknowledgements(
    tmp_path: Path,
    monkeypatch,
    fails: bool,
) -> None:
    config = _config(tmp_path)
    config.agent.import_path = "example:CustomAgent"
    config.agent.name = None
    config.agent.kwargs = {"example_option": "configured"}
    config_path = tmp_path / "config.json"
    config_path.write_text(config.model_dump_json(), encoding="utf-8")
    config_path.with_name("cpu-lease.json").write_text(json.dumps({"logical_cpus": [0, 1]}))
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1})
    event_dir = tmp_path / "events"
    allocator = HostCpuAllocator((CpuCore((0, 1), 0, 0, 0),))

    class FakeTrial:
        def __init__(self) -> None:
            self.hooks = {event: [] for event in TrialEvent}
            self.paths = TrialPaths(config.trials_dir / config.trial_name)
            self.agent_environment = Mock(spec=DockerEnvironment)
            self.agent_environment.effective_cpus = 2
            self.agent_environment.extra_docker_compose_paths = []
            self.agent_environment._docker_compose_paths = []

        def add_hook(self, event: TrialEvent, hook) -> None:
            self.hooks[event].append(hook)

        async def run(self) -> None:
            lease = get_environment_cpu_lease(self.agent_environment)
            assert lease is not None and lease.cpus == (0, 1)
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(allocator.acquire(2), 0.01)
            events = [TrialEvent.START] if fails else [TrialEvent.START, TrialEvent.END]
            for event_type in events:
                event = _event(config, event_type)
                for hook in self.hooks[event_type]:
                    await hook(event)
            if fails:
                raise RuntimeError("trial failed")

    fake = FakeTrial()
    monkeypatch.setattr("perfrace.run.isolation.get_host_cpu_allocator", lambda: allocator)
    allocator_calls: list[tuple[bool, Path | None]] = []
    shadow_calls: list[int] = []

    async def create(_config: TrialConfig):
        assert _config.agent.import_path == "example:CustomAgent"
        assert _config.agent.kwargs == config.agent.kwargs
        return fake

    monkeypatch.setattr("harbor.trial.trial.Trial.create", create)
    monkeypatch.setattr(
        "perfrace.run.services.resources.configure_host_cpu_allocator",
        lambda enabled, *, lock_dir: allocator_calls.append((enabled, lock_dir)) or True,
    )
    monkeypatch.setattr(
        "perfrace.run.verifier.shadow.configure_shared_shadow_pool",
        shadow_calls.append,
    )
    observed: list[str] = []

    async def acknowledge() -> None:
        for sequence in range(1 if fails else 2):
            while True:
                matches = sorted(event_dir.glob(f"{sequence:04d}-*.json"))
                if matches:
                    observed.append(matches[0].name)
                    matches[0].with_suffix(".ack").write_text("", encoding="utf-8")
                    break
                await asyncio.sleep(0.01)

    async def run() -> None:
        async def worker():
            if fails:
                with pytest.raises(RuntimeError, match="trial failed"):
                    await _run_trial(config_path, event_dir, parent_pid=os.getpid())
            else:
                await _run_trial(config_path, event_dir, parent_pid=os.getpid())

        await asyncio.wait_for(asyncio.gather(worker(), acknowledge()), 1)
        assert get_environment_cpu_lease(fake.agent_environment) is None
        async with await asyncio.wait_for(allocator.acquire(2), 1):
            pass

    asyncio.run(run())

    assert observed == (["0000-start.json"] if fails else ["0000-start.json", "0001-end.json"])
    assert list(event_dir.iterdir()) == []
    assert allocator_calls == [(True, None)]
    assert shadow_calls == [1]


@pytest.mark.parametrize("outcome", ["success", "failure", "cancelled", "cancel_during_cleanup"])
def test_parent_keeps_cpu_reservation_through_worker_cleanup(tmp_path, monkeypatch, outcome):
    async def run():
        allocator = _allocator(tmp_path)
        monkeypatch.setattr("perfrace.run.isolation.get_host_cpu_allocator", lambda: allocator)
        trial = ProcessIsolatedTrial(
            _config(tmp_path),
            controller_memory_mb=8192,
            task_cpus=2,
        )
        entered = asyncio.Event()
        finish = asyncio.Event()

        async def worker():
            assert trial._cpu_lease is not None
            if outcome == "failure":
                raise RuntimeError("worker died")
            if outcome == "cancelled":
                raise asyncio.CancelledError()
            return _event(trial.config, TrialEvent.END).result

        async def cleanup():
            entered.set()
            await finish.wait()

        monkeypatch.setattr(trial, "_run_worker", worker)
        monkeypatch.setattr(trial, "_finish_runtime", cleanup)
        running = asyncio.create_task(trial.run())
        await asyncio.wait_for(entered.wait(), 1)
        peer = _allocator(tmp_path)
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(peer.acquire(4), 0.02)
        if outcome == "cancel_during_cleanup":
            running.cancel()
            await asyncio.sleep(0)
            assert not running.done()
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(peer.acquire(4), 0.02)
        finish.set()
        if outcome == "success":
            await running
        else:
            with pytest.raises(RuntimeError if outcome == "failure" else asyncio.CancelledError):
                await running
        lease = await asyncio.wait_for(peer.acquire(4), 1)
        await lease.release()

    asyncio.run(run())


@pytest.mark.parametrize("state", [None, "active"])
def test_parent_does_not_release_runtime_with_unconfirmed_worker_exit(
    tmp_path, monkeypatch, state
):
    trial = ProcessIsolatedTrial(
        _config(tmp_path),
        controller_memory_mb=8192,
        task_cpus=2,
    )
    trial._worker_launch_attempted = True
    monkeypatch.setattr(trial, "_unit_property", AsyncMock(return_value=state))
    monkeypatch.setattr(trial, "_stop_unit", AsyncMock())
    monkeypatch.setattr(trial, "_wait_for_unit_settle", AsyncMock())
    cleanup = AsyncMock()
    monkeypatch.setattr(trial, "_cleanup_trial_runtime", cleanup)
    with pytest.raises(RuntimeError, match="Cannot confirm"):
        asyncio.run(trial._finish_runtime())
    cleanup.assert_not_awaited()


def test_failed_parent_cleanup_does_not_make_cpus_available(tmp_path, monkeypatch):
    async def run():
        allocator = _allocator(tmp_path)
        monkeypatch.setattr("perfrace.run.isolation.get_host_cpu_allocator", lambda: allocator)
        trial = ProcessIsolatedTrial(
            _config(tmp_path),
            controller_memory_mb=8192,
            task_cpus=2,
        )
        monkeypatch.setattr(trial, "_run_worker", AsyncMock(return_value=None))
        monkeypatch.setattr(
            trial, "_finish_runtime", AsyncMock(side_effect=RuntimeError("docker unavailable"))
        )
        with pytest.raises(RuntimeError, match="docker unavailable"):
            await trial.run()
        peer = _allocator(tmp_path)
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(peer.acquire(4), 0.02)

    asyncio.run(run())


def test_parent_cleanup_selects_collectors_by_trial_ownership(tmp_path, monkeypatch):
    import perfrace.run.isolation as module

    trial = ProcessIsolatedTrial(
        _config(tmp_path),
        controller_memory_mb=8192,
    )
    # Retaining stopped containers avoids the unrelated network cleanup path.
    trial.config.environment.kwargs["keep_containers"] = True
    selector = "label=perfrace.trial-dir=" + str(trial.paths.trial_dir.resolve())
    calls = []

    async def docker(*args):
        calls.append(args)
        if args[:2] == ("docker", "ps"):
            assert args[-1] == selector
            return "main\nshadow\ncollector\nsidecar\n" if len(calls) == 1 else ""
        assert args == ("docker", "rm", "--force", "main", "shadow", "collector", "sidecar")
        return ""

    monkeypatch.setattr(module, "command", docker)
    asyncio.run(trial._cleanup_trial_runtime())
    assert len(calls) == 3
