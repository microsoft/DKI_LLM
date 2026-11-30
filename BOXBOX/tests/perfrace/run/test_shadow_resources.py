from __future__ import annotations

import asyncio
import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from harbor.environments.docker.docker import DockerEnvironment
from harbor.models.trial.paths import TrialPaths

from perfrace.run.services.resources import (
    CpuCore,
    HostCpuAllocator,
    bind_environment_cpu_lease,
    unbind_environment_cpu_lease,
)
from perfrace.run.verifier import shadow
from perfrace.run.verifier.shadow import ShadowRunResult, cpu_compose_path


@pytest.fixture(autouse=True)
def snapshot_cleanup(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    cleanup = AsyncMock()
    monkeypatch.setattr(shadow, "remove_snapshot", cleanup)
    return cleanup


def test_cpu_compose_override_pins_shadow_to_lease(tmp_path) -> None:
    async def run() -> None:
        allocator = HostCpuAllocator(
            (
                CpuCore(logical_cpus=(0,), core_id=0, socket_id=0, numa_node=0),
                CpuCore(logical_cpus=(4,), core_id=1, socket_id=0, numa_node=0),
            )
        )
        lease = await allocator.acquire(2)
        paths = TrialPaths(trial_dir=tmp_path / "trial")
        paths.mkdir()

        path = cpu_compose_path(paths, "shadow-1", lease)

        service = json.loads(path.read_text())["services"]["main"]
        assert service["cpuset"] == "0,4"
        assert service["labels"] == {"perfrace.trial-dir": str(paths.trial_dir)}
        await lease.release()

    asyncio.run(run())


def test_measurement_shadows_hold_non_overlapping_leases(
    tmp_path, monkeypatch, snapshot_cleanup
) -> None:
    async def run() -> None:
        allocator = HostCpuAllocator(
            tuple(
                CpuCore(logical_cpus=(cpu,), core_id=index, socket_id=0, numa_node=0)
                for index, cpu in enumerate((0, 4, 8, 12))
            )
        )
        monkeypatch.setattr(shadow, "get_host_cpu_allocator", lambda: allocator)
        spawn = AsyncMock(side_effect=[SimpleNamespace(name="a"), SimpleNamespace(name="b")])
        monkeypatch.setattr(shadow, "spawn_shadow", spawn)
        both_running = asyncio.Event()
        started = 0

        async def run_in_shadow(*_args, **_kwargs) -> ShadowRunResult:
            nonlocal started
            started += 1
            if started == 2:
                both_running.set()
            await both_running.wait()
            return ShadowRunResult(
                exit_code=0,
                oom_killed=False,
                stdout='{"correct":true,"value":1}\n',
            )

        monkeypatch.setattr(
            shadow,
            "run_in_shadow",
            AsyncMock(side_effect=run_in_shadow),
        )
        monkeypatch.setattr(shadow, "teardown_shadow", AsyncMock(return_value=None))
        shadow.configure_shared_shadow_pool(2)
        paths = TrialPaths(trial_dir=tmp_path / "trial")
        paths.mkdir()

        results = await shadow.run_measurement(
            SimpleNamespace(effective_cpus=2),
            shadow.EvaluationSnapshot("snapshot"),
            "bash /tests/test.sh",
            n=2,
            timeout_sec=30,
            trial_paths=paths,
            environment_name="demo",
            base_session_id="trial",
        )

        cpu_sets = [call.kwargs["cpu_lease"].cpus for call in spawn.await_args_list]
        assert cpu_sets == [(0, 4), (8, 12)]
        snapshot_cleanup.assert_not_awaited()
        assert [result.host_resources["logical_cpus"] for result in results] == [
            [0, 4],
            [8, 12],
        ]
        reacquired = await allocator.acquire(4)
        await reacquired.release()

    asyncio.run(run())


def test_measurement_shadow_inherits_trial_lease_without_releasing_it(
    tmp_path,
    monkeypatch,
) -> None:
    async def run() -> None:
        allocator = HostCpuAllocator(
            (
                CpuCore(logical_cpus=(0,), core_id=0, socket_id=0, numa_node=0),
                CpuCore(logical_cpus=(4,), core_id=1, socket_id=0, numa_node=0),
            )
        )
        source = SimpleNamespace(effective_cpus=2)
        lease = await allocator.acquire(2)
        bind_environment_cpu_lease(source, lease)
        spawn = AsyncMock(return_value=SimpleNamespace(name="shadow"))
        monkeypatch.setattr(shadow, "spawn_shadow", spawn)
        monkeypatch.setattr(
            shadow,
            "run_in_shadow",
            AsyncMock(
                return_value=ShadowRunResult(
                    exit_code=0,
                    oom_killed=False,
                    stdout='{"correct":true,"value":1}\n',
                )
            ),
        )
        monkeypatch.setattr(shadow, "teardown_shadow", AsyncMock(return_value=None))
        shadow.configure_shared_shadow_pool(1)
        paths = TrialPaths(trial_dir=tmp_path / "trial")
        paths.mkdir()

        [result] = await shadow.run_measurement(
            source,
            shadow.EvaluationSnapshot("snapshot"),
            "bash /tests/test.sh",
            n=1,
            timeout_sec=30,
            trial_paths=paths,
            environment_name="demo",
            base_session_id="trial",
        )

        assert spawn.await_args.kwargs["cpu_lease"] is None
        assert result.host_resources == lease.to_details()
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(allocator.acquire(2), timeout=0.01)

        assert unbind_environment_cpu_lease(source) is lease
        await lease.release()
        reacquired = await allocator.acquire(2)
        await reacquired.release()

    asyncio.run(run())


def test_cancellation_during_teardown_releases_cpu_lease(
    tmp_path, monkeypatch, snapshot_cleanup
) -> None:
    async def run() -> None:
        allocator = HostCpuAllocator(
            (
                CpuCore(
                    logical_cpus=(0, 1),
                    core_id=0,
                    socket_id=0,
                    numa_node=0,
                ),
            )
        )
        monkeypatch.setattr(shadow, "get_host_cpu_allocator", lambda: allocator)
        monkeypatch.setattr(
            shadow,
            "spawn_shadow",
            AsyncMock(return_value=SimpleNamespace(name="shadow")),
        )
        monkeypatch.setattr(
            shadow,
            "run_in_shadow",
            AsyncMock(
                return_value=ShadowRunResult(
                    exit_code=0,
                    oom_killed=False,
                    stdout='{"correct":true,"value":1}\n',
                )
            ),
        )
        teardown_started = asyncio.Event()
        finish_teardown = asyncio.Event()

        async def teardown(_shadow) -> None:
            teardown_started.set()
            await finish_teardown.wait()

        monkeypatch.setattr(shadow, "teardown_shadow", teardown)
        shadow.configure_shared_shadow_pool(1)
        paths = TrialPaths(trial_dir=tmp_path / "trial")
        paths.mkdir()

        measurement = asyncio.create_task(
            shadow.run_measurement(
                SimpleNamespace(effective_cpus=2),
                shadow.EvaluationSnapshot("snapshot"),
                "bash /tests/test.sh",
                n=1,
                timeout_sec=30,
                trial_paths=paths,
                environment_name="demo",
                base_session_id="trial",
            )
        )
        await teardown_started.wait()
        measurement.cancel()
        await asyncio.sleep(0)
        finish_teardown.set()
        with pytest.raises(asyncio.CancelledError):
            await measurement

        snapshot_cleanup.assert_not_awaited()
        reacquired = await asyncio.wait_for(allocator.acquire(2), timeout=1)
        await reacquired.release()

    asyncio.run(run())


def test_cancellation_during_shadow_start_runs_teardown(tmp_path, monkeypatch) -> None:
    async def run() -> None:
        start_entered = asyncio.Event()
        keep_starting = asyncio.Event()

        async def start(*, force_build: bool) -> None:
            assert force_build is False
            start_entered.set()
            await keep_starting.wait()

        candidate = Mock(spec=DockerEnvironment)
        candidate.extra_docker_compose_paths = []
        candidate._docker_compose_paths = []
        candidate.start = AsyncMock(side_effect=start)
        monkeypatch.setattr(
            shadow.EnvironmentFactory,
            "create_environment",
            Mock(return_value=candidate),
        )
        teardown = AsyncMock(return_value=None)
        monkeypatch.setattr(shadow, "teardown_shadow", teardown)
        task_env_config = Mock()
        task_env_config.model_copy.return_value = task_env_config
        source = SimpleNamespace(
            task_env_config=task_env_config,
            extra_docker_compose_paths=[],
            environment_dir=tmp_path,
            network_policy=None,
        )
        paths = TrialPaths(trial_dir=tmp_path / "trial")
        paths.mkdir()

        spawning = asyncio.create_task(
            shadow.spawn_shadow(
                source,
                "snapshot",
                environment_name="demo",
                session_id="trial",
                trial_paths=paths,
            )
        )
        await start_entered.wait()
        spawning.cancel()
        with pytest.raises(asyncio.CancelledError):
            await spawning

        teardown.assert_awaited_once_with(candidate)

    asyncio.run(run())


def test_shadow_pins_its_own_services_without_copying_main_sidecar(tmp_path, monkeypatch):
    async def run():
        allocator = HostCpuAllocator((CpuCore((0, 1), 0, 0, 0),))
        paths = TrialPaths(trial_dir=tmp_path / "trial")
        paths.mkdir()
        task_compose = tmp_path / "docker-compose.yaml"
        task_compose.write_text("services:\n  main: {}\n  database: {}\n")
        main_override = paths.trial_dir / "trial-cpu-resources.json"
        main_override.write_text('{"services":{"egress-control":{"cpuset":"0,1"}}}')
        source = SimpleNamespace(
            task_env_config=Mock(),
            extra_docker_compose_paths=[task_compose, main_override],
            environment_dir=tmp_path,
            network_policy=None,
        )
        candidate = Mock(spec=DockerEnvironment)
        candidate.extra_docker_compose_paths = [task_compose]
        candidate._docker_compose_paths = [task_compose]

        async def start(**kwargs):
            settings = json.loads(candidate.extra_docker_compose_paths[-1].read_text())
            assert set(settings["services"]) == {"main", "database"}
            for service in settings["services"].values():
                assert service["cpuset"] == "0,1"
                assert service["labels"]["perfrace.trial-dir"] == str(paths.trial_dir)

        candidate.start = AsyncMock(side_effect=start)
        factory = Mock(return_value=candidate)
        monkeypatch.setattr(shadow.EnvironmentFactory, "create_environment", factory)
        async with await allocator.acquire(2) as lease:
            bind_environment_cpu_lease(source, lease)
            try:
                result = await shadow.spawn_shadow(
                    source,
                    "image",
                    environment_name="demo",
                    session_id="shadow",
                    trial_paths=paths,
                )
            finally:
                unbind_environment_cpu_lease(source)
            assert result is candidate
            assert factory.call_args.kwargs["extra_docker_compose"] == [task_compose]

    asyncio.run(run())


def test_failed_teardown_quarantines_cpu_lease(tmp_path, monkeypatch, snapshot_cleanup) -> None:
    async def run() -> None:
        allocator = HostCpuAllocator(
            (
                CpuCore(
                    logical_cpus=(0, 1),
                    core_id=0,
                    socket_id=0,
                    numa_node=0,
                ),
            )
        )
        monkeypatch.setattr(shadow, "get_host_cpu_allocator", lambda: allocator)
        monkeypatch.setattr(
            shadow,
            "spawn_shadow",
            AsyncMock(return_value=SimpleNamespace(name="shadow")),
        )
        monkeypatch.setattr(
            shadow,
            "run_in_shadow",
            AsyncMock(
                return_value=ShadowRunResult(
                    exit_code=0,
                    oom_killed=False,
                    stdout='{"correct":true,"value":1}\n',
                )
            ),
        )
        failure = shadow.ShadowCleanupError("compose down failed")
        monkeypatch.setattr(shadow, "teardown_shadow", AsyncMock(side_effect=failure))
        shadow.configure_shared_shadow_pool(1)
        paths = TrialPaths(trial_dir=tmp_path / "trial")
        paths.mkdir()

        with pytest.raises(ExceptionGroup) as caught:
            await shadow.run_measurement(
                SimpleNamespace(effective_cpus=2),
                shadow.EvaluationSnapshot("snapshot"),
                "bash /tests/test.sh",
                n=1,
                timeout_sec=30,
                trial_paths=paths,
                environment_name="demo",
                base_session_id="trial",
            )

        assert caught.value.exceptions == (failure,)
        snapshot_cleanup.assert_not_awaited()
        assert shadow.repetition_stdout_path(paths, 1).read_text() == (
            '{"correct":true,"value":1}\n'
        )
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(allocator.acquire(2), timeout=0.01)

    asyncio.run(run())


@pytest.mark.asyncio
async def test_teardown_waits_for_project_removal() -> None:
    started = asyncio.Event()
    finished = asyncio.Event()

    async def stop(*, delete):
        assert delete
        started.set()
        await finished.wait()

    environment = SimpleNamespace(stop=AsyncMock(side_effect=stop))
    cleanup = asyncio.create_task(shadow.teardown_shadow(environment))
    await started.wait()
    assert not cleanup.done()
    finished.set()
    await cleanup


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [RuntimeError("down failed"), "timeout"])
async def test_teardown_reports_original_failure(failure) -> None:
    async def stop(*, delete):
        if failure == "timeout":
            await asyncio.Event().wait()
        else:
            raise failure

    environment = SimpleNamespace(stop=AsyncMock(side_effect=stop))
    with pytest.raises(shadow.ShadowCleanupError) as caught:
        await shadow.teardown_shadow(environment, timeout_sec=0.01)
    if failure == "timeout":
        assert "timed out after 0.01s" in str(caught.value)
        assert isinstance(caught.value.__cause__, TimeoutError)
    else:
        assert "down failed" in str(caught.value)
        assert caught.value.__cause__ is failure


@pytest.mark.asyncio
@pytest.mark.parametrize("start_fails", [False, True])
@pytest.mark.parametrize("cleanup_fails", [False, True])
async def test_image_scope_removes_snapshot_only_after_all_projects_are_removed(
    tmp_path, monkeypatch, snapshot_cleanup, start_fails, cleanup_fails
) -> None:
    """Exercise real spawn/teardown paths, including partially started projects."""
    allocator = HostCpuAllocator(
        tuple(
            CpuCore(logical_cpus=(2 * i, 2 * i + 1), core_id=i, socket_id=0, numa_node=0)
            for i in range(2)
        )
    )
    monkeypatch.setattr(shadow, "get_host_cpu_allocator", lambda: allocator)
    both_started = asyncio.Event()
    environments = []
    removed = set()

    async def remove_snapshot(tag):
        assert tag == "snapshot"
        assert removed == {0, 1}

    snapshot_cleanup.side_effect = remove_snapshot

    def create_environment(**kwargs):
        index = len(environments)
        environment = Mock(spec=DockerEnvironment)
        environment.extra_docker_compose_paths = []
        environment._docker_compose_paths = []

        async def start(**_kwargs):
            if len(environments) == 2:
                both_started.set()
            await both_started.wait()
            if index == 0 and start_fails:
                raise RuntimeError("start failed")

        async def stop(*, delete):
            assert delete
            await asyncio.sleep(0)
            if index == 0 and cleanup_fails:
                raise RuntimeError("project deletion failed")
            removed.add(index)

        environment.start = AsyncMock(side_effect=start)
        environment.stop = AsyncMock(side_effect=stop)
        environments.append(environment)
        return environment

    monkeypatch.setattr(shadow.EnvironmentFactory, "create_environment", create_environment)
    monkeypatch.setattr(
        shadow,
        "run_in_shadow",
        AsyncMock(
            return_value=ShadowRunResult(exit_code=0, oom_killed=False, stdout="test output")
        ),
    )
    source = SimpleNamespace(
        effective_cpus=2,
        task_env_config=Mock(),
        extra_docker_compose_paths=[],
        environment_dir=tmp_path,
        network_policy=None,
    )
    paths = TrialPaths(trial_dir=tmp_path / "trial")
    paths.mkdir()
    shadow.configure_shared_shadow_pool(2)

    monkeypatch.setattr(shadow, "commit_snapshot", AsyncMock())
    monkeypatch.setattr(shadow, "paused_main_container", lambda _: nullcontext())
    async with shadow.snapshot_image(source, tag="snapshot") as owner:
        measurement = shadow.run_measurement(
            source,
            owner,
            "test",
            n=2,
            timeout_sec=10,
            trial_paths=paths,
            environment_name="demo",
            base_session_id="trial",
        )
        if cleanup_fails:
            with pytest.raises(ExceptionGroup) as caught:
                await measurement
            assert all(
                isinstance(exc, shadow.ShadowCleanupError) for exc in caught.value.exceptions
            ), caught.value.exceptions
            assert "project deletion failed" in str(caught.value.exceptions[0])
            snapshot_cleanup.assert_not_awaited()
            assert owner.cleanup_failed
        else:
            results = await measurement
            assert [result.exit_code for result in results] == [-1 if start_fails else 0, 0]
            snapshot_cleanup.assert_not_awaited()
            assert not owner.cleanup_failed
        for environment in environments:
            environment.stop.assert_awaited_once_with(delete=True)
        if not start_fails:
            assert shadow.repetition_stdout_path(paths, 1).read_text() == "test output"
        remaining = await asyncio.wait_for(allocator.acquire(2 if cleanup_fails else 4), timeout=1)
        if cleanup_fails:
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(allocator.acquire(2), timeout=0.01)
        await remaining.release()

    if cleanup_fails:
        snapshot_cleanup.assert_not_awaited()
    else:
        snapshot_cleanup.assert_awaited_once_with("snapshot")


def test_pause_cancellation_completes_unpause(monkeypatch) -> None:
    async def run() -> None:
        environment = AsyncMock()
        environment.resolve_service_container_id.return_value = "container-1"
        transitions: list[bool] = []
        unpaused = asyncio.Event()

        async def set_paused(_container_id: str, *, paused: bool) -> None:
            transitions.append(paused)
            if paused:
                raise asyncio.CancelledError
            await asyncio.sleep(0)
            unpaused.set()

        monkeypatch.setattr(shadow, "_set_container_paused", set_paused)

        with pytest.raises(asyncio.CancelledError):
            async with shadow.paused_main_container(environment):
                raise AssertionError("measurement must not start")

        assert unpaused.is_set()
        assert transitions == [True, False]

    asyncio.run(run())


def test_cancelled_docker_pause_terminates_and_reaps_process(monkeypatch) -> None:
    async def run() -> None:
        communicate_started = asyncio.Event()
        blocked = asyncio.Event()

        async def communicate():
            communicate_started.set()
            await blocked.wait()

        process = SimpleNamespace(
            communicate=communicate,
            returncode=None,
            terminate=Mock(),
            wait=AsyncMock(),
        )
        monkeypatch.setattr(
            shadow.asyncio,
            "create_subprocess_exec",
            AsyncMock(return_value=process),
        )

        pause = asyncio.create_task(shadow._set_container_paused("container-1", paused=True))
        await communicate_started.wait()
        pause.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pause

        process.terminate.assert_called_once_with()
        process.wait.assert_awaited_once_with()

    asyncio.run(run())


def test_task_without_cpu_count_runs_without_lease(monkeypatch, caplog) -> None:
    async def run() -> None:
        allocator = SimpleNamespace(acquire=AsyncMock())
        monkeypatch.setattr(shadow, "get_host_cpu_allocator", lambda: allocator)

        lease = await shadow.acquire_cpu_lease(SimpleNamespace(effective_cpus=None))

        assert lease is None
        allocator.acquire.assert_not_awaited()
        assert "no effective CPU count" in caplog.text

    asyncio.run(run())


def test_task_without_cpu_count_uses_serial_unpinned_pool(tmp_path, monkeypatch) -> None:
    async def run() -> None:
        allocator = HostCpuAllocator(
            (CpuCore(logical_cpus=(0,), core_id=0, socket_id=0, numa_node=0),)
        )
        monkeypatch.setattr(shadow, "get_host_cpu_allocator", lambda: allocator)
        monkeypatch.setattr(
            shadow,
            "spawn_shadow",
            AsyncMock(side_effect=[SimpleNamespace(name="a"), SimpleNamespace(name="b")]),
        )
        active = 0
        max_active = 0

        async def run_in_shadow(*_args, **_kwargs) -> ShadowRunResult:
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            await asyncio.sleep(0)
            active -= 1
            return ShadowRunResult(
                exit_code=0,
                oom_killed=False,
                stdout='{"correct":true,"value":1}\n',
            )

        monkeypatch.setattr(shadow, "run_in_shadow", run_in_shadow)
        monkeypatch.setattr(shadow, "teardown_shadow", AsyncMock(return_value=None))
        shadow.configure_shared_shadow_pool(2)
        paths = TrialPaths(trial_dir=tmp_path / "trial")
        paths.mkdir()

        await shadow.run_measurement(
            SimpleNamespace(effective_cpus=None),
            shadow.EvaluationSnapshot("snapshot"),
            "bash /tests/test.sh",
            n=2,
            timeout_sec=30,
            trial_paths=paths,
            environment_name="demo",
            base_session_id="trial",
        )

        assert max_active == 1

    asyncio.run(run())
