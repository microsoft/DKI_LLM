from __future__ import annotations

import asyncio
import json
import logging
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from perfrace.run.snapshot_source import collect, make_baseline, restore
from perfrace.run.snapshots import SnapshotRecorder, command
from perfrace.run.verifier import shadow
from perfrace.run.verifier.shadow import EvaluationSnapshot


def recorder(tmp_path: Path) -> SnapshotRecorder:
    baseline = tmp_path / "source-baseline"
    baseline.mkdir(parents=True)
    (baseline / "manifest.json").write_text(
        json.dumps({"status": "ok", "scope": {"original_files": ["app"], "ignore_files": {}}})
    )
    return SnapshotRecorder(
        task_dir=tmp_path / "task",
        environment=SimpleNamespace(task_env_config=SimpleNamespace(workdir="/workspace")),
        trial_dir=tmp_path,
        task_checksum="task",
        logger=logging.getLogger(__name__),
    )


@pytest.mark.parametrize(
    "failure", [OSError("disk unavailable"), TimeoutError("export timed out")]
)
def test_capture_failure_writes_status_and_timing_without_raising(tmp_path: Path, failure) -> None:
    capture = recorder(tmp_path)
    capture._export = AsyncMock(side_effect=failure)
    elapsed = asyncio.run(capture.capture(EvaluationSnapshot("image"), name="one"))
    destination = tmp_path / "checkpoints/one/candidate"
    assert json.loads((destination / "manifest.json").read_text())["status"] == "failed"
    timing = json.loads((destination / "timing.json").read_text())
    assert timing["status"] == "failed"
    assert 0 <= timing["total_sec"] <= elapsed
    assert not (destination / "changes.patch").exists()


def test_capture_survives_destination_creation_failure(tmp_path: Path, monkeypatch) -> None:
    capture = recorder(tmp_path)
    original = Path.mkdir

    def fail_destination(path, *args, **kwargs):
        if path.name == "candidate":
            raise OSError("disk full")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", fail_destination)
    asyncio.run(capture.capture(EvaluationSnapshot("image"), name="one"))


@pytest.mark.parametrize("fresh_image", [False, True])
def test_capture_worker_produces_recoverable_source_and_timing(
    tmp_path: Path, monkeypatch, fresh_image
) -> None:
    capture = recorder(tmp_path / "trial")
    capture.timeout_sec = 5
    capture.environment.session_id = "source"
    capture.environment.resolve_service_container_id = AsyncMock(return_value="main")
    commit = AsyncMock()
    remove = AsyncMock()
    pause = AsyncMock()
    monkeypatch.setattr(shadow, "commit_snapshot", commit)
    monkeypatch.setattr(shadow, "remove_snapshot", remove)
    monkeypatch.setattr(shadow, "_set_container_paused", pause)
    workspace = tmp_path / "workspace"
    (workspace / "app").mkdir(parents=True)
    (workspace / "app/main.py").write_text("before")
    collect(workspace, {"original_files": ["app"]}, tmp_path / "base")
    make_baseline(
        tmp_path / "base",
        capture.trial_dir / "source-baseline",
        {},
    )
    (workspace / "app/main.py").write_text("after")
    baseline = capture.trial_dir / "source-baseline/manifest.json"
    collect(
        workspace,
        json.loads(baseline.read_text())["scope"],
        tmp_path / "current",
        baseline_manifest=baseline,
    )

    async def export(snapshot, destination, timing, **kwargs):
        if fresh_image:
            assert snapshot.tag == commit.await_args.args[1]
        else:
            assert snapshot.tag == "evaluated-image"
        remove.assert_not_awaited()
        shutil.copytree(tmp_path / "current", destination / "export")
        return "sha256:exact-image"

    capture._export = export

    async def run_capture():
        task = asyncio.create_task(
            capture.capture_current(name="one")
            if fresh_image
            else capture.capture(EvaluationSnapshot("evaluated-image"), name="one")
        )
        # Restricted sandboxes may forbid the socketpair writes used by asyncio's
        # child watcher. Timer ticks let it process queued completion callbacks.
        while not task.done():
            await asyncio.sleep(0.01)
        await task

    asyncio.run(run_capture())
    checkpoint = capture.trial_dir / "checkpoints/one"
    manifest = json.loads((checkpoint / "candidate/manifest.json").read_text())
    assert manifest["image_id"] == "sha256:exact-image"
    assert json.loads((checkpoint / "candidate/timing.json").read_text())["status"] == "ok"
    restore(checkpoint, tmp_path / "restored")
    assert (tmp_path / "restored/app/main.py").read_text() == "after"
    if fresh_image:
        commit.assert_awaited_once()
        remove.assert_awaited_once_with(commit.await_args.args[1])
        assert [call.kwargs["paused"] for call in pause.await_args_list] == [True, False]
        timing = json.loads((checkpoint / "candidate/timing.json").read_text())
        assert timing["image_sec"] >= 0
        assert timing["image_cleanup_sec"] >= 0
    else:
        commit.assert_not_awaited()
        remove.assert_not_awaited()


def test_capture_timeout_cancels_export_and_records_failure(tmp_path: Path) -> None:
    capture = recorder(tmp_path)
    capture.timeout_sec = 0.01
    cancelled = []

    async def export(*args, **kwargs):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.append(True)

    capture._export = export
    asyncio.run(capture.capture(EvaluationSnapshot("image"), name="one"))
    assert cancelled == [True]
    timing = json.loads((tmp_path / "checkpoints/one/candidate/timing.json").read_text())
    assert timing["status"] == "failed"
    assert timing["error"] == "TimeoutError"


def test_current_capture_cleanup_has_a_separate_deadline(tmp_path, monkeypatch) -> None:
    capture = recorder(tmp_path)
    capture.timeout_sec = 0.02
    capture.environment.session_id = "trial"
    capture.environment.resolve_service_container_id = AsyncMock(return_value="main")
    monkeypatch.setattr(shadow, "commit_snapshot", AsyncMock())
    monkeypatch.setattr(shadow, "_set_container_paused", AsyncMock())

    async def remove(tag):
        await asyncio.sleep(0.04)

    monkeypatch.setattr(shadow, "remove_snapshot", remove)
    destination = tmp_path / "checkpoints/one/candidate"

    async def save(image, *, name):
        destination.mkdir(parents=True)
        (destination / "manifest.json").write_text('{"status":"ok"}')

    capture.capture = save
    asyncio.run(capture.capture_current(name="one"))

    assert json.loads((destination / "manifest.json").read_text())["status"] == "ok"
    timing = json.loads((destination / "timing.json").read_text())
    assert timing["image_cleanup_sec"] > capture.timeout_sec
    assert timing["status"] == "ok"


def test_cancelled_export_removes_collector_before_returning(tmp_path, monkeypatch) -> None:
    import perfrace.run.snapshots as module

    events = []

    async def docker(*args):
        events.append(args[1])
        if args[1] == "start":
            raise asyncio.CancelledError()
        return "sha256:image"

    monkeypatch.setattr(module, "command", docker)
    capture = recorder(tmp_path)
    owner = EvaluationSnapshot("image")
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(capture.capture(owner, name="one"))
    assert events == ["create", "inspect", "start", "rm"]
    assert not owner.cleanup_failed
    assert (
        json.loads((tmp_path / "checkpoints/one/candidate/manifest.json").read_text())["status"]
        == "failed"
    )


def test_command_cancellation_terminates_and_reaps_process_group(tmp_path) -> None:
    pid_file = tmp_path / "pids"
    script = (
        "import os, pathlib, subprocess, sys, time; "
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()) + ' ' + str(child.pid)); "
        "time.sleep(60)"
    )

    async def run():
        task = asyncio.create_task(command(sys.executable, "-c", script, str(pid_file)))
        try:
            async with asyncio.timeout(3):
                while not pid_file.exists():
                    await asyncio.sleep(0.01)
            task.cancel()
            while not task.done():
                await asyncio.sleep(0.01)
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())
    parent, child = map(int, pid_file.read_text().split())
    assert not Path(f"/proc/{parent}").exists()
    child_stat = Path(f"/proc/{child}/stat")
    assert not child_stat.exists() or child_stat.read_text().split()[2] == "Z"


@pytest.mark.parametrize("leased", [False, True])
def test_collector_inherits_trial_cpus_and_receives_the_readonly_baseline(
    tmp_path, monkeypatch, leased
):
    import perfrace.run.snapshots as module
    from perfrace.run.services.resources import (
        CpuCore,
        HostCpuAllocator,
        bind_environment_cpu_lease,
        get_environment_cpu_lease,
        unbind_environment_cpu_lease,
    )

    capture = recorder(tmp_path / "trial")
    package = capture.task_dir / "environment/workspace"
    package.mkdir(parents=True)
    (package / "code").write_text("packaged source")
    specs = []
    mounts = []
    cpu_sets = []

    async def docker(*args):
        if args[1] == "create":
            cpu_sets.append(
                args[args.index("--cpuset-cpus") + 1] if "--cpuset-cpus" in args else None
            )
            config = next(arg for arg in args if "dst=/__perfrace_config.json" in arg)
            path = config.split("src=", 1)[1].split(",dst=", 1)[0]
            specs.append(json.loads(Path(path).read_text()))
            mounts.append([arg for arg in args if "dst=/__perfrace_baseline.json" in arg])
        if args[1] == "inspect":
            return "0" if args[-1] == "{{.State.ExitCode}}" else "sha256:image"
        return ""

    monkeypatch.setattr(module, "command", docker)

    async def export():
        allocator = HostCpuAllocator(
            (CpuCore(logical_cpus=(2, 3), core_id=1, socket_id=0, numa_node=0),)
        )
        lease = await allocator.acquire(2) if leased else None
        if lease is not None:
            bind_environment_cpu_lease(capture.environment, lease)
        try:
            for initial in [True, False]:
                temporary = tmp_path / ("first" if initial else "second")
                temporary.mkdir()
                timing = {"export_sec": 0}
                await capture._export(
                    EvaluationSnapshot("image"), temporary, timing, baseline=initial
                )
            assert get_environment_cpu_lease(capture.environment) is lease
            if lease is not None:
                with pytest.raises(TimeoutError):
                    await asyncio.wait_for(allocator.acquire(2), timeout=0.01)
        finally:
            if lease is not None:
                unbind_environment_cpu_lease(capture.environment)
                await lease.release()

    asyncio.run(export())
    assert "baseline_manifest" not in specs[0]
    assert specs[1]["baseline_manifest"] == "/__perfrace_baseline.json"
    assert mounts[0] == []
    assert len(mounts[1]) == 1 and mounts[1][0].endswith(",readonly")
    assert cpu_sets == (["2,3", "2,3"] if leased else [None, None])


def test_concurrent_collectors_use_disjoint_trial_cpu_sets(tmp_path, monkeypatch):
    import perfrace.run.snapshots as module
    from perfrace.run.services.resources import (
        CpuCore,
        HostCpuAllocator,
        bind_environment_cpu_lease,
        unbind_environment_cpu_lease,
    )

    captures = [recorder(tmp_path / name) for name in ("first", "second")]
    cpu_sets = []

    async def run():
        both_created = asyncio.Event()

        async def docker(*args):
            if args[1] == "create":
                cpu_sets.append(set(map(int, args[args.index("--cpuset-cpus") + 1].split(","))))
                if len(cpu_sets) == 2:
                    both_created.set()
                await asyncio.wait_for(both_created.wait(), timeout=1)
            if args[1] == "inspect":
                return "0" if args[-1] == "{{.State.ExitCode}}" else "sha256:image"
            return ""

        monkeypatch.setattr(module, "command", docker)
        cores = tuple(
            CpuCore(logical_cpus=(n, n + 1), core_id=n // 2, socket_id=0, numa_node=0)
            for n in (0, 2)
        )
        leases = []
        try:
            for capture in captures:
                # Separate allocators model isolated Trial worker processes.
                allocator = HostCpuAllocator(cores, lock_dir=tmp_path / "locks")
                lease = await allocator.acquire(2)
                leases.append(lease)
                bind_environment_cpu_lease(capture.environment, lease)
            await asyncio.gather(
                *(
                    capture._export(
                        EvaluationSnapshot("image"),
                        capture.trial_dir,
                        {"export_sec": 0},
                        baseline=False,
                    )
                    for capture in captures
                )
            )
            assert cpu_sets == [set(lease.cpus) for lease in leases]
            assert cpu_sets[0].isdisjoint(cpu_sets[1])
        finally:
            for capture, lease in zip(captures, leases):
                unbind_environment_cpu_lease(capture.environment)
                await lease.release()

    asyncio.run(run())
