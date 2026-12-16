"""Agent phase budgets exclude host maintenance and retain cancellation semantics."""

import asyncio
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from harbor.models.trial.result import StepResult
from harbor.trial.errors import AgentTimeoutError
from harbor.trial.hooks import TrialEvent
from harbor.trial.single_step import SingleStepTrial


def make_trial() -> SingleStepTrial:
    trial = object.__new__(SingleStepTrial)
    trial._agent_phase_timeout = None
    trial._agent_phase_paused = False
    trial._agent_phase_paused_sec = 0.0
    trial.agent = SimpleNamespace(extra_env={}, run=AsyncMock(), resume=AsyncMock())
    trial.agent_environment = SimpleNamespace(
        with_default_user=lambda user: nullcontext(),
        scoped_exec_env=lambda env: nullcontext(),
    )
    trial._emit = AsyncMock()
    trial._network_plan = MagicMock(
        return_value=SimpleNamespace(agent_env_baseline=None, agent_phase=None)
    )
    trial._phase_network_policy = MagicMock(return_value=nullcontext())
    trial._log_context = MagicMock(return_value=nullcontext())
    return trial


async def run_phase(trial, *, timeout_sec=0.04, resume=False):
    target = StepResult(step_name="task")
    await trial._run_agent_phase(
        target=target,
        instruction="continue",
        timeout_sec=timeout_sec,
        user=None,
        resume=resume,
    )
    return target


@pytest.mark.asyncio
@pytest.mark.parametrize("resume", [False, True])
async def test_pause_outlasts_phase_budget_and_then_timeout_resumes(resume):
    trial = make_trial()
    events = []

    async def work(**kwargs):
        with trial.pause_agent_time():
            await asyncio.sleep(0.08)
            events.append("maintenance finished")
        try:
            await asyncio.Future()
        finally:
            events.append("work cancelled")

    (trial.agent.resume if resume else trial.agent.run).side_effect = work
    with pytest.raises(AgentTimeoutError):
        await asyncio.wait_for(run_phase(trial, resume=resume), timeout=1)
    assert events == ["maintenance finished", "work cancelled"]
    assert trial._agent_phase_paused_sec >= 0.08
    assert trial._agent_phase_timeout is None
    assert not trial._agent_phase_paused
    assert [call.args[0] for call in trial._emit.await_args_list] == [
        TrialEvent.AGENT_START,
        TrialEvent.AGENT_END,
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout_sec", [None, 10])
async def test_nested_and_sequential_pauses_count_once_and_reset(
    monkeypatch, timeout_sec
):
    trial = make_trial()
    loop = asyncio.get_running_loop()
    clock = [loop.time()]

    async def work(**kwargs):
        clock[0] += 2
        with trial.pause_agent_time():
            clock[0] += 10
            with trial.pause_agent_time():
                clock[0] += 20
            clock[0] += 30
        with trial.pause_agent_time():
            clock[0] += 40
        clock[0] += 3
        await asyncio.sleep(0)

    trial.agent.run.side_effect = work
    with monkeypatch.context() as patch:
        patch.setattr(loop, "time", lambda: clock[0])
        target = await run_phase(trial, timeout_sec=timeout_sec)
    assert trial._agent_phase_paused_sec == 100
    assert target.agent_execution.finished_at is not None
    with (
        pytest.raises(RuntimeError, match="outside an agent phase"),
        trial.pause_agent_time(),
    ):
        pass
    trial.agent.run.side_effect = None
    await run_phase(trial)
    assert trial._agent_phase_paused_sec == 0


@pytest.mark.asyncio
async def test_maintenance_timeout_does_not_disable_phase_timeout():
    trial = make_trial()
    events = []

    async def work(**kwargs):
        try:
            with trial.pause_agent_time():
                try:
                    async with asyncio.timeout(0):
                        await asyncio.sleep(0)
                finally:
                    events.append("maintenance cleanup")
        except TimeoutError:
            events.append("maintenance failed")
        await asyncio.Future()

    trial.agent.run.side_effect = work
    with pytest.raises(AgentTimeoutError):
        await asyncio.wait_for(run_phase(trial), timeout=1)
    assert events == ["maintenance cleanup", "maintenance failed"]
    assert trial._agent_phase_timeout is None


@pytest.mark.asyncio
async def test_external_cancellation_propagates_during_pause():
    trial = make_trial()
    entered = asyncio.Event()
    cleaned = asyncio.Event()

    async def work(**kwargs):
        with trial.pause_agent_time():
            try:
                entered.set()
                await asyncio.Future()
            finally:
                await asyncio.sleep(0)
                cleaned.set()

    trial.agent.run.side_effect = work
    task = asyncio.create_task(run_phase(trial))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cleaned.is_set()
    assert trial._agent_phase_timeout is None
    assert not trial._agent_phase_paused


@pytest.mark.asyncio
async def test_pausing_one_trial_does_not_pause_another():
    first, second = make_trial(), make_trial()
    entered, release = asyncio.Event(), asyncio.Event()

    async def paused(**kwargs):
        with first.pause_agent_time():
            entered.set()
            await release.wait()

    async def waiting(**kwargs):
        await asyncio.Future()

    first.agent.run.side_effect = paused
    second.agent.run.side_effect = waiting
    async with asyncio.TaskGroup() as group:
        task = group.create_task(run_phase(first))
        await entered.wait()
        try:
            with pytest.raises(AgentTimeoutError):
                await asyncio.wait_for(run_phase(second), timeout=1)
            assert not task.done()
        finally:
            release.set()
    assert second._agent_phase_paused_sec == 0


@pytest.mark.asyncio
async def test_agent_failure_closes_pause_and_keeps_original_exception():
    trial = make_trial()

    async def work(**kwargs):
        with trial.pause_agent_time():
            await asyncio.sleep(0)
            raise OSError("snapshot failed")

    trial.agent.run.side_effect = work
    with pytest.raises(OSError, match="snapshot failed"):
        await run_phase(trial)
    assert trial._agent_phase_timeout is None
    assert not trial._agent_phase_paused


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout_sec", [0, -1])
async def test_exhausted_budget_does_not_start_agent(timeout_sec):
    trial = make_trial()
    with pytest.raises(AgentTimeoutError):
        await run_phase(trial, timeout_sec=timeout_sec)
    trial.agent.run.assert_not_awaited()
    assert trial._agent_phase_timeout is None


@pytest.mark.asyncio
async def test_pause_cannot_revive_exhausted_budget(monkeypatch):
    trial = make_trial()
    loop = asyncio.get_running_loop()
    clock = [loop.time()]
    entered = []

    async def work(**kwargs):
        clock[0] += 11
        with trial.pause_agent_time():
            entered.append(True)

    trial.agent.run.side_effect = work
    with monkeypatch.context() as patch:
        patch.setattr(loop, "time", lambda: clock[0])
        with pytest.raises(AgentTimeoutError):
            await run_phase(trial, timeout_sec=10)
    assert not entered
    assert trial._agent_phase_paused_sec == 0
