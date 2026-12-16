from __future__ import annotations

import asyncio
import logging
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from harbor.agents.factory import AgentFactory
from harbor.environments.base import ExecResult
from harbor.models.agent.context import AgentContext
from harbor.models.task.config import TaskConfig
from harbor.models.trial.config import AgentConfig
from harbor.trial.trial import Trial

from boxbox.terminus_boxbox.kernel import KernelState, ReviewResult, Trap
from perfrace.debug import agent as debug_agent
from perfrace.debug.agent import wrap


@pytest.mark.parametrize("fault", [False, True])
@pytest.mark.parametrize("outcome", ["saved", "failed", "cancelled", "snapshot_failed"])
def test_wrapper_captures_multiple_boundaries_and_resumes_without_native_run(
    tmp_path, monkeypatch, fault, outcome
):
    controller = AgentFactory.create_agent_from_config(
        wrap(
            AgentConfig(
                import_path="perfrace.installed.terminus_boxbox:TerminusBoxBoxAgent",
                model_name="unit-test",
            )
        ),
        logs_dir=tmp_path / "agent",
    )
    agent = controller.agent
    kernel = agent._kernel
    kernel.bind(commit="a" * 40)
    kernel._read_candidate_commit = AsyncMock(return_value="a" * 40)
    runtime = kernel.active_runtime
    runtime.ensure_agent_session = AsyncMock()
    runtime._pending_chat_state = {
        "schema_version": 1,
        "messages": [
            {"role": "system", "content": runtime.system_prompt()},
            {"role": "user", "content": "original task"},
        ],
    }
    agent.run = AsyncMock(side_effect=AssertionError("debug owns execution"))
    agent.resume = AsyncMock(side_effect=AssertionError("debug owns execution"))
    environment = AsyncMock()
    environment.default_user = "root"
    environment.exec.return_value = ExecResult(stdout="", stderr="", return_code=0)
    context = AgentContext()
    trial = SimpleNamespace(
        agent=controller, pause_agent_time=nullcontext, logger=MagicMock(),
    )
    controller.bind_trial(trial)
    attempts = []
    prompts = []
    export_snapshot = agent.snapshot

    def snapshot():
        if outcome == "snapshot_failed" and kernel.sequence == 1:
            raise ValueError("invalid runtime state")
        return export_snapshot()

    agent.snapshot = snapshot

    async def work(instruction, environment, segment):
        assert not context.metadata["perfrace_verification_requested"]
        prompts.append(instruction)
        segment.n_input_tokens = 11
        if len(prompts) == 1 and fault:
            raise RuntimeError("terminal failed")
        if len(prompts) < 3:
            return Trap(cause="boxbox")
        return Trap(cause="submit") if len(prompts) == 3 else None

    async def review(environment, segment, **kwargs):
        segment.n_input_tokens = 7
        return ReviewResult()

    async def save(current_trial, destination, saved, exclude):
        assert current_trial is trial
        assert exclude == attempts
        assert runtime.review.await_count == saved["sequence"] - 1
        assert saved["state"] == "REVIEW_READY"
        assert saved["trap"]["result"] is None
        assert saved["runtime"]["task"] == "original task"
        destination.mkdir()
        attempts.append(destination)
        if outcome == "cancelled" and len(attempts) == 1:
            raise asyncio.CancelledError()
        return outcome != "failed"

    runtime.run_until_trap = AsyncMock(side_effect=work)
    runtime.review = AsyncMock(side_effect=review)
    monkeypatch.setattr(debug_agent, "capture_trial", save)

    async def exercise():
        if outcome == "cancelled":
            with pytest.raises(asyncio.CancelledError):
                await controller.run("original task", environment, context)
            runtime.review.assert_not_awaited()
            assert agent.snapshot()["sequence"] == 1
            await controller.resume("continue", environment, context)
        else:
            await controller.run("original task", environment, context)
        assert agent.execution_state is KernelState.TASK_READY
        assert context.metadata["perfrace_verification_requested"]
        assert context.n_input_tokens == 47
        assert prompts[0] == "original task"
        assert runtime.review.await_count == 2
        await controller.resume("Judge feedback", environment, context)
        assert prompts[-1].startswith("Judge feedback")
        assert runtime._task_instruction == "original task"
        assert not context.metadata["perfrace_verification_requested"]

    async def bounded_exercise():
        async with asyncio.timeout(5):
            await exercise()

    asyncio.run(bounded_exercise())
    sequences = [2] if outcome == "snapshot_failed" else [1, 2]
    assert attempts == [
        agent.logs_dir / "transitions" / f"{sequence:04d}" / "capture"
        for sequence in sequences
    ]
    if outcome == "snapshot_failed":
        trial.logger.warning.assert_called_once()
        assert "invalid runtime state" in str(trial.logger.warning.call_args.args[1])
    agent.run.assert_not_awaited()
    agent.resume.assert_not_awaited()


def test_wrapper_rejects_an_agent_without_debug_controls(tmp_path):
    with pytest.raises(ValueError, match="does not support debug control"):
        AgentFactory.create_agent_from_config(wrap(AgentConfig(name="nop")), logs_dir=tmp_path)


def test_native_initialization_and_lifecycle_keep_adapter_identity(tmp_path):
    config = wrap(
        AgentConfig(
            import_path="perfrace.installed.terminus_boxbox:TerminusBoxBoxAgent",
            model_name="unit-test",
            env={"OMP_NUM_THREADS": "4"},
            kwargs={"reasoning_effort": "high"},
        )
    )
    trial = SimpleNamespace(
        config=SimpleNamespace(
            agent=AgentConfig.model_validate_json(config.model_dump_json()),
            trial_name="capture",
        ),
        task=SimpleNamespace(config=TaskConfig()),
        paths=SimpleNamespace(agent_dir=tmp_path / "agent"),
        logger=logging.getLogger("test"),
        _effective_skills_dir="/skills",
        _id=uuid4(),
    )
    Trial._init_agent(trial)
    wrapper = trial.agent
    adapter = wrapper.agent
    assert wrapper.session_id == adapter.session_id == "capture__agent"
    assert wrapper.context_id == adapter.context_id == trial._id
    assert wrapper.extra_env == adapter.extra_env == {"OMP_NUM_THREADS": "4"}
    assert wrapper.to_agent_info() == adapter.to_agent_info()
    assert wrapper.to_agent_info().name == "terminus-boxbox"
    assert adapter.skills_dir == "/skills"
    assert "wrapped_agent" not in adapter._kernel._constructor
    assert adapter._kernel._constructor["reasoning_effort"] == "high"

    environment = SimpleNamespace()
    context = AgentContext()
    adapter.setup = AsyncMock()
    adapter.populate_context_post_run = MagicMock()
    adapter._kernel.step = AsyncMock(side_effect=AssertionError("zero budget must not run"))

    async def exercise():
        await wrapper.setup(environment)
        wrapper.populate_context_post_run(context)
        await wrapper.finalize("finish", environment, context, timeout_sec=0)

    asyncio.run(exercise())
    adapter.setup.assert_awaited_once_with(environment)
    adapter.populate_context_post_run.assert_called_once_with(context)
    adapter._kernel.step.assert_not_awaited()
    assert adapter.execution_state.value == "DONE"


def test_capture_without_trial_binding_fails_before_execution(tmp_path):
    wrapper = AgentFactory.create_agent_from_config(
        wrap(
            AgentConfig(
                import_path="perfrace.installed.terminus_boxbox:TerminusBoxBoxAgent",
                model_name="unit-test",
            )
        ),
        logs_dir=tmp_path,
    )
    wrapper.agent.step = AsyncMock()
    with pytest.raises(RuntimeError, match="requires a bound trial"):
        asyncio.run(wrapper.run("task", SimpleNamespace(), AgentContext()))
    wrapper.agent.step.assert_not_awaited()


def test_replay_wrapper_stops_at_review_done_without_capture_or_task_continuation(
    tmp_path, monkeypatch
):
    wrapper = AgentFactory.create_agent_from_config(
        wrap(
            AgentConfig(
                import_path="perfrace.installed.terminus_boxbox:TerminusBoxBoxAgent",
                model_name="unit-test",
            ),
            until="REVIEW_DONE",
        ),
        logs_dir=tmp_path,
    )
    agent = wrapper.agent
    kernel = agent._kernel
    kernel.bind(commit="a" * 40)
    kernel._read_candidate_commit = AsyncMock(return_value="a" * 40)
    runtime = kernel.active_runtime
    runtime.set_task_instruction("original task")
    runtime.review = AsyncMock(return_value=ReviewResult())
    runtime.run_until_trap = AsyncMock(side_effect=AssertionError("must stop before task work"))
    agent.snapshot = MagicMock(side_effect=AssertionError("replay must not snapshot"))
    save = AsyncMock(side_effect=AssertionError("replay must not capture"))
    monkeypatch.setattr(debug_agent, "capture_trial", save)
    environment = AsyncMock()
    environment.exec.return_value = ExecResult(return_code=0, stdout="")
    context = AgentContext()

    async def exercise():
        await kernel._enter(Trap(cause="boxbox"), environment)
        await wrapper.run("", environment, context)
        assert wrapper.execution_state is KernelState.REVIEW_DONE
        await wrapper.resume("", environment, context)

    asyncio.run(exercise())
    assert runtime._task_instruction == "original task"
    runtime.review.assert_awaited_once()
    runtime.run_until_trap.assert_not_awaited()
    agent.snapshot.assert_not_called()
    save.assert_not_awaited()
    assert "until" not in kernel._constructor
