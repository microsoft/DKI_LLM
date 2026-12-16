from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from harbor.agents.terminus_2.terminus_2 import Command
from harbor.environments.base import ExecResult
from harbor.llms.base import LLMResponse
from harbor.llms.chat import Chat
from harbor.models.agent.context import AgentContext
from harbor.models.metric import UsageInfo
from litellm.exceptions import ContentPolicyViolationError

from boxbox.terminus_boxbox.kernel import (
    Kernel,
    KernelState,
    ReviewResult,
    RuntimeState,
    Trap,
)
from boxbox.terminus_boxbox.kernel.validation import VALIDATION_PYTHON
from boxbox.terminus_boxbox.terminus import review
from boxbox.terminus_boxbox.terminus.agent import (
    _PERSISTENT_SHELL_PREAMBLE,
    Terminus,
    ToolCallResponse,
)
from boxbox.terminus_boxbox.terminus.boxbox import (
    REVIEW_COOLDOWN_SEC,
    REVIEW_TRAJECTORY_NAME,
    ReviewContextCapture,
    ReviewContextPhase,
    ReviewContextWindow,
)
from boxbox.terminus_boxbox.terminus.tmux_session import TmuxSession
from perfrace.installed.terminus_boxbox import TerminusBoxBoxAgent


class FakeRuntime:
    def __init__(
        self,
        logs_dir: Path,
        *,
        conversation: list[str] | None = None,
    ) -> None:
        self.logs_dir = logs_dir
        self.timeout = 0
        self.conversation = conversation or ["target history"]
        self.session = SimpleNamespace(stop=AsyncMock(), start=AsyncMock())
        self.used = False
        self.trap: Trap | None = None
        self.reviewers = []
        self.fault_reports = []
        self.review_result = ReviewResult()
        self.accepted_boundaries: list[tuple[int, int]] = []
        self.restart_count = 0
        self.reconcile_count = 0

    async def review(
        self,
        environment,
        context,
        *,
        sequence,
        reviewer,
        fault_report,
    ) -> ReviewResult:
        self.reviewers.append(reviewer)
        self.fault_reports.append(fault_report)
        context.n_input_tokens = 7
        context.n_output_tokens = 3
        context.cost_usd = 0.25
        context.rollout_details = [{"sequence": sequence}]
        return self.review_result

    def export_state(self) -> RuntimeState:
        return RuntimeState.capture({"format": "v1", "conversation": list(self.conversation)})

    def import_state(self, state: RuntimeState) -> None:
        self.conversation = list(state.data["conversation"])

    def snapshot(self) -> dict:
        return self.export_state().data

    async def capture_state(self) -> RuntimeState:
        return RuntimeState.capture(self.snapshot())

    def restore(self, snapshot: dict) -> None:
        self.import_state(RuntimeState.capture(snapshot))

    def pause_time(self):
        return nullcontext()

    def release_session(self):
        if self.session is None:
            raise RuntimeError("no session")
        session = self.session
        self.session = None
        return session

    def attach_session(self, session):
        if self.session is not None:
            raise RuntimeError("session already attached")
        self.session = session
        return session

    async def restart_session(self, session):
        self.restart_count += 1
        await session.stop()
        await session.start()
        return session

    def prepare_resume(self, instruction: str) -> str:
        return instruction

    def reconcile_review_trajectory(self) -> None:
        self.reconcile_count += 1

    def mark_harness_context_accepted(
        self,
        through_sequence: int,
        through_offset: int,
    ) -> None:
        self.accepted_boundaries.append((through_sequence, through_offset))

    async def ensure_agent_session(self) -> None:
        return None

    def set_task_instruction(self, instruction: str) -> None:
        self.task_instruction = instruction

    def configure_target_phase(self, *, boxbox_enabled: bool) -> None:
        self.boxbox_enabled = boxbox_enabled

    async def run_until_trap(self, instruction, environment, context) -> Trap | None:
        self.used = True
        return self.trap


class MutatingRuntime(FakeRuntime):
    def import_state(self, state: RuntimeState) -> None:
        state.data["conversation"].append("corrupted")
        raise ValueError("migration failed")


class SessionMismatchRuntime(FakeRuntime):
    def attach_session(self, session):
        super().attach_session(session)
        return object()


def make_environment() -> AsyncMock:
    environment = AsyncMock()
    environment.default_user = "root"
    environment.task_env_config.workdir = "/workspace"
    environment.exec.return_value = ExecResult(stdout="", stderr="", return_code=0)
    return environment


def configure_bundle_download(environment: AsyncMock, repository: Path) -> None:
    async def download(*, source_path, target_path):
        subprocess.run(
            ["git", "-C", str(repository), "bundle", "create", str(target_path), "HEAD"],
            check=True,
        )

    environment.download_file.side_effect = download


def make_agent(tmp_path: Path, **kwargs) -> TerminusBoxBoxAgent:
    return TerminusBoxBoxAgent(
        logs_dir=tmp_path,
        model_name="gpt-test",
        extra_env={
            "LLM_BASE_URL": "http://host.docker.internal:4001/v1",
            "LLM_API_KEY": "test-key",
        },
        reasoning_effort="high",
        max_turns=2,
        **kwargs,
    )


def bind_kernel(
    tmp_path: Path,
    *,
    runtime_class: type[FakeRuntime] = FakeRuntime,
    **runtime_kwargs,
) -> Kernel:
    kernel = Kernel(
        runtime_class=runtime_class,
        logs=tmp_path,
        constructor={"logs_dir": tmp_path / "active", **runtime_kwargs},
    )
    kernel.bind(commit="a" * 40)
    return kernel


async def run_review(kernel: Kernel, environment) -> None:
    """Enter and execute a review without running a task model."""
    await kernel._enter(Trap(cause="boxbox"), environment)
    await kernel.step("", environment, AgentContext())
    assert kernel.state is KernelState.REVIEW_DONE


@pytest.mark.parametrize("cause", ["submit", "boxbox", "fault"])
def test_trap_preserves_runtime_defined_entry_state(tmp_path, cause):
    kernel = bind_kernel(tmp_path)
    data = {"arbitrary_component": {"cursor": 17}, "conversation": ["before trap"]}
    kernel.active_runtime.capture_state = AsyncMock(return_value=RuntimeState.capture(data))
    trap = asyncio.run(kernel._enter(Trap(cause=cause), make_environment()))

    saved = json.loads((tmp_path / trap.state).read_text())
    assert saved["cause"] == cause and saved["origin"] == "a" * 40
    assert saved["runtime"] == data and saved["error"] is None
    assert kernel.state is (KernelState.TASK_READY if cause == "submit" else KernelState.REVIEW_READY)
    data["arbitrary_component"]["cursor"] = 99
    assert json.loads((tmp_path / trap.state).read_text())["runtime"]["arbitrary_component"]["cursor"] == 17
    assert (tmp_path / trap.state).stat().st_mode & 0o777 == 0o644
    assert not list((tmp_path / "traps").glob("*.tmp"))


@pytest.mark.parametrize("failure", ["export", "serialization"])
def test_trap_capture_failure_is_recorded_without_blocking_review(tmp_path, failure):
    kernel = bind_kernel(tmp_path)
    kernel.active_runtime.capture_state = (
        AsyncMock(side_effect=ValueError("broken component")) if failure == "export"
        else AsyncMock(return_value=RuntimeState.capture({"unserializable": object()}))
    )
    trap = asyncio.run(kernel._enter(Trap(cause="boxbox"), make_environment()))
    saved = json.loads((tmp_path / trap.state).read_text())
    assert saved["runtime"] is None
    assert saved["error"]["type"] == ("ValueError" if failure == "export" else "TypeError")
    assert kernel.state is KernelState.REVIEW_READY


def test_cancelled_capture_does_not_publish_an_entry(tmp_path):
    kernel = bind_kernel(tmp_path)
    kernel.active_runtime.capture_state = AsyncMock(side_effect=asyncio.CancelledError())
    trap = Trap(cause="boxbox")
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(kernel._enter(trap, make_environment()))
    assert kernel.trap is None and trap.state is None
    assert kernel.state is KernelState.TASK_READY
    assert not list(tmp_path.glob("traps/*.json"))


@pytest.mark.parametrize("broken_terminal", [False, True])
def test_runtime_capture_keeps_conversation_and_component_state(tmp_path, broken_terminal):
    runtime = make_agent(tmp_path)._kernel.active_runtime
    runtime.set_task_instruction("saved task")
    runtime._marker_seq = 7
    terminal = {"previous_buffer": "old output", "history_and_screen": "retained output"}
    runtime._session = SimpleNamespace(export_state=(
        AsyncMock(side_effect=ValueError("terminal unavailable")) if broken_terminal
        else AsyncMock(return_value=terminal)
    ))
    saved = asyncio.run(runtime.capture_state()).data
    assert saved["task"] == "saved task" and saved["target"]["messages"]
    assert saved["loop"]["marker_seq"] == 7
    if broken_terminal:
        assert saved["components"]["terminal"]["error"]["message"] == "terminal unavailable"
    else:
        terminal["previous_buffer"] = "later output"
        assert saved["components"]["terminal"]["previous_buffer"] == "old output"
    json.dumps(saved, allow_nan=False)


@pytest.mark.parametrize("cause", [None, "boxbox"])
@pytest.mark.parametrize("cooldown", [None, 0.0, 120.0])
def test_runtime_snapshot_restores_review_continuity(
    tmp_path: Path, monkeypatch, cause: str | None, cooldown: float | None,
) -> None:
    monkeypatch.setattr(time, "time", lambda: 1_000.0)
    runtime = make_agent(tmp_path / "original")._kernel.active_runtime
    runtime.configure_target_phase(boxbox_enabled=True)
    runtime.set_task_instruction("optimize the target")
    runtime._pending_chat_state = {
        "schema_version": 1,
        "messages": [
            {"role": "system", "content": runtime.system_prompt()},
            {"role": "user", "content": "task history"},
        ],
    }
    runtime._review_trajectory_sequence = 5
    runtime._review_trajectory_phase = 2
    runtime._accepted_trajectory_sequence = 1
    runtime._accepted_trajectory_offset = 10
    runtime._last_presented_trajectory_sequence = 3
    runtime._last_presented_trajectory_offset = 30
    runtime._review_eligible = True
    runtime.mark_review_feedback_ready()
    runtime._review_cooldown_until = 1_000.0 + cooldown if cooldown is not None else None
    runtime._runtime_trap = Trap(cause=cause) if cause else None
    before = runtime.export_state().data
    assert "review" not in before
    path = tmp_path / "state.json"
    path.write_text(json.dumps(runtime.snapshot(), allow_nan=False))
    runtime._pending_chat_state["messages"].append({"role": "user", "content": "later"})

    # Time spent in storage must not consume the saved cooldown.
    monkeypatch.setattr(time, "time", lambda: 50_000.0)
    restored = make_agent(tmp_path / "restored")._kernel.active_runtime
    snapshot = json.loads(path.read_text())
    restored.restore(snapshot)
    after = restored.export_state().data
    assert after.pop("review_cooldown_until") == (
        50_000.0 + cooldown if cooldown is not None else None
    )
    before.pop("review_cooldown_until")
    assert after == before
    assert restored._session is None
    assert restored.snapshot() == snapshot
    run = AsyncMock(return_value=ReviewResult())
    monkeypatch.setattr(review, "run", run)
    asyncio.run(restored.review(
        make_environment(), AgentContext(), sequence=3, reviewer=object(), fault_report=None,
    ))
    assert run.await_args.kwargs["feedback_enabled"] is (cause == "boxbox")


@pytest.mark.parametrize("fault", [False, True])
def test_kernel_snapshot_resumes_same_review_after_provisional_runtime(
    tmp_path: Path, fault: bool,
) -> None:
    original = bind_kernel(tmp_path / "original")
    original._sequence = 2
    original._last_reviewed_fault_at = "2020-01-01T00:00:00Z"
    original.confirmed_runtime.session = None
    provisional = FakeRuntime(tmp_path / "provisional", conversation=["provisional history"])
    provisional.run_until_trap = AsyncMock(
        side_effect=RuntimeError("terminal failed") if fault else None,
        return_value=Trap(cause="boxbox"),
    )
    original._active = provisional
    original._active_commit = "b" * 40
    original._restore_runtime_repo = AsyncMock()
    environment = make_environment()
    asyncio.run(original.step("continue", environment, AgentContext()))
    path = tmp_path / "state.json"
    path.write_text(json.dumps(original.snapshot()))
    snapshot = json.loads(path.read_text())
    assert snapshot["state"] == "REVIEW_READY"
    assert snapshot["trap"]["origin"] == "b" * 40
    assert snapshot["active_commit"] == ("a" if fault else "b") * 40

    # Evidence is restored by the host, not reconstructed by Kernel.restore.
    logs = tmp_path / "restored"
    shutil.copytree(original._logs, logs)
    restored = Kernel(runtime_class=FakeRuntime, logs=logs, constructor={"logs_dir": logs})
    runtime = FakeRuntime(logs)
    restored._load_candidate = MagicMock(return_value=runtime)
    restored.restore(snapshot, source=tmp_path / "harness")
    assert restored.snapshot() == snapshot
    assert restored.confirmed_runtime is runtime
    assert restored.sequence == 3
    assert runtime.conversation == original.active_runtime.conversation
    assert not runtime.used
    restored._read_candidate_commit = AsyncMock(return_value=restored.active_commit)
    restored._enter = AsyncMock(side_effect=AssertionError("must not re-enter review"))
    runtime.trap = Trap(cause="submit")
    runtime.prepare_resume = MagicMock(side_effect=lambda instruction: instruction)
    context = AgentContext()
    entry = asyncio.run(restored.step("", environment, context))
    assert restored.state is KernelState.REVIEW_DONE
    assert len(runtime.reviewers) == 1
    assert context.n_input_tokens == 7
    assert not runtime.used
    assert restored.sequence == 3
    assert entry.origin == "b" * 40
    if fault:
        assert len((logs / "faults.jsonl").read_text().splitlines()) == 1
        assert runtime.fault_reports[0].last_reviewed_at == "2020-01-01T00:00:00Z"
    del restored._enter
    assert asyncio.run(restored.step("", environment, context)).cause == "submit"
    instruction = runtime.prepare_resume.call_args.args[0]
    assert ("provisional runtime faulted" in instruction) is fault
    assert restored.sequence == 3
    assert json.loads(path.read_text()) == snapshot


def test_kernel_restore_loads_saved_harness_without_setup(tmp_path: Path) -> None:
    original = make_agent(tmp_path / "original")._kernel
    original.bind(commit="a" * 40)
    runtime = original.active_runtime
    runtime.set_task_instruction("original task")
    runtime._runtime_trap = Trap(cause="boxbox")
    asyncio.run(original._enter(runtime._runtime_trap, make_environment()))
    snapshot = original.snapshot()
    restored = make_agent(tmp_path / "restored")._kernel
    restored.restore(snapshot, source=Path(review.__file__).parent)
    assert type(restored.active_runtime) is not type(runtime)
    assert restored.snapshot() == snapshot
    assert restored.active_runtime._session is None
    with pytest.raises(RuntimeError, match="fresh Kernel"):
        restored.restore(snapshot, source=Path(review.__file__).parent)


@pytest.fixture
def restored_adapter(tmp_path):
    original = make_agent(tmp_path / "original")
    kernel = original._kernel
    kernel.bind(commit="a" * 40)
    kernel._sequence = 2
    runtime = kernel.active_runtime
    runtime.set_task_instruction("saved task instruction")
    runtime._pending_chat_state = {
        "schema_version": 1,
        "messages": [
            {"role": "system", "content": runtime.system_prompt()},
            {"role": "user", "content": "saved task history"},
        ],
    }
    runtime._runtime_trap = Trap(cause="boxbox")
    asyncio.run(kernel._enter(runtime._runtime_trap, make_environment()))
    snapshot = original.snapshot()
    logs = tmp_path / "restored"
    shutil.copytree(original.logs_dir, logs)
    agent = make_agent(logs)
    agent.restore(snapshot, source=Path(review.__file__).parent)
    assert agent.snapshot() == snapshot
    assert snapshot["sequence"] == 3
    return agent


@pytest.mark.parametrize("fault", [False, True])
def test_adapter_steps_expose_saveable_boundaries_without_running_the_full_loop(tmp_path, fault):
    agent = make_agent(tmp_path)
    kernel = agent._kernel = bind_kernel(tmp_path)
    runtime = kernel.active_runtime
    runtime.run_until_trap = AsyncMock(side_effect=[
        RuntimeError("terminal failed") if fault else Trap(cause="boxbox"),
        Trap(cause="boxbox"),
        Trap(cause="submit"),
    ])
    kernel._read_candidate_commit = AsyncMock(return_value="a" * 40)
    environment = make_environment()
    context = AgentContext()

    async def exercise():
        assert agent.execution_state is KernelState.TASK_READY
        await agent.step("original task", environment, context, initial_task=True)
        assert runtime.task_instruction == "original task"
        assert runtime.run_until_trap.await_args.args[0] == "original task"

        for sequence in (1, 2):
            assert agent.execution_state is KernelState.REVIEW_READY
            assert len(runtime.reviewers) == sequence - 1
            saved = agent.snapshot()
            assert saved["sequence"] == sequence
            assert saved["trap"]["result"] is None
            assert saved["trap"]["cause"] == ("fault" if fault and sequence == 1 else "boxbox")
            assert agent.snapshot() == saved

            await agent.step("", environment, context)
            assert agent.execution_state is KernelState.REVIEW_DONE
            assert len(runtime.reviewers) == sequence
            assert runtime.run_until_trap.await_count == sequence
            with pytest.raises(RuntimeError, match="unhandled REVIEW_READY entry"):
                agent.snapshot()
            await agent.step("", environment, context)

        assert agent.trap.cause == "submit"
        assert agent.execution_state is KernelState.TASK_READY
        assert runtime.task_instruction == "original task"
        await agent.finalize("deliver", environment, context, timeout_sec=0)
        assert agent.execution_state is KernelState.DONE

    asyncio.run(exercise())


@pytest.mark.parametrize("failure", [None, OSError("terminal failed"), asyncio.CancelledError()])
def test_restored_adapter_setup_only_starts_a_new_terminal(restored_adapter, monkeypatch, failure):
    agent = restored_adapter
    kernel = agent._kernel
    runtime = kernel.active_runtime
    before = kernel.snapshot()
    terminal = SimpleNamespace(start=AsyncMock(side_effect=failure))
    create = MagicMock(return_value=terminal)
    monkeypatch.setitem(runtime.setup.__func__.__globals__, "TmuxSession", create)
    kernel.setup = AsyncMock(side_effect=AssertionError("must not initialize the harness again"))
    environment = make_environment()
    if failure is None:
        asyncio.run(agent.setup(environment))
    else:
        with pytest.raises(type(failure)) as caught:
            asyncio.run(agent.setup(environment))
        assert caught.value is failure
    assert runtime._session is terminal
    terminal.start.assert_awaited_once()
    assert create.call_args.kwargs["environment"] is environment
    kernel.setup.assert_not_awaited()
    environment.upload_dir.assert_not_awaited()
    assert not (agent.logs_dir / "initial-harness").exists()
    assert kernel.snapshot() == before


def test_restored_adapter_step_stops_after_review_before_task_continuation(restored_adapter):
    agent = restored_adapter
    kernel = agent._kernel
    runtime = kernel.active_runtime

    async def review_once(environment, context, **kwargs):
        context.n_input_tokens = 7
        return ReviewResult()

    runtime.review = AsyncMock(side_effect=review_once)
    runtime.run_until_trap = AsyncMock(return_value=Trap(cause="submit"))
    runtime.ensure_agent_session = AsyncMock()
    kernel._read_candidate_commit = AsyncMock(return_value=kernel.active_commit)
    environment = make_environment()
    context = AgentContext()
    trap = asyncio.run(agent.step("", environment, context))
    assert agent.execution_state is KernelState.REVIEW_DONE
    assert trap is agent.trap
    assert trap.result["outcome"] == "retained"
    assert kernel.sequence == 3
    assert context.n_input_tokens == 7
    runtime.review.assert_awaited_once()
    runtime.run_until_trap.assert_not_awaited()
    asyncio.run(agent.resume("", environment, context))
    assert agent.execution_state is KernelState.TASK_READY
    assert agent.trap.cause == "submit"
    assert context.metadata["perfrace_verification_requested"] is True
    runtime.review.assert_awaited_once()
    runtime.run_until_trap.assert_awaited_once()
    assert "independent harness review is complete" in runtime.run_until_trap.call_args.args[0]


def test_run_from_restored_review_preserves_task_instruction_and_history(restored_adapter):
    agent = restored_adapter
    kernel = agent._kernel
    runtime = kernel.active_runtime
    runtime.review = AsyncMock(return_value=ReviewResult())
    runtime.run_until_trap = AsyncMock(return_value=Trap(cause="submit"))
    runtime.ensure_agent_session = AsyncMock()
    kernel._read_candidate_commit = AsyncMock(return_value=kernel.active_commit)
    context = AgentContext()
    asyncio.run(agent.run("replacement instruction", make_environment(), context))
    assert runtime._task_instruction == "saved task instruction"
    assert runtime._pending_chat_state["messages"] == [
        {"role": "system", "content": runtime.system_prompt()},
        {"role": "user", "content": "saved task history"},
    ]
    assert "review" not in runtime.export_state().data
    assert kernel.sequence == 3
    assert agent.trap.cause == "submit"
    assert context.metadata["perfrace_verification_requested"] is True
    runtime.review.assert_awaited_once()


@pytest.mark.parametrize("failure", ["load", "import"])
def test_failed_kernel_restore_does_not_publish_partial_state(tmp_path: Path, failure: str) -> None:
    original = bind_kernel(tmp_path / "original")
    asyncio.run(original._enter(Trap(cause="boxbox"), make_environment()))
    snapshot = original.snapshot()
    pristine = json.dumps(snapshot)
    logs = tmp_path / "restored"
    kernel = Kernel(runtime_class=FakeRuntime, logs=logs, constructor={"logs_dir": logs})
    initial = kernel.active_runtime
    kernel._load_candidate = MagicMock(
        side_effect=ValueError("loading failed") if failure == "load" else None,
        return_value=MutatingRuntime(logs),
    )
    with pytest.raises(ValueError):
        kernel.restore(snapshot, source=tmp_path / "harness")
    assert kernel.state is KernelState.TASK_READY
    assert kernel.active_runtime is initial
    assert kernel.trap is None
    assert kernel.sequence == 0
    assert json.dumps(snapshot) == pristine
    kernel._load_candidate = MagicMock(return_value=FakeRuntime(logs))
    kernel.restore(snapshot, source=tmp_path / "harness")
    assert kernel.state is KernelState.REVIEW_READY


@pytest.mark.parametrize("state", [KernelState.TASK_READY, KernelState.REVIEW_DONE, KernelState.DONE])
def test_kernel_snapshot_rejects_other_boundaries(tmp_path: Path, state: KernelState) -> None:
    kernel = bind_kernel(tmp_path)
    kernel._state = state
    with pytest.raises(RuntimeError, match="unhandled REVIEW_READY"):
        kernel.snapshot()


@pytest.mark.parametrize("handling", [False, True])
def test_kernel_snapshot_rejects_started_review(tmp_path: Path, handling: bool) -> None:
    kernel = bind_kernel(tmp_path)
    asyncio.run(kernel._enter(Trap(cause="boxbox"), make_environment()))
    if handling:
        kernel._transitioning = True
    else:
        kernel.trap.result = {"outcome": "rollback-failed"}
    with pytest.raises(RuntimeError, match="unhandled REVIEW_READY"):
        kernel.snapshot()


@pytest.mark.parametrize("field,value", [
    ("schema_version", 2),
    ("state", "REVIEW_DONE"),
    ("sequence", 0),
    ("confirmed_commit", "b" * 40),
    ("trap", {"cause": "boxbox", "origin": None}),
    ("trap", {"cause": "fault", "origin": "a" * 40}),
    ("trap", {"cause": "boxbox", "origin": "a" * 40, "result": {}}),
])
def test_kernel_restore_rejects_invalid_entry_before_loading(
    tmp_path: Path, field: str, value,
) -> None:
    original = bind_kernel(tmp_path / "original")
    asyncio.run(original._enter(Trap(cause="boxbox"), make_environment()))
    snapshot = original.snapshot()
    snapshot[field] = value
    kernel = Kernel(runtime_class=FakeRuntime, logs=tmp_path, constructor={"logs_dir": tmp_path})
    kernel._load_candidate = MagicMock()
    with pytest.raises(ValueError):
        kernel.restore(snapshot, source=tmp_path / "harness")
    kernel._load_candidate.assert_not_called()
    assert kernel.state is KernelState.TASK_READY
    assert kernel.trap is None


@pytest.mark.parametrize("remaining", [-1, float("nan"), float("inf"), True])
def test_runtime_restore_rejects_invalid_cooldown(tmp_path: Path, remaining) -> None:
    runtime = make_agent(tmp_path)._kernel.active_runtime
    snapshot = runtime.snapshot()
    snapshot["review_cooldown_remaining_sec"] = remaining
    with pytest.raises(ValueError, match="cooldown"):
        runtime.restore(snapshot)


def test_capture_review_context_indexes_empty_epoch_and_delta(tmp_path: Path) -> None:
    runtime = make_agent(tmp_path)._kernel.active_runtime

    capture = runtime.capture_review_context()

    assert (capture.through_sequence, capture.through_offset) == (0, 0)
    assert (capture.accepted_sequence, capture.accepted_offset) == (0, 0)
    assert (capture.presented_sequence, capture.presented_offset) == (0, 0)
    empty_window = ReviewContextWindow(
        first_sequence=None,
        last_sequence=None,
        record_count=0,
        phases=(),
    )
    assert capture.epoch == empty_window
    assert capture.delta == empty_window


def test_review_prompt_locates_raw_evidence_and_empty_ranges(tmp_path: Path) -> None:
    runtime = make_agent(tmp_path / "active")._kernel.active_runtime
    reviewer = make_agent(tmp_path / "reviewer")._kernel.active_runtime
    reviewer.logs_dir = runtime.logs_dir / "transitions/0001/review"
    environment = make_environment()

    capture = asyncio.run(
        review.prepare_artifacts(runtime, reviewer, environment, feedback_enabled=False)
    )
    prompt = review.build_prompt(
        environment,
        sequence=1,
        fault_report=None,
        feedback_enabled=False,
        epoch_window=capture.epoch,
        delta_window=capture.delta,
    )

    assert capture.through_sequence == 0
    assert "/logs/agent/review-trajectory.jsonl" in prompt
    assert "/logs/agent/traps/*.json" in prompt
    assert "/logs/model-calls.jsonl" in prompt
    assert "/logs/model-calls/*.jsonl" in prompt
    assert "records: 0" in prompt
    assert "review_context" not in prompt
    environment.upload_file.assert_not_awaited()


def test_review_context_is_split_by_accepted_harness_epoch(tmp_path: Path) -> None:
    runtime = make_agent(tmp_path)._kernel.active_runtime
    journal = runtime.logs_dir / REVIEW_TRAJECTORY_NAME
    journal.parent.mkdir(parents=True, exist_ok=True)
    first_records = [
        {"schema_version": 1, "sequence": 1, "phase": 1, "kind": "step"},
        {"schema_version": 1, "sequence": 2, "phase": 1, "kind": "phase_end"},
    ]
    first_payload = "".join(f"{json.dumps(record)}\n" for record in first_records).encode()
    journal.write_bytes(first_payload)
    runtime._review_trajectory_sequence = 2

    first = runtime.capture_review_context()

    assert (
        first.epoch
        == first.delta
        == ReviewContextWindow(
            first_sequence=1,
            last_sequence=2,
            record_count=2,
            phases=(ReviewContextPhase(phase=1, step_count=1, complete=True),),
        )
    )
    runtime.mark_review_context_presented(first.through_sequence, first.through_offset)

    second_records = [
        {"schema_version": 1, "sequence": 3, "phase": 2, "kind": "step"},
        {"schema_version": 1, "sequence": 4, "phase": 2, "kind": "phase_end"},
    ]
    second_payload = "".join(f"{json.dumps(record)}\n" for record in second_records).encode()
    with journal.open("ab") as stream:
        stream.write(second_payload)
    runtime._review_trajectory_sequence = 4

    retained = runtime.capture_review_context()

    assert retained.epoch.record_count == 4
    assert retained.delta == ReviewContextWindow(
        first_sequence=3,
        last_sequence=4,
        record_count=2,
        phases=(ReviewContextPhase(phase=2, step_count=1, complete=True),),
    )

    runtime.mark_review_context_presented(retained.through_sequence, retained.through_offset)
    runtime.mark_harness_context_accepted(retained.through_sequence, retained.through_offset)
    third_record = {"schema_version": 1, "sequence": 5, "phase": 3, "kind": "step"}
    third_payload = f"{json.dumps(third_record)}\n".encode()
    with journal.open("ab") as stream:
        stream.write(third_payload)
    runtime._review_trajectory_sequence = 5

    after_accept = runtime.capture_review_context()

    assert (
        after_accept.epoch
        == after_accept.delta
        == ReviewContextWindow(
            first_sequence=5,
            last_sequence=5,
            record_count=1,
            phases=(ReviewContextPhase(phase=3, step_count=1, complete=False),),
        )
    )


def test_runtime_reconciles_trajectory_appended_by_provisional_runtime(
    tmp_path: Path,
) -> None:
    runtime = make_agent(tmp_path)._kernel.active_runtime
    journal = runtime.logs_dir / REVIEW_TRAJECTORY_NAME
    journal.parent.mkdir(parents=True, exist_ok=True)
    first_records = [
        {"schema_version": 1, "sequence": 1, "phase": 1, "kind": "step"},
        {"schema_version": 1, "sequence": 2, "phase": 1, "kind": "phase_end"},
    ]
    first_payload = "".join(f"{json.dumps(record)}\n" for record in first_records).encode()
    journal.write_bytes(first_payload)
    runtime._review_trajectory_sequence = 2
    runtime._review_trajectory_phase = 1
    runtime._accepted_trajectory_sequence = 0
    runtime._accepted_trajectory_offset = 0
    runtime._last_presented_trajectory_sequence = 2
    runtime._last_presented_trajectory_offset = len(first_payload)

    provisional_records = [
        {"schema_version": 1, "sequence": 3, "phase": 2, "kind": "step"},
        {"schema_version": 1, "sequence": 4, "phase": 2, "kind": "phase_end"},
    ]
    with journal.open("ab") as stream:
        stream.write("".join(f"{json.dumps(record)}\n" for record in provisional_records).encode())

    runtime.reconcile_review_trajectory()
    capture = runtime.capture_review_context()

    assert runtime._review_trajectory_sequence == 4
    assert runtime._review_trajectory_phase == 2
    assert capture.delta == ReviewContextWindow(
        first_sequence=3,
        last_sequence=4,
        record_count=2,
        phases=(ReviewContextPhase(phase=2, step_count=1, complete=True),),
    )


@pytest.mark.parametrize(
    ("requested", "expected"),
    [(0.1, 0.1), (1, 1), (60, 60), (300, 60), (900, 60)],
)
def test_command_wait_is_capped_at_sixty_seconds(
    tmp_path: Path, requested: float, expected: float
) -> None:
    runtime = make_agent(tmp_path)._kernel.active_runtime

    parsed = runtime._parse_tool_calls(
        [
            {
                "id": "commands",
                "function": {
                    "name": "execute_commands",
                    "arguments": json.dumps(
                        {
                            "analysis": "run long operations",
                            "plan": "wait once for each command",
                            "commands": [
                                {"keystrokes": "make\n", "duration": requested},
                            ],
                        }
                    ),
                },
            }
        ]
    )

    assert [command.duration_sec for command in parsed[0]] == [expected]


def test_review_feedback_handoff_survives_state_transfer_once(tmp_path: Path) -> None:
    runtime = make_agent(tmp_path / "active")._kernel.active_runtime
    runtime.set_task_instruction("optimize the target")
    runtime._pending_chat_state = {
        "schema_version": 1,
        "messages": [{"role": "system", "content": runtime.system_prompt()}],
    }
    runtime.mark_review_feedback_ready()

    candidate = make_agent(tmp_path / "candidate")._kernel.active_runtime
    candidate.import_state(runtime.export_state())

    candidate.configure_target_phase(boxbox_enabled=True)
    first = candidate.prepare_resume("Continue target research.")
    second = candidate.prepare_resume("Continue target research.")

    assert review.FEEDBACK_FILE in first
    assert review.FEEDBACK_FILE not in second


def test_boxbox_schema_is_stable_but_requests_require_new_evidence(
    tmp_path: Path,
) -> None:
    runtime = make_agent(tmp_path)._kernel.active_runtime
    runtime.configure_target_phase(boxbox_enabled=True)
    request = [
        {
            "id": "review-request",
            "function": {
                "name": "boxbox",
                "arguments": "{}",
            },
        }
    ]

    assert "boxbox" in {tool["function"]["name"] for tool in runtime._get_tool_definitions()}
    parsed = runtime._parse_tool_calls(request)

    assert parsed[1] is None
    assert parsed[2]  # A rejected request must provide feedback, not fixed wording.

    runtime._review_eligible = True
    assert "boxbox" in {tool["function"]["name"] for tool in runtime._get_tool_definitions()}
    assert runtime._parse_tool_calls(request)[1] == "boxbox"


def test_completed_review_resets_review_eligibility_across_state_transfer(
    tmp_path: Path,
) -> None:
    runtime = make_agent(tmp_path / "active")._kernel.active_runtime
    runtime._review_eligible = True

    before_review = time.time()
    runtime.mark_review_context_presented(0, 0)
    candidate = make_agent(tmp_path / "candidate")._kernel.active_runtime
    candidate.import_state(runtime.export_state())

    assert runtime._review_eligible is False
    assert candidate._review_eligible is False
    assert runtime._review_cooldown_until is not None
    assert runtime._review_cooldown_until >= before_review + REVIEW_COOLDOWN_SEC
    assert candidate._review_cooldown_until == runtime._review_cooldown_until


def test_post_review_cooldown_rejects_then_allows_boxbox(tmp_path: Path) -> None:
    runtime = make_agent(tmp_path)._kernel.active_runtime
    runtime.configure_target_phase(boxbox_enabled=True)
    runtime._review_eligible = True
    runtime._review_cooldown_until = time.time() + REVIEW_COOLDOWN_SEC
    request = [
        {
            "id": "review-request",
            "function": {
                "name": "boxbox",
                "arguments": "{}",
            },
        }
    ]

    blocked = runtime._parse_tool_calls(request)

    assert blocked[1] is None
    assert blocked[2]

    runtime._review_cooldown_until = time.time() - 1

    assert runtime._parse_tool_calls(request)[1] == "boxbox"


@pytest.mark.parametrize(
    ("review", "eligible", "cooldown_remaining", "reminded"),
    [
        (True, True, REVIEW_COOLDOWN_SEC, False),
        (True, True, -1, True),
        (True, True, None, True),
        (True, False, -1, False),
        (False, True, -1, False),
    ],
)
def test_resume_conditions_review_reminder_without_changing_tools(
    tmp_path: Path,
    review: bool,
    eligible: bool,
    cooldown_remaining: float | None,
    reminded: bool,
) -> None:
    agent = make_agent(tmp_path)
    runtime = agent._kernel.active_runtime
    runtime.ensure_agent_session = AsyncMock()
    runtime.run = AsyncMock()
    runtime._append_review_trajectory = MagicMock()
    runtime._pending_chat_state = runtime.export_target_state()["target"]
    runtime.configure_target_phase(boxbox_enabled=review)
    runtime._review_eligible = eligible
    deadline = time.time() + cooldown_remaining if cooldown_remaining is not None else None
    runtime._review_cooldown_until = deadline
    tools = runtime._get_tool_definitions()

    for _ in range(2):
        asyncio.run(
            agent._kernel.step("judge feedback", make_environment(), AgentContext(), review=review)
        )
        prompt = runtime.run.await_args.args[0]
        assert prompt.startswith("judge feedback")
        assert ("Do not repeat completed checks" in prompt) is review
        assert ("You may use boxbox" in prompt) is reminded
        assert runtime._get_tool_definitions() == tools
        assert runtime._review_cooldown_until == deadline


@pytest.mark.parametrize(
    ("keystrokes", "expected"),
    [
        ("printf evidence\\n", True),
        ("", False),
    ],
)
def test_target_command_controls_review_eligibility(
    tmp_path: Path,
    keystrokes: str,
    expected: bool,
) -> None:
    runtime = make_agent(tmp_path)._kernel.active_runtime
    runtime._enable_summarize = False
    runtime._context = AgentContext()
    runtime._session = SimpleNamespace(
        is_session_alive=AsyncMock(return_value=True),
        send_keys=AsyncMock(),
        capture_pane=AsyncMock(
            side_effect=lambda: runtime._completion_marker(runtime._marker_seq)
        ),
        get_incremental_output=AsyncMock(return_value="observed"),
    )
    runtime._call_llm_with_tools = AsyncMock(
        return_value=ToolCallResponse(
            content="",
            tool_calls=[
                native_call(
                    "action",
                    "execute_commands",
                    {
                        "analysis": "collect evidence",
                        "plan": "run one target action",
                        "commands": [{"keystrokes": keystrokes, "duration": 0.1}],
                    },
                )
            ],
        )
    )

    asyncio.run(runtime._run_agent_loop("continue", Chat(runtime._llm)))

    assert runtime._review_eligible is expected


def test_target_submit_enables_later_review_eligibility(tmp_path: Path) -> None:
    runtime = make_agent(tmp_path)._kernel.active_runtime
    runtime._enable_summarize = False
    runtime._context = AgentContext()
    runtime._session = SimpleNamespace(
        is_session_alive=AsyncMock(return_value=True),
        get_incremental_output=AsyncMock(return_value=""),
    )
    runtime._call_llm_with_tools = AsyncMock(
        return_value=ToolCallResponse(
            content="",
            tool_calls=[native_call("submit", "submit")],
        )
    )

    asyncio.run(runtime._run_agent_loop("continue", Chat(runtime._llm)))

    assert runtime._review_eligible is True


def test_target_image_read_enables_review_eligibility(tmp_path: Path) -> None:
    runtime = make_agent(tmp_path)._kernel.active_runtime
    runtime._enable_summarize = False
    runtime._context = AgentContext()
    runtime._session = SimpleNamespace(is_session_alive=AsyncMock(return_value=True))
    runtime._execute_image_read = AsyncMock(return_value="image evidence")
    runtime._call_llm_with_tools = AsyncMock(
        return_value=ToolCallResponse(
            content="",
            tool_calls=[
                native_call(
                    "image",
                    "image_read",
                    {
                        "file_path": "/tmp/profile.png",
                        "image_read_instruction": "inspect hotspots",
                    },
                )
            ],
        )
    )

    asyncio.run(runtime._run_agent_loop("continue", Chat(runtime._llm)))

    assert runtime._review_eligible is True
    assert runtime._execute_image_read.await_count == 2


def test_runtime_enables_feedback_only_for_boxbox(
    tmp_path: Path,
    monkeypatch,
) -> None:
    runtime = make_agent(tmp_path)._kernel.active_runtime
    run_review = AsyncMock()
    monkeypatch.setattr(review, "run", run_review)

    runtime._runtime_trap = Trap(cause="boxbox")
    asyncio.run(
        runtime.review(
            make_environment(),
            AgentContext(),
            sequence=1,
            reviewer=MagicMock(),
            fault_report=None,
        )
    )
    assert run_review.await_args.kwargs["feedback_enabled"] is True

    runtime._runtime_trap = None
    asyncio.run(
        runtime.review(
            make_environment(),
            AgentContext(),
            sequence=2,
            reviewer=MagicMock(),
            fault_report=MagicMock(),
        )
    )
    assert run_review.await_args.kwargs["feedback_enabled"] is False


@pytest.mark.parametrize("feedback_enabled", [False, True])
@pytest.mark.parametrize("completion", [None, Trap(cause="submit")])
def test_review_validates_and_archives_voluntary_feedback(
    tmp_path: Path,
    monkeypatch,
    feedback_enabled: bool,
    completion,
) -> None:
    runtime = make_agent(tmp_path / "active")._kernel.active_runtime
    runtime.set_task_instruction("optimize the target")
    runtime.mark_review_context_presented = MagicMock()
    reviewer = make_agent(tmp_path / "reviewer")._kernel.active_runtime
    reviewer.run_until_trap = AsyncMock(return_value=completion)
    environment = make_environment()
    if feedback_enabled:
        environment.exec.return_value = ExecResult(
            stdout="present\n",
            stderr="",
            return_code=0,
        )
    monkeypatch.setattr(
        review,
        "prepare_artifacts",
        AsyncMock(
            return_value=ReviewContextCapture(
                through_sequence=7,
                through_offset=11,
                accepted_sequence=0,
                accepted_offset=0,
                presented_sequence=3,
                presented_offset=5,
                epoch=ReviewContextWindow(
                    first_sequence=1,
                    last_sequence=7,
                    record_count=7,
                    phases=(ReviewContextPhase(phase=1, step_count=2, complete=True),),
                ),
                delta=ReviewContextWindow(
                    first_sequence=4,
                    last_sequence=7,
                    record_count=4,
                    phases=(ReviewContextPhase(phase=2, step_count=3, complete=True),),
                ),
            ),
        ),
    )
    monkeypatch.setattr(review, "prepare_reviewer", AsyncMock())

    result = asyncio.run(
        review.run(
            runtime,
            environment,
            AgentContext(),
            sequence=1,
            reviewer=reviewer,
            fault_report=None,
            feedback_enabled=feedback_enabled,
        )
    )

    assert result == ReviewResult(
        context_through_sequence=7,
        context_through_offset=11,
    )
    runtime.mark_review_context_presented.assert_called_once_with(7, 11)
    prompt = reviewer.run_until_trap.await_args.args[0]
    assert "sequences: 1 through 7" in prompt
    assert "sequences: 4 through 7" in prompt
    assert "/logs/agent/review-trajectory.jsonl" in prompt
    assert "review_context" not in prompt
    if feedback_enabled:
        assert runtime._review_feedback_ready is True
        assert review.FEEDBACK_FILE in environment.exec.await_args.args[0]
        environment.download_file.assert_awaited_once_with(
            source_path=review.FEEDBACK_FILE,
            target_path=reviewer.logs_dir / "review-feedback.txt",
        )
    else:
        assert runtime._review_feedback_ready is False
        environment.exec.assert_not_awaited()
        environment.download_file.assert_not_awaited()


def native_call(call_id: str, name: str, arguments=None) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(arguments if arguments is not None else {}),
        },
    }


def prepare_native_loop(tmp_path: Path):
    runtime = make_agent(tmp_path)._kernel.active_runtime
    runtime._enable_summarize = False
    runtime._context = AgentContext()
    runtime._session = SimpleNamespace(is_session_alive=AsyncMock(return_value=True))
    runtime._execute_commands = AsyncMock(return_value=(False, "terminal evidence"))
    chat = Chat(runtime._llm)
    chat._messages = [{"role": "system", "content": "task contract"}]
    return runtime, chat


def assert_reloadable(chat: Chat) -> None:
    restored = Chat(chat._model)
    restored.load_state(chat.dump_state())
    assert restored.messages == chat.messages


def test_runtime_returns_actual_results_for_multiple_tool_calls(tmp_path: Path) -> None:
    runtime, chat = prepare_native_loop(tmp_path)
    calls = [
        native_call(
            f"call-{i}",
            "execute_commands",
            {
                "commands": [{"keystrokes": f"echo {i}\n"}],
            },
        )
        for i in (1, 2)
    ]
    runtime._execute_commands.side_effect = [(False, "one"), (False, "two")]
    runtime._call_llm_with_tools = AsyncMock(
        side_effect=[
            ToolCallResponse(content="", tool_calls=calls),
            ToolCallResponse(content="", tool_calls=[native_call("submit", "submit")]),
        ]
    )

    asyncio.run(runtime._run_agent_loop("target", chat))

    assert [call.args[0][0].keystrokes for call in runtime._execute_commands.await_args_list] == [
        "echo 1\n",
        "echo 2\n",
    ]
    sent = runtime._call_llm_with_tools.await_args_list[1].args[0]
    assert [message["role"] for message in sent] == ["system", "user", "assistant", "tool", "tool"]
    assert sent[-2:] == [
        {"role": "tool", "tool_call_id": "call-1", "content": "one"},
        {"role": "tool", "tool_call_id": "call-2", "content": "two"},
    ]
    step = runtime._trajectory_steps[0]
    assert [result.source_call_id for result in step.observation.results] == ["call-1", "call-2"]
    assert [result.content for result in step.observation.results] == ["one", "two"]
    assert runtime._runtime_trap.cause == "submit"
    assert "not an official verification result" in chat.messages[-1]["content"]
    assert_reloadable(chat)


def test_runtime_recovers_policy_rejection_with_compact_chat(tmp_path: Path) -> None:
    runtime = make_agent(tmp_path)._kernel.active_runtime
    chat = Chat(runtime._llm)
    chat.load_state(
        {
            "schema_version": 1,
            "messages": [
                {"role": "system", "content": "system contract"},
                {"role": "user", "content": "original task"},
                {
                    "role": "assistant",
                    "content": "old analysis",
                    "tool_calls": [{"id": "old-call"}],
                },
                {"role": "tool", "tool_call_id": "old-call", "content": "old output"},
            ],
        }
    )
    recovered = ToolCallResponse(
        content="recovered",
        tool_calls=[],
        usage=UsageInfo(
            prompt_tokens=11,
            completion_tokens=3,
            cache_tokens=2,
            cost_usd=0.01,
        ),
    )
    runtime._call_llm_with_tools = AsyncMock(
        side_effect=[
            ContentPolicyViolationError(
                "prompt was flagged",
                model="gpt-test",
                llm_provider="openai",
            ),
            recovered,
        ]
    )

    asyncio.run(
        runtime._handle_llm_interaction(
            chat,
            "rejected current prompt",
            (None, None, None),
        )
    )

    assert runtime._call_llm_with_tools.await_count == 2
    retry_messages = runtime._call_llm_with_tools.await_args_list[1].args[0]
    assert [message["role"] for message in retry_messages] == [
        "system",
        "user",
        "user",
    ]
    assert chat.messages[:2] == [
        {"role": "system", "content": "system contract"},
        {"role": "user", "content": "original task"},
    ]
    assert all("old output" not in str(message) for message in chat.messages)
    assert chat.messages[-1] == {"role": "assistant", "content": "recovered"}
    assert chat._cumulative_input_tokens == 11
    assert chat._cumulative_output_tokens == 3
    assert chat._cumulative_cache_tokens == 2
    assert chat._cumulative_cost == pytest.approx(0.01)


def test_command_execution_filters_runtime_nonce_marker(tmp_path: Path) -> None:
    runtime = make_agent(tmp_path)._kernel.active_runtime
    marker = runtime._completion_marker(1)
    session = SimpleNamespace(
        is_session_alive=AsyncMock(return_value=True),
        send_keys=AsyncMock(),
        capture_pane=AsyncMock(return_value=marker),
        get_incremental_output=AsyncMock(return_value=f"before\n{marker}\nafter"),
    )

    result = asyncio.run(
        runtime._execute_commands(
            [Command(keystrokes="echo ok\n", duration_sec=0.1)],
            session,
        )
    )

    assert result == (False, "before\nafter")
    assert session.send_keys.await_args_list[0].args[0].startswith("set +e\n")
    assert "BASH_SUBSHELL" in session.send_keys.await_args_list[0].args[0]


def test_persistent_shell_guard_preserves_top_level_and_subshell_semantics() -> None:
    result = subprocess.run(
        [
            "bash",
            "-c",
            (
                f"{_PERSISTENT_SHELL_PREAMBLE}"
                "exit 7\n"
                "printf 'TOP=%s\\n' \"$?\"\n"
                "(exit 3)\n"
                "printf 'SUB=%s\\n' \"$?\"\n"
                "printf 'ALIVE\\n'\n"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert result.stdout == "TOP=7\nSUB=3\nALIVE\n"


def test_command_execution_rejects_ctrl_d_before_sending_keys(tmp_path: Path) -> None:
    runtime = make_agent(tmp_path)._kernel.active_runtime
    session = SimpleNamespace(send_keys=AsyncMock())

    result = asyncio.run(
        runtime._execute_commands(
            [Command(keystrokes="C-d", duration_sec=0.1)],
            session,
        )
    )

    assert result[0] is False
    assert result[1].startswith("REJECTED: C-d")
    session.send_keys.assert_not_awaited()


def test_command_execution_sends_ctrl_c_without_shell_preamble(tmp_path: Path) -> None:
    runtime = make_agent(tmp_path)._kernel.active_runtime
    session = SimpleNamespace(
        send_keys=AsyncMock(),
        get_incremental_output=AsyncMock(return_value="interrupted"),
    )

    result = asyncio.run(
        runtime._execute_commands(
            [Command(keystrokes="C-c", duration_sec=1.0)],
            session,
        )
    )

    assert result == (False, "interrupted")
    session.send_keys.assert_awaited_once_with(
        "C-c",
        block=False,
        min_timeout_sec=0.2,
    )


def test_runtime_restart_session_discards_tmux_pane(tmp_path: Path) -> None:
    runtime = make_agent(tmp_path)._kernel.active_runtime
    environment = make_environment()
    session = TmuxSession(
        session_name="target-session",
        environment=environment,
        logging_path=tmp_path / "terminal.log",
        local_asciinema_recording_path=None,
        remote_asciinema_recording_path=None,
        user="agent",
    )
    session._previous_buffer = "old pane"
    session.start = AsyncMock()

    restarted = asyncio.run(runtime.restart_session(session))

    assert restarted is session
    assert session._previous_buffer is None
    assert "tmux kill-session -t target-session" in environment.exec.await_args.kwargs["command"]
    assert environment.exec.await_args.kwargs["user"] == "agent"
    session.start.assert_awaited_once_with()


def test_kernel_selects_successor_as_provisional(
    tmp_path: Path,
    monkeypatch,
) -> None:
    kernel = bind_kernel(tmp_path)
    active = kernel.active_runtime
    active.review_result = ReviewResult(
        context_through_sequence=7,
        context_through_offset=11,
    )
    candidate = FakeRuntime(tmp_path / "candidate")
    candidate.session = None
    environment = make_environment()
    monkeypatch.setattr(
        kernel,
        "_read_candidate_commit",
        AsyncMock(return_value="c" * 40),
    )
    monkeypatch.setattr(
        kernel,
        "_download_candidate",
        AsyncMock(return_value=tmp_path / "source"),
    )
    monkeypatch.setattr(kernel, "_load_candidate", lambda source, commit: candidate)

    asyncio.run(run_review(kernel, environment))

    assert kernel.active_runtime is candidate
    assert kernel.confirmed_runtime is active
    assert kernel.has_provisional_runtime is True
    assert candidate.accepted_boundaries == [(7, 11)]
    summary = json.loads((tmp_path / "transitions" / "0001" / "transition.json").read_text())
    assert summary["outcome"] == "provisional"
    assert summary["runtime_selection"] == {
        "confirmed_commit": "a" * 40,
        "active_commit": "c" * 40,
        "provisional": True,
    }
    assert summary["context_boundary"] == {
        "through_sequence": 7,
        "through_offset": 11,
        "accepted": True,
    }


def test_kernel_rolls_back_activation_through_runtime_contract_only(
    tmp_path: Path,
    monkeypatch,
) -> None:
    kernel = bind_kernel(tmp_path)
    active = kernel.active_runtime
    original_session = active.session
    candidate = SessionMismatchRuntime(tmp_path / "candidate")
    candidate.session = None
    environment = make_environment()
    monkeypatch.setattr(
        kernel,
        "_read_candidate_commit",
        AsyncMock(return_value="c" * 40),
    )
    monkeypatch.setattr(
        kernel,
        "_download_candidate",
        AsyncMock(return_value=tmp_path / "source"),
    )
    monkeypatch.setattr(kernel, "_load_candidate", lambda source, commit: candidate)
    monkeypatch.setattr(kernel, "_restore_runtime_repo", AsyncMock(return_value=None))

    asyncio.run(run_review(kernel, environment))

    summary = json.loads((tmp_path / "transitions" / "0001" / "transition.json").read_text())
    event = json.loads((tmp_path / "faults.jsonl").read_text().strip())
    assert summary["outcome"] == "rolled-back"
    assert summary["fault_event_ids"] == [event["event_id"]]
    assert event["stage"] == "activation"
    assert kernel.active_runtime is active
    assert active.session is original_session
    assert candidate.session is None


def test_kernel_preserves_rollback_state_from_candidate_mutation(
    tmp_path: Path,
    monkeypatch,
) -> None:
    kernel = bind_kernel(tmp_path, conversation=["original"])
    active = kernel.active_runtime
    candidate = MutatingRuntime(tmp_path / "candidate")
    candidate.session = None
    environment = make_environment()
    monkeypatch.setattr(
        kernel,
        "_read_candidate_commit",
        AsyncMock(return_value="c" * 40),
    )
    monkeypatch.setattr(
        kernel,
        "_download_candidate",
        AsyncMock(return_value=tmp_path / "source"),
    )
    monkeypatch.setattr(kernel, "_load_candidate", lambda source, commit: candidate)
    monkeypatch.setattr(kernel, "_restore_runtime_repo", AsyncMock(return_value=None))

    asyncio.run(run_review(kernel, environment))

    summary = json.loads((tmp_path / "transitions" / "0001" / "transition.json").read_text())
    event = json.loads((tmp_path / "faults.jsonl").read_text().strip())
    assert summary["outcome"] == "rolled-back"
    assert summary["fault_event_ids"] == [event["event_id"]]
    assert event["stage"] == "state_import"
    assert active.conversation == ["original"]


@pytest.mark.parametrize("flag", ["--skip-worktree", "--assume-unchanged"])
def test_kernel_downloads_commit_bundle_without_hidden_worktree_changes(
    tmp_path: Path,
    flag: str,
) -> None:
    repository = tmp_path / "runtime"
    shutil.copytree(
        Path("boxbox/terminus_boxbox/terminus"),
        repository,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    marker = repository / "marker.py"
    marker.write_text("VALUE = 'committed'\n", encoding="utf-8")
    # Feedback can be committed, but operational files must not become loaded source.
    operational_files = (
        ".runtime/review-feedback.txt",
        ".runtime/session.json",
        "__pycache__/stale.pyc",
    )
    for relative in operational_files:
        path = repository / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("operational data", encoding="utf-8")
    subprocess.run(["git", "init", "-q", "-b", "main", str(repository)], check=True)
    subprocess.run(
        ["git", "-C", str(repository), "config", "user.email", "test@example.com"],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(repository), "config", "user.name", "test"],
        check=True,
    )
    subprocess.run(["git", "-C", str(repository), "add", "-A"], check=True)
    subprocess.run(
        ["git", "-C", str(repository), "commit", "-q", "-m", "candidate"],
        check=True,
    )
    commit = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    subprocess.run(
        ["git", "-C", str(repository), "update-index", flag, "marker.py"],
        check=True,
    )
    marker.write_text("VALUE = 'mutable'\n", encoding="utf-8")
    assert (
        subprocess.run(
            ["git", "-C", str(repository), "status", "--porcelain=v1"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        == ""
    )

    kernel = Kernel(
        runtime_class=FakeRuntime,
        logs=tmp_path / "logs",
        constructor={"logs_dir": tmp_path / "active"},
    )
    kernel.bind(commit=commit)
    environment = make_environment()
    configure_bundle_download(environment, repository)
    transition = tmp_path / "transition"
    transition.mkdir()

    downloaded = asyncio.run(
        kernel._download_candidate(
            environment,
            commit,
            transition,
        )
    )

    assert (downloaded / "marker.py").read_text(encoding="utf-8") == ("VALUE = 'committed'\n")
    assert all(not (downloaded / relative).exists() for relative in operational_files)
    environment.download_file.assert_awaited_once()
    environment.download_dir.assert_not_awaited()


def test_kernel_loads_clean_runtime_candidate(tmp_path: Path) -> None:
    source = tmp_path / "runtime"
    shutil.copytree(
        Path("boxbox/terminus_boxbox/terminus"),
        source,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    subprocess.run(["git", "init", "-q", "-b", "main", str(source)], check=True)
    subprocess.run(
        ["git", "-C", str(source), "config", "user.email", "test@example.com"],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(source), "config", "user.name", "test"],
        check=True,
    )
    subprocess.run(["git", "-C", str(source), "add", "-A"], check=True)
    subprocess.run(
        ["git", "-C", str(source), "commit", "-q", "-m", "candidate"],
        check=True,
    )
    commit = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    agent = make_agent(tmp_path / "agent")
    agent._kernel.bind(commit=commit)

    candidate = agent._kernel._load_candidate(source, commit)
    agent._kernel._validate_candidate(candidate)

    candidate.set_task_instruction("continue from this task")
    state = candidate.export_state()
    successor = agent._kernel._load_candidate(source, commit)
    successor.import_state(state)
    assert successor.task_instruction == "continue from this task"


def test_finalize_uses_kernel_selected_runtime(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    agent._kernel.bind(commit="b" * 40)
    agent._kernel.step = AsyncMock()
    environment = make_environment()
    context = AgentContext()

    asyncio.run(agent.finalize("finish", environment, context, timeout_sec=1))
    agent._kernel.step.assert_awaited_once()
    call = agent._kernel.step.await_args
    assert call.args[1:] == (environment, context)
    assert call.kwargs["review"] is False
    assert agent.execution_state is KernelState.DONE


@pytest.mark.parametrize("entrypoint", ["run", "resume"])
@pytest.mark.parametrize("trap", [None, Trap(cause="submit")])
def test_adapter_requests_verification_only_for_successful_submission(
    tmp_path: Path, entrypoint: str, trap: Trap | None
) -> None:
    agent = make_agent(tmp_path)
    kernel = bind_kernel(tmp_path)
    agent._kernel = kernel
    kernel.active_runtime.trap = trap
    context = AgentContext(metadata={"perfrace_verification_requested": True, "keep": 7})

    asyncio.run(getattr(agent, entrypoint)("task", make_environment(), context))

    assert context.metadata["perfrace_verification_requested"] is (trap is not None and trap.cause == "submit")
    assert context.metadata["keep"] == 7
    records = [
        json.loads(line) for line in (tmp_path / "runtime-segments.jsonl").read_text().splitlines()
    ]
    assert [record["event"] for record in records] == ["start", "end"]
    assert records[0]["segment_id"] == records[1]["segment_id"]
    assert records[1]["active_commit"] == "a" * 40
    assert records[1]["trap"] == (trap.cause if trap is not None else None)
    assert records[1]["error_type"] is None


@pytest.mark.parametrize("entrypoint", ["run", "resume", "finalize"])
def test_adapter_clears_previous_submission_on_failure(tmp_path: Path, entrypoint: str) -> None:
    agent = make_agent(tmp_path)
    agent._kernel.step = AsyncMock(side_effect=RuntimeError("failed turn"))
    context = AgentContext(metadata={"perfrace_verification_requested": True, "keep": 7})

    kwargs = {"timeout_sec": 1} if entrypoint == "finalize" else {}
    with pytest.raises(RuntimeError, match="failed turn"):
        asyncio.run(getattr(agent, entrypoint)("task", make_environment(), context, **kwargs))

    assert context.metadata == {"perfrace_verification_requested": False, "keep": 7}
    if entrypoint == "finalize":
        assert agent.execution_state is KernelState.DONE


def test_final_delivery_does_not_request_intermediate_verification(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    agent._kernel = bind_kernel(tmp_path)
    agent._kernel.active_runtime.trap = Trap(cause="submit")
    context = AgentContext(metadata={"perfrace_verification_requested": True})

    asyncio.run(agent.finalize("deliver", make_environment(), context, timeout_sec=1))

    assert context.metadata["perfrace_verification_requested"] is False


@pytest.mark.parametrize("failure", [RuntimeError("delivery failed"), asyncio.CancelledError()])
def test_final_delivery_closes_kernel_and_propagates_failure(tmp_path: Path, failure) -> None:
    agent = make_agent(tmp_path)
    kernel = agent._kernel = bind_kernel(tmp_path)
    kernel.active_runtime.run_until_trap = AsyncMock(side_effect=failure)

    with pytest.raises(type(failure)) as caught:
        asyncio.run(agent.finalize("deliver", make_environment(), AgentContext(), timeout_sec=1))

    assert caught.value is failure
    assert kernel.state is KernelState.DONE
    assert kernel.trap is None


def test_final_delivery_timeout_settles_usage_and_closes_kernel(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    kernel = agent._kernel = bind_kernel(tmp_path)
    cancelled = []

    async def work(instruction, environment, context):
        context.n_input_tokens = 7
        try:
            await asyncio.Future()
        finally:
            cancelled.append(True)

    kernel.active_runtime.run_until_trap = work
    context = AgentContext()
    with pytest.raises(TimeoutError):
        asyncio.run(agent.finalize("deliver", make_environment(), context, timeout_sec=0.01))

    assert cancelled == [True]
    assert context.n_input_tokens == 7
    assert kernel.state is KernelState.DONE
    assert kernel.trap is None


def test_review_completion_does_not_become_target_submission(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    agent._kernel = bind_kernel(tmp_path)
    runtime = agent._kernel.active_runtime
    runtime.prepare_resume = MagicMock(
        side_effect=lambda instruction: f"{instruction}\n\nruntime continuation hook"
    )
    runtime.run_until_trap = AsyncMock(side_effect=[Trap(cause="boxbox"), None])
    agent._kernel._read_candidate_commit = AsyncMock(return_value="a" * 40)
    context = AgentContext()

    environment = make_environment()
    asyncio.run(agent.resume("continue", environment, context))

    assert agent.execution_state is KernelState.TASK_READY
    assert agent._kernel.sequence == 1
    assert len(runtime.reviewers) == 1
    assert context.metadata["perfrace_verification_requested"] is False
    assert runtime.prepare_resume.call_count == 2
    for call in runtime.run_until_trap.await_args_list:
        assert call.args[0].endswith("runtime continuation hook")
        assert call.args[0].count("Do not repeat completed checks") == 1


@pytest.mark.parametrize("entrypoint", ["run", "resume"])
@pytest.mark.parametrize("fault", [False, True])
@pytest.mark.parametrize("submission", [False, True])
def test_adapter_handles_reviews_before_returning_to_trial(
    tmp_path: Path, entrypoint: str, fault: bool, submission: bool,
) -> None:
    agent = make_agent(tmp_path)
    kernel = agent._kernel = bind_kernel(tmp_path)
    runtime = kernel.active_runtime
    kernel._read_candidate_commit = AsyncMock(return_value="a" * 40)
    context = AgentContext(metadata={"perfrace_verification_requested": True})
    prompts = []

    async def work(instruction, environment, segment):
        assert context.metadata["perfrace_verification_requested"] is False
        prompts.append(instruction)
        segment.n_input_tokens = 11
        if len(prompts) == 1 and fault:
            raise RuntimeError("terminal failed")
        if len(prompts) < 3:
            return Trap(cause="boxbox")
        return Trap(cause="submit") if submission else None

    runtime.run_until_trap = work
    asyncio.run(getattr(agent, entrypoint)("original task", make_environment(), context))

    assert kernel.state is KernelState.TASK_READY
    assert kernel.sequence == len(runtime.reviewers) == 2
    assert len(prompts) == 3
    assert prompts[0].startswith("original task")
    assert all("independent harness review is complete" in prompt for prompt in prompts[1:])
    assert context.n_input_tokens == 47
    assert context.metadata["perfrace_verification_requested"] is submission


@pytest.mark.parametrize("failure", [RuntimeError("step failed"), asyncio.CancelledError()])
def test_adapter_step_propagates_failure_without_requesting_verification(tmp_path: Path, failure) -> None:
    agent = make_agent(tmp_path)
    kernel = agent._kernel = bind_kernel(tmp_path)
    kernel.step = AsyncMock(side_effect=failure)
    context = AgentContext(metadata={"perfrace_verification_requested": True})
    with pytest.raises(type(failure)) as caught:
        asyncio.run(agent.step("task", make_environment(), context))
    assert caught.value is failure
    assert context.metadata["perfrace_verification_requested"] is False
    assert kernel.state is KernelState.TASK_READY


@pytest.mark.parametrize("interrupted", [False, True])
def test_adapter_pause_time_excludes_runtime_cooldown(tmp_path, monkeypatch, interrupted):
    clock = [1000.0]
    monkeypatch.setattr(time, "time", lambda: clock[0])
    agent = make_agent(tmp_path)
    runtime = agent._kernel.active_runtime
    runtime._review_cooldown_until = clock[0] + 120
    try:
        with agent.pause_time():
            snapshot = runtime.snapshot()
            clock[0] += 50
            if interrupted:
                raise asyncio.CancelledError()
    except asyncio.CancelledError:
        pass
    assert snapshot["review_cooldown_remaining_sec"] == 120
    assert runtime._review_cooldown_remaining_sec() == 120


def test_review_feedback_reaches_target_once_through_kernel_step(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    kernel = agent._kernel
    kernel.bind(commit="a" * 40)
    runtime = kernel.active_runtime
    runtime._pending_chat_state = runtime.export_target_state()["target"]
    runtime.ensure_agent_session = AsyncMock()
    runtime._append_review_trajectory = MagicMock()
    runtime.prepare_resume = MagicMock(wraps=runtime.prepare_resume)
    traps = iter([Trap(cause="boxbox"), None, None])

    async def target_step(*args):
        runtime._runtime_trap = next(traps)

    async def completed_review(*args, **kwargs):
        runtime.mark_review_context_presented(0, 0)
        runtime.mark_review_feedback_ready()
        return ReviewResult()

    runtime.run = AsyncMock(side_effect=target_step)
    runtime.review = AsyncMock(side_effect=completed_review)
    kernel._read_candidate_commit = AsyncMock(return_value="a" * 40)
    environment, context = make_environment(), AgentContext()

    asyncio.run(agent.resume("Last checkpoint: CORRECT, 1.5 seconds.", environment, context))
    asyncio.run(agent.resume("The original optimization task is still active.", environment, context))

    prompts = [call.args[0] for call in runtime.run.await_args_list]
    assert len(prompts) == runtime.prepare_resume.call_count == 3
    assert prompts[0].startswith("Last checkpoint: CORRECT, 1.5 seconds.")
    assert review.FEEDBACK_FILE not in prompts[0]
    assert review.FEEDBACK_FILE in prompts[1]
    assert prompts[2].startswith("The original optimization task is still active.")
    assert review.FEEDBACK_FILE not in prompts[2]
    assert runtime._review_feedback_ready is False
    assert all(prompt.count("Do not repeat completed checks") == 1 for prompt in prompts)


def test_committed_candidate_executes_new_code_after_state_and_session_transfer(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    shutil.copytree(
        Path("boxbox/terminus_boxbox/terminus"),
        source,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    with (source / "boxbox.py").open("a") as stream:
        stream.write(
            "\n    async def _execute_commands(self, commands, session=None):\n"
            "        return False, 'candidate-path:' + commands[0].keystrokes\n"
        )
    for arguments in (
        ["init", "-q", "-b", "main"],
        ["config", "user.email", "test@example.com"],
        ["config", "user.name", "test"],
        ["add", "-A"],
        ["commit", "-q", "-m", "executable adaptation"],
    ):
        subprocess.run(["git", "-C", str(source), *arguments], check=True)
    commit = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    agent = make_agent(tmp_path / "agent")
    kernel = agent._kernel
    kernel.bind(commit="a" * 40)
    original = kernel.active_runtime
    original.set_task_instruction("preserve target task")
    chat = Chat(original._llm)
    chat._messages = [
        {"role": "system", "content": "task"},
        {"role": "user", "content": "retained research evidence"},
    ]
    original._pending_chat_state = chat.dump_state()
    session = TmuxSession(
        session_name="target",
        environment=make_environment(),
        logging_path=tmp_path / "terminal.log",
        local_asciinema_recording_path=None,
        remote_asciinema_recording_path=None,
    )
    session.is_session_alive = AsyncMock(return_value=True)
    original._session = session
    original.review = AsyncMock(return_value=ReviewResult())
    environment = make_environment()
    configure_bundle_download(environment, source)
    kernel._read_candidate_commit = AsyncMock(return_value=commit)

    asyncio.run(run_review(kernel, environment))

    candidate = kernel.active_runtime
    assert kernel.active_commit == commit
    assert candidate is not original
    assert candidate._session is session
    assert original._session is None
    assert candidate.task_instruction == "preserve target task"
    assert candidate._pending_chat_state["messages"][1]["content"] == "retained research evidence"
    candidate._enable_summarize = False
    candidate._context = AgentContext()
    candidate._call_llm_with_tools = AsyncMock(
        return_value=ToolCallResponse(
            content="",
            tool_calls=[
                native_call(
                    "use-adaptation", "execute_commands", {"commands": [{"keystrokes": "probe"}]}
                ),
                native_call("submit", "submit"),
            ],
        )
    )
    asyncio.run(candidate._run_agent_loop("continue", chat))
    assert any(
        message.get("tool_call_id") == "use-adaptation"
        and "candidate-path:probe" in message["content"]
        for message in chat.messages
    )
    assert candidate._runtime_trap.cause == "submit"

    reviewer = kernel._create_reviewer(candidate, tmp_path / "next-review")
    assert type(reviewer) is type(candidate)
    result = asyncio.run(
        reviewer._execute_commands([Command(keystrokes="review-probe", duration_sec=0.1)])
    )
    assert result == (False, "candidate-path:review-probe")


@pytest.mark.parametrize("recording", [False, True])
def test_target_setup_uses_harness_terminal(tmp_path: Path, monkeypatch, recording) -> None:
    runtime = Terminus(
        logs_dir=tmp_path, model_name="openai/test", record_terminal_session=recording,
    )
    environment = make_environment()
    environment.default_user = "agent"
    environment.trial_paths = SimpleNamespace(agent_dir=tmp_path / "agent")
    start = AsyncMock()
    monkeypatch.setattr(TmuxSession, "start", start)

    asyncio.run(runtime.setup(environment))

    assert type(runtime._session) is TmuxSession
    assert runtime._session.environment is environment
    assert runtime._session._user == "agent"
    assert runtime._session._extra_env == runtime._extra_env
    if recording:
        assert runtime._session._local_asciinema_recording_path == tmp_path / "agent/recording.cast"
        assert runtime._session._GET_ASCIINEMA_TIMESTAMP_SCRIPT_HOST_PATH.is_file()
    else:
        assert runtime._session._local_asciinema_recording_path is None
        assert runtime._session._remote_asciinema_recording_path is None
    start.assert_awaited_once()


@pytest.mark.parametrize("failure", [None, "activation", "layout"])
def test_terminal_revision_activates_and_rolls_back_with_live_session(
    tmp_path: Path, monkeypatch, failure: str | None,
) -> None:
    import importlib

    source = tmp_path / "source"
    shutil.copytree(
        Path("boxbox/terminus_boxbox/terminus"), source,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    with (source / "tmux_session.py").open("a") as stream:
        stream.write(
            "\n    async def get_incremental_output(self):\n"
            "        return 'candidate-terminal:' + str(self._previous_buffer)\n"
        )
        if failure == "layout":
            stream.write("\n    __slots__ = ('incompatible_layout',)\n")
    if failure == "activation":
        with (source / "boxbox.py").open("a") as stream:
            stream.write(
                "\n    def mark_harness_context_accepted(self, **kwargs):\n"
                "        raise RuntimeError('reject after terminal attachment')\n"
            )
    for arguments in (
        ["init", "-q", "-b", "main"],
        ["config", "user.email", "test@example.com"],
        ["config", "user.name", "test"],
        ["add", "-A"],
        ["commit", "-q", "-m", "terminal adaptation"],
    ):
        subprocess.run(["git", "-C", str(source), *arguments], check=True)
    commit = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True,
    ).strip()
    kernel = make_agent(tmp_path / "agent")._kernel
    kernel.bind(commit="a" * 40)
    original = kernel.active_runtime
    original.set_task_instruction("continuing target")
    session = TmuxSession(
        session_name="target", environment=make_environment(),
        logging_path=tmp_path / "terminal.log",
        local_asciinema_recording_path=None, remote_asciinema_recording_path=None,
    )
    session._previous_buffer = "retained output"
    session._markers.append((1.0, "retained recording marker"))
    original._session = session
    original.review = AsyncMock(return_value=ReviewResult())
    before = dict(vars(session))
    environment = make_environment()
    configure_bundle_download(environment, source)
    kernel._read_candidate_commit = AsyncMock(return_value=commit)
    kernel._restore_runtime_repo = AsyncMock()

    asyncio.run(run_review(kernel, environment))

    assert kernel.active_runtime._session is session
    assert vars(session) == before
    if failure:
        assert kernel.active_runtime is original
        assert type(session) is TmuxSession
        transition = json.loads(
            (kernel._logs / "transitions/0001/transition.json").read_text()
        )
        assert transition["outcome"] == "rolled-back"
        return

    candidate = kernel.active_runtime
    assert original._session is None
    assert type(session) is not TmuxSession
    assert asyncio.run(candidate._execute_commands([], session)) == (
        False, "candidate-terminal:retained output",
    )

    # A subsequent Reviewer must use the selected terminal implementation too.
    package = type(candidate).__module__.rsplit(".", 1)[0]
    candidate_review = importlib.import_module(f"{package}.review")
    reviewer = kernel._create_reviewer(candidate, tmp_path / "next-review")
    with monkeypatch.context() as patch:
        start = AsyncMock()
        patch.setattr(type(session), "start", start)
        asyncio.run(candidate_review.prepare_reviewer(
            candidate, reviewer, environment, sequence=2,
        ))
        start.assert_awaited_once()
    assert type(reviewer._session) is type(session)
    assert asyncio.run(reviewer._execute_commands([], reviewer._session)) == (
        False, "candidate-terminal:None",
    )

    # A later fault must restart using the confirmed version, then reattach it.
    candidate_start = AsyncMock(side_effect=AssertionError("candidate recovery ran"))
    confirmed_start = AsyncMock()
    monkeypatch.setattr(type(session), "start", candidate_start)
    monkeypatch.setattr(TmuxSession, "start", confirmed_start)
    asyncio.run(kernel._rollback_provisional_runtime(environment))
    assert kernel.active_runtime is original
    assert original._session is session
    assert candidate._session is None
    assert type(session) is TmuxSession
    assert session._previous_buffer is None
    candidate_start.assert_not_awaited()
    confirmed_start.assert_awaited_once()


@pytest.mark.parametrize("fault", [False, True])
def test_review_boundaries_preserve_usage_and_continuation(tmp_path: Path, fault: bool) -> None:
    async def exercise():
        kernel = bind_kernel(tmp_path)
        runtime = kernel.active_runtime
        environment = make_environment()
        kernel._read_candidate_commit = AsyncMock(return_value="a" * 40)
        prompts = []

        async def work(instruction, environment, context):
            prompts.append(instruction)
            context.n_input_tokens = 11
            if fault and len(prompts) == 1:
                raise RuntimeError("terminal failed")
            return Trap(cause="submit" if len(prompts) == 3 else "boxbox")

        runtime.run_until_trap = work
        context = AgentContext()
        await kernel.step("original task", environment, context, initial_task=True)
        for sequence in (1, 2):
            assert kernel.state is KernelState.REVIEW_READY
            assert kernel.sequence == sequence
            assert len(prompts) == sequence
            assert len(runtime.reviewers) == sequence - 1
            summary = tmp_path / "transitions" / f"{sequence:04d}" / "transition.json"
            assert not summary.exists()
            if fault:
                assert len((tmp_path / "faults.jsonl").read_text().splitlines()) == 1
            # The host can save this entry before any reviewer execution.
            entry = kernel.trap
            assert entry.cause == ("fault" if fault and sequence == 1 else "boxbox")
            assert entry.origin == "a" * 40
            assert entry.result is None
            assert await kernel.step("", environment, context) is entry
            assert entry.result == json.loads(summary.read_text())
            assert kernel.state is KernelState.REVIEW_DONE
            assert kernel.sequence == sequence
            assert len(prompts) == sequence
            assert len(runtime.reviewers) == sequence
            assert json.loads(summary.read_text())["transition"]["sequence"] == sequence
            trap = await kernel.step("", environment, context)

        assert trap.cause == "submit"
        assert kernel.state is KernelState.TASK_READY
        assert context.n_input_tokens == 47  # Three task calls + two reviews.
        assert prompts[0] == "original task"
        assert all(p.count("Do not repeat completed checks") == 1 for p in prompts[1:])
        assert ("previous runtime phase ended with a fault" in prompts[1]) is fault
        assert "previous runtime phase ended with a fault" not in prompts[2]
        assert all("independent harness review is complete" in p for p in prompts[1:])
        if fault:
            events = [json.loads(line) for line in (tmp_path / "faults.jsonl").read_text().splitlines()]
            assert len(events) == 1
            first = json.loads((tmp_path / "transitions/0001/transition.json").read_text())
            assert first["trigger"] == "runtime_fault"
            assert first["fault_event_ids"] == [events[0]["event_id"]]

    asyncio.run(exercise())


@pytest.mark.parametrize("fault", [False, True])
def test_review_done_activates_candidate_before_task_continues(tmp_path: Path, fault: bool) -> None:
    kernel = bind_kernel(tmp_path)
    original = kernel.active_runtime
    original.run_until_trap = AsyncMock(
        side_effect=RuntimeError("terminal failed") if fault else None,
        return_value=Trap(cause="boxbox"),
    )
    candidate = FakeRuntime(tmp_path / "candidate")
    candidate.session = None
    candidate.trap = Trap(cause="submit")
    kernel._read_candidate_commit = AsyncMock(return_value="c" * 40)
    kernel._download_candidate = AsyncMock(return_value=tmp_path / "source")
    kernel._load_candidate = lambda source, commit: candidate
    environment = make_environment()

    entry = asyncio.run(kernel.step("task", environment, AgentContext()))
    assert kernel.state is KernelState.REVIEW_READY
    assert entry.cause == ("fault" if fault else "boxbox")
    assert entry.origin == "a" * 40
    assert original.reviewers == []
    assert not candidate.used

    assert asyncio.run(kernel.step("", environment, AgentContext())) is entry
    assert kernel.state is KernelState.REVIEW_DONE
    assert entry.origin == "a" * 40
    assert entry.result["lineage"]["selected_commit"] == "c" * 40
    assert entry.result["error"] is None
    assert kernel.active_runtime is candidate
    assert not candidate.used
    assert kernel.has_provisional_runtime

    candidate.prepare_resume = MagicMock(wraps=candidate.prepare_resume)
    submission = asyncio.run(kernel.step("", environment, AgentContext()))
    assert submission.cause == "submit"
    assert submission.origin == "c" * 40
    assert submission is not entry
    prompt = candidate.prepare_resume.call_args.args[0]
    assert "activated harness" in prompt
    assert ("previous runtime phase ended with a fault" in prompt) is fault
    assert "fresh terminal shell" not in prompt
    assert kernel.state is KernelState.TASK_READY
    assert candidate.used
    original.run_until_trap.assert_awaited_once()


def test_review_failure_reaches_review_done_before_recovery(tmp_path: Path) -> None:
    kernel = bind_kernel(tmp_path)
    runtime = kernel.active_runtime
    runtime.run_until_trap = AsyncMock(side_effect=[Trap(cause="boxbox"), Trap(cause="submit")])
    runtime.review = AsyncMock(side_effect=RuntimeError("review failed"))
    environment = make_environment()

    asyncio.run(kernel.step("task", environment, AgentContext()))
    asyncio.run(kernel.step("", environment, AgentContext()))
    assert kernel.state is KernelState.REVIEW_DONE
    entry = kernel.trap
    runtime.run_until_trap.assert_awaited_once()
    result = asyncio.run(kernel.step("", environment, AgentContext()))

    assert result.cause == "submit"
    assert kernel.sequence == 1
    runtime.review.assert_awaited_once()
    assert "review transition failed" in runtime.run_until_trap.await_args.args[0]
    summary = json.loads((tmp_path / "transitions" / "0001" / "transition.json").read_text())
    assert summary["outcome"] == "retained"
    assert entry.result == summary
    assert entry.result["error"] in summary["fault_event_ids"]
    assert kernel.active_runtime is runtime


def test_final_delivery_after_internal_review(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    kernel = agent._kernel = bind_kernel(tmp_path)
    runtime = kernel.active_runtime
    runtime.run_until_trap = AsyncMock(
        side_effect=[Trap(cause="boxbox"), Trap(cause="submit"), Trap(cause="submit")]
    )
    kernel._read_candidate_commit = AsyncMock(return_value="a" * 40)
    environment, context = make_environment(), AgentContext()

    asyncio.run(agent.run("task", environment, context))
    assert kernel.state is KernelState.TASK_READY
    assert context.metadata["perfrace_verification_requested"] is True
    asyncio.run(agent.finalize("deliver now", environment, context, timeout_sec=1))

    assert kernel.state is KernelState.DONE
    assert kernel.trap is None
    assert runtime.boxbox_enabled is False
    assert len(runtime.reviewers) == 1
    delivery = runtime.run_until_trap.await_args.args[0]
    assert delivery.startswith("deliver now")
    assert "independent harness review is complete" not in delivery
    summary = json.loads((tmp_path / "transitions/0001/transition.json").read_text())
    assert summary["outcome"] == "retained"
    with pytest.raises(RuntimeError, match="Cannot step a completed Kernel"):
        asyncio.run(agent.resume("more", environment, AgentContext()))


@pytest.mark.parametrize("state", [KernelState.TASK_READY, KernelState.REVIEW_READY, KernelState.REVIEW_DONE])
def test_zero_budget_closes_without_runtime_work(tmp_path: Path, state: KernelState) -> None:
    agent = make_agent(tmp_path)
    kernel = agent._kernel = bind_kernel(tmp_path)
    runtime = kernel.active_runtime
    runtime.trap = Trap(cause="boxbox")
    kernel._read_candidate_commit = AsyncMock(return_value="a" * 40)
    environment = make_environment()
    if state is not KernelState.TASK_READY:
        asyncio.run(kernel.step("task", environment, AgentContext()))
    if state is KernelState.REVIEW_DONE:
        asyncio.run(kernel.step("", environment, AgentContext()))
    assert kernel.state is state
    runtime.run_until_trap = AsyncMock()
    runtime.ensure_agent_session = AsyncMock()
    context = AgentContext(metadata={"perfrace_verification_requested": True})

    asyncio.run(agent.finalize("deliver", environment, context, timeout_sec=0))

    runtime.ensure_agent_session.assert_not_awaited()
    runtime.run_until_trap.assert_not_awaited()
    assert len(runtime.reviewers) == int(state is KernelState.REVIEW_DONE)
    assert context.metadata["perfrace_verification_requested"] is False
    assert kernel.state is KernelState.DONE
    assert kernel.trap is None
    summary = tmp_path / "transitions/0001/transition.json"
    if state is KernelState.REVIEW_DONE:
        assert json.loads(summary.read_text())["outcome"] == "retained"
    else:
        assert not summary.exists()


@pytest.mark.parametrize("timeout", [False, True])
def test_review_interruption_restores_runtime_and_settles_usage(tmp_path: Path, timeout: bool) -> None:
    agent = make_agent(tmp_path)
    kernel = agent._kernel = bind_kernel(tmp_path)
    runtime = kernel.active_runtime
    runtime.trap = Trap(cause="boxbox")
    kernel._restore_runtime_repo = AsyncMock()
    environment, context = make_environment(), AgentContext()

    async def exercise():
        started = asyncio.Event()

        async def review(environment, context, **kwargs):
            context.n_input_tokens = 7
            started.set()
            await asyncio.Event().wait()

        runtime.review = review
        operation = asyncio.create_task(agent.run("task", environment, context))
        await started.wait()
        if timeout:
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(operation, timeout=0.01)
        else:
            operation.cancel()
            with pytest.raises(asyncio.CancelledError):
                await operation

    asyncio.run(exercise())

    kernel._restore_runtime_repo.assert_awaited_once_with(environment, "a" * 40)
    assert runtime.boxbox_enabled is True
    assert context.n_input_tokens == 7
    assert kernel.state is KernelState.REVIEW_DONE
    summary = json.loads((tmp_path / "transitions/0001/transition.json").read_text())
    assert summary["outcome"] == "cancelled"
    assert summary["usage"]["input_tokens"] == 7
    asyncio.run(agent.finalize("deliver", environment, context, timeout_sec=0))
    assert kernel.state is KernelState.DONE
    assert json.loads((tmp_path / "transitions/0001/transition.json").read_text()) == summary


def test_failed_review_restoration_does_not_reach_review_done(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    kernel = agent._kernel = bind_kernel(tmp_path)
    runtime = kernel.active_runtime
    runtime.trap = Trap(cause="boxbox")
    runtime.review = AsyncMock(side_effect=RuntimeError("review failed"))
    kernel._restore_runtime_repo = AsyncMock(side_effect=OSError("restoration failed"))
    environment = make_environment()
    asyncio.run(kernel.step("task", environment, AgentContext()))

    context = AgentContext()
    with pytest.raises(RuntimeError, match="transition and rollback both failed"):
        asyncio.run(agent.resume("", environment, context))

    assert kernel.state is KernelState.REVIEW_READY
    summary = json.loads((tmp_path / "transitions/0001/transition.json").read_text())
    assert summary["outcome"] == "rollback-failed"
    assert kernel.trap.result == summary
    with pytest.raises(RuntimeError, match="Cannot repeat a completed trap handler"):
        asyncio.run(kernel.step("deliver", environment, AgentContext(), review=False))
    with pytest.raises(RuntimeError, match="Cannot repeat a completed trap handler"):
        asyncio.run(kernel.step("", environment, AgentContext()))
    assert json.loads((tmp_path / "transitions/0001/transition.json").read_text()) == summary

    asyncio.run(agent.finalize("deliver", environment, AgentContext(), timeout_sec=0))
    assert kernel.state is KernelState.DONE
    assert kernel.trap is None
    assert json.loads((tmp_path / "transitions/0001/transition.json").read_text()) == summary


def test_kernel_returns_to_harbor_on_submit_trap(tmp_path: Path) -> None:
    kernel = bind_kernel(tmp_path)
    runtime = kernel.active_runtime
    runtime.trap = Trap(cause="submit")
    runtime.review = AsyncMock()
    context = AgentContext()

    trap = asyncio.run(
        kernel.step(
            "target",
            make_environment(),
            context,
            review=True,
        )
    )

    assert runtime.used is True
    assert runtime.boxbox_enabled is True
    runtime.review.assert_not_awaited()
    assert trap is runtime.trap is kernel.trap
    assert kernel.trap.cause == "submit"
    assert kernel.trap.origin == "a" * 40
    assert kernel.trap.result is None


def test_submit_trap_delivers_host_feedback_once(tmp_path: Path) -> None:
    kernel = bind_kernel(tmp_path)
    runtime = kernel.active_runtime
    submission = Trap(cause="submit")
    runtime.run_until_trap = AsyncMock(side_effect=[submission, None, None])
    environment, context = make_environment(), AgentContext()
    feedback = "Judge result: CORRECT, 1.5 seconds."

    async def exercise():
        trap = await kernel.step("task", environment, context, initial_task=True)
        assert trap is submission is kernel.trap
        assert trap.cause == "submit"
        assert trap.origin == "a" * 40
        assert trap.result is None
        assert await kernel.step(feedback, environment, context) is None
        assert trap.result == {"feedback": feedback}
        assert kernel.trap is None
        await kernel.step("Try the next experiment.", environment, context)

    asyncio.run(exercise())

    prompts = [call.args[0] for call in runtime.run_until_trap.await_args_list]
    assert prompts[1].startswith(feedback)
    assert feedback not in prompts[2]
    assert kernel.sequence == 0
    assert kernel.state is KernelState.TASK_READY


@pytest.mark.parametrize("invalid", ["submit", 42, Trap(cause="fault")])
@pytest.mark.parametrize("review_enabled", [False, True])
def test_kernel_rejects_invalid_runtime_traps(tmp_path: Path, invalid, review_enabled) -> None:
    kernel = bind_kernel(tmp_path)
    kernel.active_runtime.run_until_trap = AsyncMock(return_value=invalid)

    async def exercise():
        return await kernel.step(
            "task", make_environment(), AgentContext(), review=review_enabled,
        )

    if review_enabled:
        trap = asyncio.run(exercise())
        assert trap is not invalid
        assert trap.cause == "fault"
        assert trap.origin == "a" * 40
        assert kernel.state is KernelState.REVIEW_READY
        event = json.loads((tmp_path / "faults.jsonl").read_text())
        assert trap.fault == event["event_id"]
        assert "Unsupported runtime trap" in event["error"]["message"]
    else:
        with pytest.raises(RuntimeError, match="Unsupported runtime trap"):
            asyncio.run(exercise())
        assert kernel.trap is None
        assert kernel.state is KernelState.TASK_READY


def test_kernel_propagates_runtime_fault_when_review_is_disabled(tmp_path: Path) -> None:
    kernel = bind_kernel(tmp_path)
    runtime = kernel.active_runtime
    runtime.run_until_trap = AsyncMock(side_effect=RuntimeError("runtime crashed"))
    kernel._enter = AsyncMock()

    with pytest.raises(RuntimeError, match="runtime crashed"):
        asyncio.run(
            kernel.step(
                "target",
                make_environment(),
                AgentContext(),
                review=False,
            )
        )

    assert runtime.boxbox_enabled is False
    kernel._enter.assert_not_awaited()


def test_kernel_reviews_runtime_fault_and_continues_selected_runtime(
    tmp_path: Path,
    monkeypatch,
) -> None:
    kernel = bind_kernel(tmp_path)
    runtime = kernel.active_runtime
    runtime.prepare_resume = MagicMock(
        side_effect=lambda instruction: f"{instruction}\n\nruntime continuation hook"
    )
    runtime.run_until_trap = AsyncMock(
        side_effect=[
            RuntimeError("runtime crashed"),
            Trap(cause="submit"),
        ]
    )
    runtime.review = AsyncMock(return_value=ReviewResult())
    monkeypatch.setattr(
        kernel,
        "_read_candidate_commit",
        AsyncMock(return_value="a" * 40),
    )
    environment = make_environment()

    asyncio.run(
        kernel.step(
            "target",
            environment,
            AgentContext(),
            review=True,
        )
    )

    assert kernel.state is KernelState.REVIEW_READY
    asyncio.run(kernel.step("", environment, AgentContext()))
    assert kernel.state is KernelState.REVIEW_DONE
    asyncio.run(kernel.step("", environment, AgentContext()))
    assert runtime.run_until_trap.await_count == 2
    assert runtime.prepare_resume.call_count == 2
    recovery_prompt = runtime.run_until_trap.await_args.args[0]
    assert "previous runtime phase ended with a fault" in recovery_prompt
    assert recovery_prompt.endswith("runtime continuation hook")
    assert recovery_prompt.count("Do not repeat completed checks") == 1
    runtime.review.assert_awaited_once()
    events = [json.loads(line) for line in (tmp_path / "faults.jsonl").read_text().splitlines()]
    assert events[0]["source"] == "runtime"
    assert events[0]["stage"] == "runtime_execution"
    assert events[0]["error"]["type"] == "RuntimeError"
    assert events[0]["error"]["message"] == "runtime crashed"
    assert "RuntimeError: runtime crashed" in events[0]["error"]["traceback"]
    transition = json.loads((tmp_path / "transitions" / "0001" / "transition.json").read_text())
    assert transition["trigger"] == "runtime_fault"
    assert transition["fault_event_ids"] == [events[0]["event_id"]]
    assert list((tmp_path / "transitions" / "0001").glob(".fault-*.jsonl")) == []


def test_kernel_propagates_fault_journal_failure(tmp_path: Path, monkeypatch) -> None:
    kernel = bind_kernel(tmp_path)
    active = kernel.active_runtime
    monkeypatch.setattr(
        kernel,
        "_append_fault",
        AsyncMock(side_effect=OSError("journal unavailable")),
    )

    with pytest.raises(RuntimeError, match="Failed to append runtime fault"):
        asyncio.run(
            kernel._enter(
                Trap(cause="fault"),
                make_environment(),
                fault=RuntimeError("runtime crashed"),
            )
        )

    assert active.reviewers == []


def test_kernel_merges_usage_before_reviewing_runtime_fault(
    tmp_path: Path,
    monkeypatch,
) -> None:
    agent = make_agent(tmp_path)
    agent._kernel.bind(commit="b" * 40)
    runtime = agent._kernel.active_runtime
    runtime.ensure_agent_session = AsyncMock()

    async def fail(self, instruction, environment, segment):
        segment.n_input_tokens = 9
        segment.n_output_tokens = 4
        raise RuntimeError("model failed")

    monkeypatch.setattr(
        "harbor.agents.terminus_2.terminus_2.Terminus2.run",
        fail,
    )
    agent._kernel._enter = AsyncMock(side_effect=RuntimeError("review failed"))
    context = AgentContext()

    with pytest.raises(RuntimeError, match="review failed"):
        asyncio.run(
            agent._kernel.step(
                "target",
                make_environment(),
                context,
                review=True,
                initial_task=True,
            )
        )

    assert context.n_input_tokens == 9
    assert context.n_output_tokens == 4
    runtime_fault = agent._kernel._enter.await_args.kwargs["fault"]
    assert str(runtime_fault) == "model failed"


def test_kernel_keeps_successor_provisional_across_submit(
    tmp_path: Path,
    monkeypatch,
) -> None:
    kernel = bind_kernel(tmp_path)
    confirmed = kernel.active_runtime
    candidate = FakeRuntime(tmp_path / "candidate")
    candidate.session = None
    candidate.prepare_resume = MagicMock(wraps=candidate.prepare_resume)
    monkeypatch.setattr(
        kernel,
        "_read_candidate_commit",
        AsyncMock(return_value="c" * 40),
    )
    monkeypatch.setattr(
        kernel,
        "_download_candidate",
        AsyncMock(return_value=tmp_path / "source"),
    )
    monkeypatch.setattr(kernel, "_load_candidate", lambda source, commit: candidate)
    asyncio.run(run_review(kernel, make_environment()))
    candidate.prepare_resume.assert_not_called()
    candidate.trap = Trap(cause="submit")

    trap = asyncio.run(
        kernel.step(
            "continue",
            make_environment(),
            AgentContext(),
            review=True,
        )
    )

    assert trap.cause == "submit"
    assert kernel.active_runtime is candidate
    assert kernel.confirmed_runtime is confirmed
    assert kernel.has_provisional_runtime is True
    candidate.prepare_resume.assert_called_once()


def test_kernel_rejects_review_entry_before_task_continuation(
    tmp_path: Path,
    monkeypatch,
) -> None:
    kernel = bind_kernel(tmp_path)
    candidate = FakeRuntime(tmp_path / "candidate")
    candidate.session = None
    monkeypatch.setattr(
        kernel,
        "_read_candidate_commit",
        AsyncMock(return_value="c" * 40),
    )
    monkeypatch.setattr(
        kernel,
        "_download_candidate",
        AsyncMock(return_value=tmp_path / "source"),
    )
    monkeypatch.setattr(kernel, "_load_candidate", lambda source, commit: candidate)
    asyncio.run(run_review(kernel, make_environment()))

    with pytest.raises(RuntimeError, match="Cannot enter a trap from REVIEW_DONE"):
        asyncio.run(kernel._enter(Trap(cause="boxbox"), make_environment()))


def test_kernel_rolls_back_faulting_provisional_before_review(
    tmp_path: Path,
    monkeypatch,
) -> None:
    kernel = bind_kernel(tmp_path)
    confirmed = kernel.active_runtime
    original_session = confirmed.session
    candidate = FakeRuntime(tmp_path / "candidate")
    candidate.session = None
    read_commit = AsyncMock(side_effect=["c" * 40, "a" * 40])
    monkeypatch.setattr(kernel, "_read_candidate_commit", read_commit)
    monkeypatch.setattr(
        kernel,
        "_download_candidate",
        AsyncMock(return_value=tmp_path / "source"),
    )
    monkeypatch.setattr(kernel, "_load_candidate", lambda source, commit: candidate)
    environment = make_environment()
    asyncio.run(run_review(kernel, environment))

    candidate.run_until_trap = AsyncMock(side_effect=ValueError("expected 8, got 7"))
    candidate.conversation = ["faulting candidate state"]
    confirmed.run_until_trap = AsyncMock(return_value=Trap(cause="submit"))
    context = AgentContext()

    trap = asyncio.run(
        kernel.step(
            "continue",
            environment,
            context,
            review=True,
        )
    )
    assert trap.cause == "fault"
    assert trap.origin == "c" * 40
    captured = json.loads((tmp_path / trap.state).read_text())
    assert captured["origin"] == "c" * 40
    assert captured["runtime"]["conversation"] == ["faulting candidate state"]
    assert trap.result is None
    assert kernel.state is KernelState.REVIEW_READY
    assert kernel.active_runtime is confirmed
    assert len(confirmed.reviewers) == 1
    confirmed.run_until_trap.assert_not_awaited()
    asyncio.run(kernel.step("", environment, context))
    assert kernel.state is KernelState.REVIEW_DONE
    confirmed.run_until_trap.assert_not_awaited()
    asyncio.run(kernel.step("", environment, context))
    assert "provisional runtime faulted and was rolled back" in (
        confirmed.run_until_trap.await_args.args[0]
    )

    assert kernel.active_runtime is confirmed
    assert kernel.confirmed_runtime is confirmed
    assert kernel.has_provisional_runtime is False
    assert confirmed.session is original_session
    assert candidate.session is None
    assert confirmed.restart_count == 1
    assert confirmed.reconcile_count == 1
    original_session.stop.assert_awaited_once()
    original_session.start.assert_awaited_once()
    assert len(confirmed.reviewers) == 2
    assert candidate.reviewers == []
    faults = [json.loads(line) for line in (tmp_path / "faults.jsonl").read_text().splitlines()]
    assert len(faults) == 1
    assert faults[0]["active_commit"] == "c" * 40
    assert faults[0]["error"]["message"] == "expected 8, got 7"
    rollback = json.loads((tmp_path / "transitions" / "0002" / "transition.json").read_text())
    assert rollback["outcome"] == "retained"
    assert rollback["runtime_selection"] == {
        "confirmed_commit": "a" * 40,
        "active_commit": "a" * 40,
        "provisional": False,
    }
    assert len(list((tmp_path / "transitions").glob("*/transition.json"))) == 2


@pytest.mark.parametrize("first_error", [None, RuntimeError, asyncio.CancelledError])
@pytest.mark.parametrize("user", ["task-user", 1201, None])
def test_reviews_start_fresh_after_completion_or_failure_and_state_transfer(
    tmp_path: Path,
    monkeypatch,
    first_error,
    user,
) -> None:
    agent = make_agent(tmp_path)
    agent._kernel.bind(commit="b" * 40)
    runtime = agent._kernel.active_runtime
    runtime.set_task_instruction("optimize the target")
    runtime.override_boxbox_policy("custom replay policy")
    sessions = [SimpleNamespace(start=AsyncMock(), stop=AsyncMock()) for _ in range(2)]
    factory = MagicMock(side_effect=sessions)
    monkeypatch.setattr(review, "TmuxSession", factory)
    environment = make_environment()
    environment.default_user = user

    for sequence in (1, 2):
        reviewer = agent._kernel._create_reviewer(
            runtime, tmp_path / "transitions" / f"{sequence:04d}",
        )

        async def execute(instruction, environment, context):
            assert reviewer._pending_chat_state["messages"] == [
                {"role": "system", "content": reviewer.system_prompt()},
                {"role": "user", "content": "Original target task:\noptimize the target"},
            ]
            assert f"Review transition {sequence}" in instruction
            reviewer._chat = Chat(reviewer._llm)
            reviewer._chat.load_state(reviewer._pending_chat_state)
            reviewer._chat._messages.append(
                {"role": "assistant", "content": f"diagnosis from review {sequence}"},
            )
            if sequence == 1 and first_error is not None:
                raise first_error("interrupted review")
            return Trap(cause="submit")

        reviewer.run_until_trap = AsyncMock(side_effect=execute)
        execution = review.run(
            runtime, environment, AgentContext(), sequence=sequence,
            reviewer=reviewer, fault_report=None, feedback_enabled=False,
        )
        if sequence == 1 and first_error is not None:
            with pytest.raises(first_error, match="interrupted review"):
                asyncio.run(execution)
        else:
            asyncio.run(execution)
        sessions[sequence - 1].start.assert_awaited_once()
        sessions[sequence - 1].stop.assert_awaited_once()

        # Hot activation and replay transfer task state, not a prior review's Chat.
        snapshot = runtime.snapshot()
        assert "diagnosis from review" not in json.dumps(snapshot)
        successor = type(runtime)(logs_dir=tmp_path, model_name="openai/gpt-test")
        successor.restore(snapshot)
        runtime = successor

    assert factory.call_args_list[0].kwargs["session_name"] == "runtime-review-0001"
    assert factory.call_args_list[1].kwargs["session_name"] == "runtime-review-0002"
    first_session = factory.call_args_list[0]
    assert first_session.kwargs["user"] == user
    assert first_session.kwargs["extra_env"]["HARNESS_PYTHON"] == VALIDATION_PYTHON
    model_config = json.loads(first_session.kwargs["extra_env"]["HARNESS_MODEL_CONFIG"])
    assert model_config["model_name"] == "openai/gpt-test"
    assert model_config["reasoning_effort"] == "high"
    assert model_config["use_responses_api"] is True
    assert "api_key" not in model_config["llm_kwargs"]
    assert first_session.kwargs["extra_env"]["LLM_API_KEY"] == "test-key"
    assert "HARNESS_PYTHON" not in runtime._extra_env
    assert "HARNESS_MODEL_CONFIG" not in runtime._extra_env
    assert factory.call_count == 2


def test_adapter_reviews_target_phases_but_not_final_delivery(tmp_path: Path) -> None:
    from boxbox.terminus_boxbox.kernel.lifecycle import RESUME_NUDGE

    agent = make_agent(tmp_path)
    runtime = agent._kernel.active_runtime
    runtime.ensure_agent_session = AsyncMock()
    runtime.run_until_trap = AsyncMock(return_value=Trap(cause="submit"))
    runtime._pending_chat_state = runtime.export_target_state()["target"]
    runtime.review = AsyncMock()
    environment, context = make_environment(), AgentContext()

    asyncio.run(agent.run("original task", environment, context))
    assert runtime._boxbox_enabled is True
    assert "boxbox" in [t["function"]["name"] for t in runtime._get_tool_definitions()]
    asyncio.run(agent.resume("judge feedback", environment, context))
    resume_prompt = runtime.run_until_trap.await_args.args[0]
    assert resume_prompt.startswith("judge feedback\n\n")
    assert RESUME_NUDGE in resume_prompt
    assert runtime._boxbox_enabled is True
    asyncio.run(agent.finalize("deliver best", environment, context, timeout_sec=1))
    assert runtime._boxbox_enabled is False
    runtime.review.assert_not_awaited()


def test_mixed_tools_execute_in_order_and_finish_batch_before_submit(tmp_path: Path) -> None:
    runtime, chat = prepare_native_loop(tmp_path)
    observed = []

    async def commands(commands, session):
        observed.append(commands[0].keystrokes)
        assert runtime._runtime_trap is None
        return False, "command result"

    async def image(*args):
        observed.append("image")
        return "image result"

    runtime._execute_commands = AsyncMock(side_effect=commands)
    runtime._execute_image_read = AsyncMock(side_effect=image)
    runtime._call_llm_with_tools = AsyncMock(
        return_value=ToolCallResponse(
            content="",
            tool_calls=[
                native_call("first", "execute_commands", {"commands": [{"keystrokes": "first"}]}),
                native_call("submit", "submit"),
                native_call(
                    "image",
                    "image_read",
                    {"file_path": "plot.png", "image_read_instruction": "read"},
                ),
                native_call("last", "execute_commands", {"commands": [{"keystrokes": "last"}]}),
            ],
        )
    )
    asyncio.run(runtime._run_agent_loop("task", chat))
    assert observed == ["first", "image", "last"]
    assert runtime._runtime_trap.cause == "submit"
    assert [m["tool_call_id"] for m in chat.messages if m["role"] == "tool"] == [
        "first",
        "submit",
        "image",
        "last",
    ]
    assert_reloadable(chat)


@pytest.mark.parametrize(
    "invalid",
    [
        "{",
        "[]",
        '{"commands": null}',
        '{"commands": [null]}',
        '{"commands": [{"keystrokes": 42}]}',
        '{"commands": [{"duration": -1}]}',
        '{"commands": [{"duration": "10"}]}',
        '{"commands": [{"duration": NaN}]}',
        '{"commands": [{"duration": true}]}',
        '{"analysis": []}',
        '{"commands": [{"keystrokes": "must not run"}, {"duration": null}]}',
    ],
)
def test_invalid_tool_arguments_do_not_execute_any_part_of_call(
    tmp_path: Path, invalid: str
) -> None:
    runtime, chat = prepare_native_loop(tmp_path)
    call = native_call("invalid", "execute_commands")
    call["function"]["arguments"] = invalid
    runtime._call_llm_with_tools = AsyncMock(
        return_value=ToolCallResponse(
            content="",
            tool_calls=[call, native_call("submit", "submit")],
        )
    )
    asyncio.run(runtime._run_agent_loop("task", chat))
    runtime._execute_commands.assert_not_awaited()
    result = next(m for m in chat.messages if m.get("tool_call_id") == "invalid")
    assert "Invalid arguments" in result["content"]
    assert_reloadable(chat)


@pytest.mark.parametrize("name", ["boxbox", "review_context", "unknown"])
def test_unavailable_tools_return_feedback_without_actions(tmp_path: Path, name: str) -> None:
    runtime, chat = prepare_native_loop(tmp_path)
    runtime.configure_target_phase(boxbox_enabled=False)
    runtime._call_llm_with_tools = AsyncMock(
        side_effect=[
            ToolCallResponse(content="", tool_calls=[native_call("bad", name)]),
            ToolCallResponse(content="", tool_calls=[native_call("submit", "submit")]),
        ]
    )
    asyncio.run(runtime._run_agent_loop("task", chat))
    runtime._execute_commands.assert_not_awaited()
    sent = runtime._call_llm_with_tools.await_args_list[1].args[0]
    assert sent[-1]["role"] == "tool"
    assert "Unknown function" in sent[-1]["content"]
    assert_reloadable(chat)


@pytest.mark.parametrize(
    "fault", [RuntimeError("command failed"), asyncio.CancelledError("cancel")]
)
def test_interrupted_batch_keeps_completed_results_and_seals_unexecuted_calls(
    tmp_path: Path, fault
) -> None:
    runtime, chat = prepare_native_loop(tmp_path)
    runtime._call_llm_with_tools = AsyncMock(
        return_value=ToolCallResponse(
            content="",
            tool_calls=[
                native_call(
                    f"call-{i}", "execute_commands", {"commands": [{"keystrokes": str(i)}]}
                )
                for i in range(3)
            ],
        )
    )
    runtime._execute_commands.side_effect = [(False, "finished first"), fault]
    with pytest.raises(type(fault)):
        asyncio.run(runtime._run_agent_loop("task", chat))
    results = [m for m in chat.messages if m["role"] == "tool"]
    assert results[0]["content"] == "finished first"
    assert "partially completed" in results[1]["content"]
    assert "NOT EXECUTED" in results[2]["content"]
    assert runtime._execute_commands.await_count == 2
    assert len(runtime._trajectory_steps[-1].observation.results) == 3
    assert_reloadable(chat)

    # Resume from the serialized conversation; old calls must not be replayed.
    restored = Chat(runtime._llm)
    restored.load_state(chat.dump_state())
    runtime._call_llm_with_tools = AsyncMock(
        return_value=ToolCallResponse(
            content="",
            tool_calls=[native_call("submit", "submit")],
        )
    )
    asyncio.run(runtime._run_agent_loop("resume", restored))
    assert runtime._execute_commands.await_count == 2
    assert_reloadable(restored)


def tool_history(chat: Chat) -> None:
    chat._messages = [
        {"role": "system", "content": "system contract"},
        {"role": "user", "content": "original task"},
        {
            "role": "assistant",
            "content": "analysis",
            "tool_calls": [
                native_call(
                    "measurement",
                    "execute_commands",
                    {"commands": [{"keystrokes": "measure speed"}]},
                ),
                native_call(
                    "image",
                    "image_read",
                    {"file_path": "plot.png", "image_read_instruction": "read"},
                ),
            ],
        },
        {"role": "tool", "tool_call_id": "measurement", "content": "speedup=1.25"},
        {"role": "tool", "tool_call_id": "image", "content": "hotspot=parser"},
    ]


def summary_responses():
    from harbor.models.trajectories import SubagentTrajectoryRef

    return [
        (LLMResponse(content=text), SubagentTrajectoryRef(trajectory_path=f"{text}.json"))
        for text in ("summary", "questions", "answers")
    ]


def test_three_step_summary_receives_tool_names_arguments_ids_and_outputs(tmp_path: Path) -> None:
    runtime, chat = prepare_native_loop(tmp_path)
    tool_history(chat)
    chat._last_response_id = "prior-response"
    chat._cumulative_input_tokens = 123
    runtime._session.capture_pane = AsyncMock(return_value="current pane")
    runtime._run_subagent = AsyncMock(side_effect=summary_responses())

    handoff, refs = asyncio.run(runtime._summarize(chat, "original task", runtime._session))

    assert runtime._run_subagent.await_count == 3
    for index in (0, 2):
        messages = runtime._run_subagent.await_args_list[index].kwargs["message_history"]
        text = json.dumps(messages)
        for evidence in [
            "measurement",
            "execute_commands",
            "measure speed",
            "speedup=1.25",
            "hotspot=parser",
        ]:
            assert evidence in text
        assert all(m["role"] != "tool" and "tool_calls" not in m for m in messages)
    assert runtime._run_subagent.await_args_list[1].kwargs["message_history"] == []
    assert "summary" in chat.messages[1]["content"]
    assert "current pane" in chat.messages[1]["content"]
    assert chat.messages[-2]["content"] == "questions"
    assert "answers" in handoff
    assert chat.messages[-1] == {"role": "user", "content": handoff}
    assert len(refs) == 3
    assert chat._last_response_id is None
    assert chat.total_input_tokens == 123
    assert_reloadable(chat)


@pytest.mark.parametrize("failure_stage", [0, 1, 2])
def test_summary_failure_leaves_live_chat_and_response_chain_unchanged(
    tmp_path: Path, failure_stage: int
) -> None:
    runtime, chat = prepare_native_loop(tmp_path)
    tool_history(chat)
    before = chat.dump_state()
    chat._last_response_id = "prior-response"
    runtime._session.capture_pane = AsyncMock(return_value="pane")
    runtime._run_subagent = AsyncMock(
        side_effect=summary_responses()[:failure_stage] + [RuntimeError("summary failed")]
    )
    with pytest.raises(RuntimeError, match="summary failed"):
        asyncio.run(runtime._summarize(chat, "task", runtime._session))
    assert chat.dump_state() == before
    assert chat._last_response_id == "prior-response"
    assert_reloadable(chat)


def test_context_unwind_never_leaves_partial_tool_batches(tmp_path: Path) -> None:
    runtime, chat = prepare_native_loop(tmp_path)
    tool_history(chat)
    runtime._llm.get_model_context_limit = MagicMock(return_value=10)
    runtime._count_total_tokens = MagicMock(side_effect=lambda current: len(current.messages) * 2)
    runtime._unwind_messages_to_free_tokens(chat, target_free_tokens=4)
    assert [m["role"] for m in chat.messages] == ["system", "user"]
    assert_reloadable(chat)


@pytest.mark.parametrize("recovery", ["policy", "context", "output"])
def test_recovery_responses_get_real_tool_results(tmp_path: Path, recovery: str) -> None:
    from harbor.llms.base import ContextLengthExceededError, OutputLengthExceededError

    runtime, chat = prepare_native_loop(tmp_path)
    tool_history(chat)
    errors = {
        "policy": ContentPolicyViolationError("flagged", model="test", llm_provider="openai"),
        "context": ContextLengthExceededError("full"),
        "output": OutputLengthExceededError("long"),
    }
    runtime._enable_summarize = recovery == "context"
    runtime._check_proactive_summarization = AsyncMock(return_value=None)
    runtime._unwind_messages_to_free_tokens = MagicMock()
    runtime._session.capture_pane = AsyncMock(return_value="pane")
    runtime._run_subagent = AsyncMock(side_effect=summary_responses())
    runtime._call_llm_with_tools = AsyncMock(
        side_effect=[
            errors[recovery],
            ToolCallResponse(
                content="",
                tool_calls=[native_call("recovered", "execute_commands")],
                usage=UsageInfo(
                    prompt_tokens=7, completion_tokens=3, cache_tokens=2, cost_usd=0.01
                ),
            ),
            ToolCallResponse(content="", tool_calls=[native_call("submit", "submit")]),
        ]
    )
    asyncio.run(runtime._run_agent_loop("continue", chat, original_instruction="original task"))
    sent = runtime._call_llm_with_tools.await_args_list[-1].args[0]
    assert sent[-1] == {
        "role": "tool",
        "tool_call_id": "recovered",
        "content": "terminal evidence",
    }
    assert all(m.get("content") != "executed" for m in sent)
    assert chat.total_input_tokens == 7
    assert chat.total_output_tokens == 3
    assert chat.total_cache_tokens == 2
    assert chat.total_cost == pytest.approx(0.01)
    assert_reloadable(chat)


def test_failed_fallback_summary_and_retry_leave_original_history(tmp_path: Path) -> None:
    from harbor.llms.base import ContextLengthExceededError

    runtime, chat = prepare_native_loop(tmp_path)
    tool_history(chat)
    before = chat.dump_state()
    runtime._enable_summarize = True
    runtime._llm.get_model_context_limit = MagicMock(return_value=10)
    runtime._count_total_tokens = MagicMock(return_value=100)
    runtime._summarize = AsyncMock(side_effect=RuntimeError("summary failed"))
    runtime._session.capture_pane = AsyncMock(return_value="pane")
    runtime._call_llm_with_tools = AsyncMock(
        side_effect=[
            ContextLengthExceededError("full"),
            RuntimeError("retry failed"),
        ]
    )
    with pytest.raises(RuntimeError, match="retry failed"):
        asyncio.run(
            runtime._handle_llm_interaction(
                chat, None, (None, None, None), "task", runtime._session
            )
        )
    assert chat.dump_state() == before
    assert_reloadable(chat)


@pytest.mark.parametrize(
    "cleanup", ["success", "failure", "timeout", "repeated-cancel", "no-session"]
)
def test_phase_cancellation_interrupts_with_bound_and_preserves_original_cancel(
    tmp_path: Path,
    monkeypatch,
    cleanup: str,
) -> None:
    from harbor.agents.terminus_2 import Terminus2

    from boxbox.terminus_boxbox.terminus import agent as agent_module

    runtime, chat = prepare_native_loop(tmp_path)
    tool_history(chat)
    runtime._chat = chat
    runtime._append_review_trajectory = MagicMock()
    session = runtime._session
    session.stop = AsyncMock()
    session.start = AsyncMock()
    monkeypatch.setattr(agent_module, "CANCEL_INTERRUPT_TIMEOUT_SEC", 0.03)

    async def exercise():
        running, cleaning = asyncio.Event(), asyncio.Event()

        async def run(*args):
            running.set()
            await asyncio.Future()

        async def send_keys(*args, **kwargs):
            cleaning.set()
            if cleanup == "failure":
                raise RuntimeError("transport down")
            if cleanup in {"timeout", "repeated-cancel"}:
                await asyncio.Future()

        monkeypatch.setattr(Terminus2, "run", run)
        session.send_keys = AsyncMock(side_effect=send_keys)
        if cleanup == "no-session":
            runtime._session = None
        task = asyncio.create_task(
            runtime.run_until_trap("task", make_environment(), AgentContext())
        )
        await running.wait()
        start = time.monotonic()
        task.cancel("original cancel")
        if cleanup == "repeated-cancel":
            await cleaning.wait()
            task.cancel("second cancel")
        with pytest.raises(asyncio.CancelledError) as error:
            await task
        assert error.value.args == ("original cancel",)
        assert time.monotonic() - start < 0.5
        await asyncio.sleep(0)
        if cleanup != "no-session":
            session.send_keys.assert_awaited_once_with("C-c", block=False, min_timeout_sec=0.0)
            assert runtime._session is session
        else:
            session.send_keys.assert_not_awaited()
        session.stop.assert_not_awaited()
        session.start.assert_not_awaited()
        restored = Chat(runtime._llm)
        restored.load_state(runtime._pending_chat_state)
        assert restored.messages == chat.messages

    asyncio.run(exercise())


def test_timeout_interrupts_inflight_tool_and_exports_resumable_state(
    tmp_path: Path, monkeypatch
) -> None:
    from harbor.agents.terminus_2 import Terminus2

    runtime, chat = prepare_native_loop(tmp_path)
    runtime._chat = chat
    runtime._session.send_keys = AsyncMock()
    runtime._call_llm_with_tools = AsyncMock(
        return_value=ToolCallResponse(
            content="",
            tool_calls=[
                native_call("slow", "execute_commands"),
                native_call("later", "submit"),
            ],
        )
    )

    async def commands(*args):
        await asyncio.Future()

    async def run(*args):
        await runtime._run_agent_loop("task", chat)

    runtime._execute_commands = AsyncMock(side_effect=commands)
    monkeypatch.setattr(Terminus2, "run", run)

    async def exercise():
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(
                runtime.run_until_trap("task", make_environment(), runtime._context), timeout=0.05
            )

    asyncio.run(exercise())
    runtime._session.send_keys.assert_awaited_once_with("C-c", block=False, min_timeout_sec=0.0)
    assert "partially completed" in chat.messages[-2]["content"]
    assert "NOT EXECUTED" in chat.messages[-1]["content"]
    assert runtime._runtime_trap is None
    restored = Chat(runtime._llm)
    restored.load_state(runtime._pending_chat_state)


@pytest.mark.parametrize("previous_evidence", [False, True])
def test_boxbox_request_uses_prior_evidence_and_yields_with_paired_results(
    tmp_path: Path,
    previous_evidence: bool,
) -> None:
    runtime, chat = prepare_native_loop(tmp_path)
    runtime.configure_target_phase(boxbox_enabled=True)
    runtime._review_eligible = previous_evidence
    runtime._call_llm_with_tools = AsyncMock(
        side_effect=[
            ToolCallResponse(
                content="",
                tool_calls=[
                    native_call(
                        "work", "execute_commands", {"commands": [{"keystrokes": "measure"}]}
                    ),
                    native_call("review", "boxbox"),
                ],
            ),
            ToolCallResponse(content="", tool_calls=[native_call("submit", "submit")]),
        ]
    )
    asyncio.run(runtime._run_agent_loop("task", chat))
    assert runtime._runtime_trap.cause == (
        "boxbox" if previous_evidence else "submit"
    )
    result = next(m for m in chat.messages if m.get("tool_call_id") == "review")
    if previous_evidence:
        assert "Harness review requested" in result["content"]
    else:
        assert "WARNINGS:" in result["content"]
    assert runtime._review_eligible is True
    assert_reloadable(chat)


@pytest.mark.parametrize("call_ids", [["same", "same"], [""], [None]])
def test_invalid_native_ids_are_rejected_before_any_execution(tmp_path: Path, call_ids) -> None:
    runtime, chat = prepare_native_loop(tmp_path)
    before = chat.dump_state()
    runtime._call_llm_with_tools = AsyncMock(
        return_value=ToolCallResponse(
            content="",
            tool_calls=[native_call(call_id, "execute_commands") for call_id in call_ids],
        )
    )
    with pytest.raises(ValueError, match="IDs"):
        asyncio.run(runtime._run_agent_loop("task", chat))
    runtime._execute_commands.assert_not_awaited()
    assert chat.dump_state() == before
    assert_reloadable(chat)


def test_cancellation_during_summary_preserves_original_history(tmp_path: Path) -> None:
    runtime, chat = prepare_native_loop(tmp_path)
    tool_history(chat)
    before = chat.dump_state()
    runtime._run_subagent = AsyncMock(side_effect=asyncio.CancelledError())
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(runtime._summarize(chat, "task", runtime._session))
    assert chat.dump_state() == before
    assert_reloadable(chat)


@pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux is not installed")
def test_real_tmux_cancellation_stops_foreground_and_preserves_shell(
    tmp_path: Path, monkeypatch
) -> None:
    import os
    import tempfile

    from harbor.agents.terminus_2 import Terminus2

    runtime, chat = prepare_native_loop(tmp_path)
    runtime._chat = chat
    # Use an isolated socket directory, never the developer's tmux server.
    with tempfile.TemporaryDirectory(prefix="boxbox-tmux-") as socket_dir:
        env = {**os.environ, "TMUX_TMPDIR": socket_dir}
        env.pop("TMUX", None)
        subprocess.run(
            [
                "tmux",
                "-f",
                "/dev/null",
                "new-session",
                "-d",
                "-s",
                "target",
                "bash --noprofile --norc",
            ],
            env=env,
            check=True,
            capture_output=True,
        )
        try:

            async def local_exec(command, **kwargs):
                process = await asyncio.create_subprocess_shell(
                    command,
                    env=env,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                stdout, stderr = await process.communicate()
                return ExecResult(
                    stdout=stdout.decode(), stderr=stderr.decode(), return_code=process.returncode
                )

            session = TmuxSession(
                session_name="target",
                environment=SimpleNamespace(exec=local_exec),
                logging_path=tmp_path / "terminal.log",
                local_asciinema_recording_path=None,
                remote_asciinema_recording_path=None,
            )
            runtime._session = session
            # Restore actual command execution; only the model is mocked.
            del runtime._execute_commands
            runtime._call_llm_with_tools = AsyncMock(
                return_value=ToolCallResponse(
                    content="",
                    tool_calls=[
                        native_call(
                            "slow",
                            "execute_commands",
                            {
                                "commands": [
                                    {
                                        "keystrokes": "export TEST_SHELL_STATE=retained\nsleep 60\n",
                                        "duration": 60,
                                    }
                                ]
                            },
                        ),
                        native_call("later", "submit"),
                    ],
                )
            )

            async def run(*args):
                await runtime._run_agent_loop("task", chat)

            monkeypatch.setattr(Terminus2, "run", run)

            async def exercise():
                task = asyncio.create_task(
                    runtime.run_until_trap("task", make_environment(), runtime._context)
                )
                try:
                    async with asyncio.timeout(5):
                        while True:
                            result = await local_exec(
                                "tmux display-message -p -t target '#{pane_current_command}'"
                            )
                            if result.stdout.strip() == "sleep":
                                break
                            await asyncio.sleep(0.01)
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                    async with asyncio.timeout(5):
                        while True:
                            result = await local_exec(
                                "tmux display-message -p -t target '#{pane_current_command}'"
                            )
                            if result.stdout.strip() == "bash":
                                break
                            await asyncio.sleep(0.01)
                    assert await session.is_session_alive()
                    _, output = await runtime._execute_commands(
                        [
                            Command(
                                keystrokes="printf 'STATE:%s\\n' \"$TEST_SHELL_STATE\"\n",
                                duration_sec=1,
                            ),
                        ],
                        session,
                    )
                    assert "STATE:retained" in output
                    assert "NOT EXECUTED" in chat.messages[-1]["content"]
                    assert_reloadable(chat)
                finally:
                    if not task.done():
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)

            asyncio.run(exercise())
        finally:
            subprocess.run(["tmux", "kill-server"], env=env, check=False, capture_output=True)


@pytest.mark.parametrize(
    "failure", [RuntimeError("model failed"), asyncio.CancelledError("cancel")]
)
def test_proactive_handoff_survives_failure_before_next_model_response(
    tmp_path: Path, failure
) -> None:
    runtime, chat = prepare_native_loop(tmp_path)
    tool_history(chat)
    runtime._enable_summarize = True
    runtime._session.capture_pane = AsyncMock(return_value="pane")
    runtime._run_subagent = AsyncMock(side_effect=summary_responses())
    runtime._check_proactive_summarization = runtime._summarize
    runtime._call_llm_with_tools = AsyncMock(side_effect=failure)
    with pytest.raises(type(failure)):
        asyncio.run(runtime._run_agent_loop("continue", chat, original_instruction="task"))
    sent = runtime._call_llm_with_tools.await_args.args[0]
    assert chat.messages == sent
    assert sum("Here are the answers" in (m.get("content") or "") for m in sent) == 1
    assert "answers" in chat.messages[-1]["content"]
    assert_reloadable(chat)
