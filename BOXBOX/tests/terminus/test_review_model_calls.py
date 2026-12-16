from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from harbor.environments.base import ExecResult
from harbor.llms.chat import Chat
from harbor.models.agent.context import AgentContext
from harbor.models.trajectories import Step
from tenacity import stop_after_attempt, wait_none

from boxbox.terminus_boxbox.terminus import review
from boxbox.terminus_boxbox.terminus.boxbox import REVIEW_TRAJECTORY_NAME, TerminusBoxBox
from perfrace.run.services.gateway import create_server
from perfrace.run.services.session_identity import gateway_api_key


@pytest.fixture
def gateway(tmp_path):
    server, state = create_server(
        host="127.0.0.1", port=0, upstream_base_url="http://unused.invalid/v1",
        upstream_api_key=None, log_dir=tmp_path / "gateway",
    )
    thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01))
    thread.start()
    try:
        yield state, f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize("response_id", ["resp-decision", None])
def test_raw_trajectory_preserves_large_evidence_and_response_id(tmp_path, response_id):
    runtime = TerminusBoxBox(logs_dir=tmp_path / "task", model_name="openai/test")
    output = "begin\n" + "large observation\n" * 4_000 + "final evidence"
    step = Step(
        step_id=1, source="agent", message="inspect the result",
        tool_calls=[{
            "tool_call_id": "call-fixture", "function_name": "execute_commands",
            "arguments": {"commands": [{"keystrokes": "cat result.txt"}]},
        }],
        observation={"results": [{"source_call_id": "call-fixture", "content": output}]},
        extra={
            "terminal_state": "terminal-states/before-action.json",
            **({"response_id": response_id} if response_id else {}),
        },
    )
    runtime._trajectory_steps = [step]
    runtime._append_review_trajectory(AgentContext())
    path = runtime.logs_dir / REVIEW_TRAJECTORY_NAME
    path.chmod(0o600)
    before = path.read_bytes()
    reviewer = TerminusBoxBox(
        logs_dir=runtime.logs_dir / "transitions/0001/review", model_name="openai/test",
    )
    environment = SimpleNamespace(exec=AsyncMock(return_value=ExecResult(return_code=0)))
    asyncio.run(review.prepare_artifacts(runtime, reviewer, environment, feedback_enabled=False))

    with path.open() as stream:
        record = next(record for record in map(json.loads, stream) if record["kind"] == "step")
    assert len(before) > 24_000
    assert path.read_bytes() == before
    assert path.stat().st_mode & 0o777 == 0o644
    assert record["step"] == step.model_dump(exclude_none=True, mode="json")
    assert record["step"]["observation"]["results"][0]["content"] == output
    assert (record["step"].get("extra") or {}).get("response_id") == response_id
    assert record["step"]["extra"]["terminal_state"] == "terminal-states/before-action.json"
    assert "calls" not in record["step"]
    assert "request_body" not in record["step"] and "response_body" not in record["step"]

    reviewer.configure_review_phase(policy="Inspect the original interaction.")
    chat = Chat(reviewer._llm)
    # A restored journal may contain later records. This review sees its entry boundary.
    with path.open("a") as stream:
        stream.write(json.dumps({**record, "sequence": 3}) + "\n")
    calls = [{
        "id": f"read-{index}", "type": "function",
        "function": {"name": "read_trajectory", "arguments": json.dumps(arguments)},
    } for index, arguments in enumerate([
        {"start": 1, "end": 2},
        {"start": 3, "end": 3},
        {"start": 1, "end": 1},
    ])]
    chat._messages.append({"role": "assistant", "content": None, "tool_calls": calls})
    results = []
    asyncio.run(reviewer._execute_tool_batch(calls, chat, "Inspect evidence.", results))
    assert reviewer._session is None  # Reading evidence requires no terminal.
    assert results[0].content == before.decode()
    assert results[1].content.startswith("ERROR:")
    assert "through sequence 2" in results[1].content
    assert json.loads(results[2].content) == record
    for call, result, message in zip(calls, results, chat.messages[1:], strict=True):
        assert result.source_call_id == call["id"]
        assert message == {
            "role": "tool", "tool_call_id": call["id"], "content": result.content,
        }


@pytest.mark.parametrize("arguments", [
    {}, {"start": 1}, {"start": 0, "end": 1}, {"start": 2, "end": 1},
    {"start": True, "end": 1}, {"start": "1", "end": 1},
    {"start": 1, "end": 1.5}, {"start": 1, "end": 1, "path": "/other/file"},
])
def test_trajectory_tool_rejects_invalid_ranges_without_interrupting_review(tmp_path, arguments):
    reviewer = TerminusBoxBox(logs_dir=tmp_path / "review", model_name="openai/test")
    reviewer.configure_review_phase(policy="Inspect evidence.")
    reviewer._task_trajectory = (tmp_path / "trajectory.jsonl", 2)
    call = {
        "id": "read-invalid", "type": "function",
        "function": {"name": "read_trajectory", "arguments": json.dumps(arguments)},
    }
    chat = Chat(reviewer._llm)
    results = []
    asyncio.run(reviewer._execute_tool_batch([call], chat, "Inspect evidence.", results))
    assert len(results) == 1
    assert results[0].content.startswith("ERROR: Cannot read trajectory:")
    assert chat.messages[-1]["tool_call_id"] == "read-invalid"


@pytest.mark.parametrize("contents", [None, "not json\n", '{}\n', '{"sequence": 2}\n'])
def test_trajectory_tool_reports_missing_or_unreadable_evidence(tmp_path, contents):
    reviewer = TerminusBoxBox(logs_dir=tmp_path / "review", model_name="openai/test")
    reviewer.configure_review_phase(policy="Inspect evidence.")
    path = tmp_path / "trajectory.jsonl"
    if contents is not None:
        path.write_text(contents)
    reviewer._task_trajectory = (path, 2)
    handoff, feedback, observation = reviewer._parse_extra_tool(
        "read_trajectory", {"start": 1, "end": 2},
    )
    assert handoff is None and observation is None
    assert feedback.startswith("ERROR: Cannot read trajectory:")


@pytest.mark.parametrize("directory_mode", [0o700, 0o750, 0o755])
def test_review_evidence_path_is_traversable_without_exposing_private_files(
    tmp_path, directory_mode,
):
    runtime = TerminusBoxBox(logs_dir=tmp_path / "agent", model_name="openai/test")
    reviewer = TerminusBoxBox(
        logs_dir=runtime.logs_dir / "transitions/0001/review", model_name="openai/test",
    )
    reviewer.logs_dir.mkdir(parents=True)
    directories = [reviewer.logs_dir, reviewer.logs_dir.parent, reviewer.logs_dir.parent.parent]
    for directory in directories:
        directory.chmod(directory_mode)
    evidence = reviewer.logs_dir / "trajectory.json"
    evidence.write_text('{"steps": []}')
    evidence.chmod(0o644)
    private = reviewer.logs_dir.parent / "private.json"
    private.write_text("private state")
    private.chmod(0o600)
    sibling = reviewer.logs_dir.parent / "capture"
    sibling.mkdir(mode=0o700)
    environment = SimpleNamespace(exec=AsyncMock(return_value=ExecResult(return_code=0)))

    asyncio.run(review.prepare_artifacts(runtime, reviewer, environment, feedback_enabled=False))

    assert all(directory.stat().st_mode & 0o777 == directory_mode | 0o111
               for directory in directories)
    assert evidence.read_text() == '{"steps": []}'
    assert evidence.stat().st_mode & 0o777 == 0o644
    assert private.stat().st_mode & 0o777 == 0o600
    assert sibling.stat().st_mode & 0o777 == 0o700


@pytest.mark.parametrize("answer_kind", ["text", "tool"])
@pytest.mark.parametrize("exhausted", [False, True])
@pytest.mark.parametrize("protocol", ["chat/completions", "responses"])
def test_real_sdk_response_ids_identify_the_decision_call(
    tmp_path, gateway, monkeypatch, answer_kind, exhausted, protocol,
):
    import litellm
    from litellm.exceptions import ServiceUnavailableError

    state, base_url = gateway
    attempts = 0
    response_id = "resp-fixture" if protocol == "responses" else "chatcmpl-fixture"
    monkeypatch.setattr(litellm, "route_all_chat_openai_to_responses", protocol == "responses")

    def forward(**kwargs):
        nonlocal attempts
        attempts += 1
        assert kwargs["suffix"] == f"v1/{protocol}"
        if attempts == 1 or exhausted:
            return 503, {}, b'{"error":{"message":"fixture unavailable","type":"server_error"}}'
        if protocol == "chat/completions":
            message = {"role": "assistant", "content": "Decision."}
            if answer_kind == "tool":
                message["tool_calls"] = [{
                    "id": "call-fixture", "type": "function",
                    "function": {"name": "finish", "arguments": "{}"},
                }]
            return 200, {}, json.dumps({
                "id": response_id, "object": "chat.completion", "created": 1,
                "model": "gpt-5.5",
                "choices": [{"index": 0, "finish_reason": "tool_calls" if answer_kind == "tool" else "stop",
                             "message": message}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            }).encode()
        output = [{"type": "function_call", "id": "fc-fixture", "call_id": "call-fixture",
                   "name": "finish", "arguments": "{}", "status": "completed"}]
        if answer_kind == "text":
            output = [{"type": "message", "id": "msg-fixture", "role": "assistant", "status": "completed",
                       "content": [{"type": "output_text", "text": "Decision.", "annotations": []}]}]
        return 200, {}, json.dumps({
            "id": response_id, "object": "response", "created_at": 1,
            "status": "completed", "model": "gpt-5.5", "output": output,
            "usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
        }).encode()

    monkeypatch.setattr("perfrace.run.services.gateway._forward_json", forward)
    runtime = TerminusBoxBox(
        logs_dir=tmp_path / "task", model_name="openai/gpt-5.5",
        api_base=base_url + "/v1",
        use_responses_api=True, max_turns=1, record_terminal_session=False,
        llm_kwargs={
            "api_key": gateway_api_key("task", "gpt-5.5", secret=state.secret),
            "num_retries": 0,
        },
    )
    runtime.logs_dir.mkdir(parents=True)
    runtime._call_llm_with_tools = MethodType(
        runtime._call_llm_with_tools.retry_with(stop=stop_after_attempt(2), wait=wait_none()),
        runtime,
    )
    runtime._enable_summarize = False
    runtime._session = SimpleNamespace(
        is_session_alive=AsyncMock(return_value=True),
        get_incremental_output=AsyncMock(return_value="fixture terminal"),
        send_keys=AsyncMock(),
    )
    if exhausted:
        with pytest.raises(ServiceUnavailableError):
            asyncio.run(runtime.run_until_trap("Finish this fixture.", object(), AgentContext()))
    else:
        asyncio.run(runtime.run_until_trap("Finish this fixture.", object(), AgentContext()))

    calls = [json.loads(line) for line in Path(state.summary("task")["log_path"]).read_text().splitlines()]
    assert attempts == len(calls) == 2
    assert len({c["call_id"] for c in calls}) == 2
    assert calls[0]["status"] == "failure" and calls[0]["response_id"] is None
    assert calls[1]["status"] == ("failure" if exhausted else "success")
    steps = [s for s in runtime._trajectory_steps if s.source == "agent"]
    assert len(steps) == (0 if exhausted else 1)
    if not exhausted:
        assert steps[0].extra["response_id"] == response_id == calls[1]["response_id"]
        saved_steps = json.loads((runtime.logs_dir / "trajectory.json").read_text())["steps"]
        assert next(s for s in saved_steps if s["source"] == "agent")["extra"]["response_id"] == response_id

    reviewer = TerminusBoxBox(
        logs_dir=runtime.logs_dir / "transitions/0001/review", model_name="openai/test",
    )
    environment = SimpleNamespace(exec=AsyncMock(return_value=ExecResult(return_code=0)))
    asyncio.run(review.prepare_artifacts(runtime, reviewer, environment, feedback_enabled=False))
    reviewer.configure_review_phase(policy="Inspect this fixture.")
    with (runtime.logs_dir / REVIEW_TRAJECTORY_NAME).open() as stream:
        steps = [record["step"] for record in map(json.loads, stream) if record["kind"] == "step"]
    if exhausted:
        assert all(not (step.get("extra") or {}).get("response_id") for step in steps)
    else:
        agent_step = next(s for s in steps if s["source"] == "agent")
        assert agent_step["extra"]["response_id"] == response_id
        assert not (steps[0].get("extra") or {}).get("response_id")
        # Match the raw trajectory to the model-call file without a query tool.
        matched = [c for c in calls if c["response_id"] == agent_step["extra"]["response_id"]]
        assert matched == [calls[1]]
