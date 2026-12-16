"""Ordinary runtime behavior, without any benchmark or review mechanism."""

import asyncio
import base64
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from harbor.environments.base import ExecResult
from harbor.llms.chat import Chat
from harbor.models.agent.context import AgentContext

from boxbox.terminus_boxbox.terminus import Terminus
from boxbox.terminus_boxbox.terminus.agent import ToolCallResponse


def call(call_id, name, arguments=None):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments or {})},
    }


def runtime(tmp_path):
    agent = Terminus(
        logs_dir=tmp_path,
        model_name="openai/test",
        completion_name="handoff",
        max_turns=3,
        record_terminal_session=False,
    )
    agent._enable_summarize = False
    agent._session = SimpleNamespace(
        is_session_alive=AsyncMock(return_value=True),
        get_incremental_output=AsyncMock(return_value="same shell"),
        send_keys=AsyncMock(),
        export_state=AsyncMock(return_value={
            "history_and_screen": "before action", "previous_buffer": "already read",
            "metadata": {"history_limit": "2000"}, "errors": {},
        }),
    )
    agent._execute_commands = AsyncMock(return_value=(False, "command evidence"))
    return agent


async def test_environment_follows_session_setup_and_transfer(tmp_path, monkeypatch):
    from boxbox.terminus_boxbox.terminus.tmux_session import TmuxSession

    monkeypatch.setattr(TmuxSession, "start", AsyncMock())
    environment = SimpleNamespace(default_user="task-user")
    original = Terminus(logs_dir=tmp_path / "original", model_name="openai/test",
                        record_terminal_session=False)
    candidate = Terminus(logs_dir=tmp_path / "candidate", model_name="openai/test",
                         record_terminal_session=False)
    for agent in (original, candidate):
        with pytest.raises(RuntimeError, match="no target session"):
            _ = agent.environment

    await original.setup(environment)
    assert original.environment is environment
    session = original.release_session()
    with pytest.raises(RuntimeError, match="no target session"):
        _ = original.environment
    candidate.attach_session(session)
    assert candidate.environment is environment


@pytest.mark.parametrize("missing", [False, True])
async def test_image_dispatch_reads_target_environment_not_local_file(tmp_path, monkeypatch, missing):
    agent = runtime(tmp_path)
    path = tmp_path / "fixture.png"
    path.write_bytes(b"LOCAL")
    task_bytes = base64.b64encode(b"TASK").decode()
    agent._session.environment = SimpleNamespace(exec=AsyncMock(return_value=ExecResult(
        return_code=1 if missing else 0,
        stdout="" if missing else task_bytes,
        stderr="missing in task environment" if missing else "",
    )))
    monkeypatch.setattr(agent._llm, "get_model_output_limit", lambda: 100)
    image_call = AsyncMock(return_value={
        "choices": [{"message": {"content": "image evidence"}}],
    })
    monkeypatch.setattr(agent, "_call_llm_for_image", image_call)
    calls = [call("image", "image_read", {
        "file_path": str(path), "image_read_instruction": "Inspect this image.",
    })]
    chat = Chat(agent._llm)
    chat._messages.append({"role": "assistant", "tool_calls": calls})
    observations = []
    await agent._execute_tool_batch(calls, chat, "", observations)

    agent.environment.exec.assert_awaited_once()
    if missing:
        image_call.assert_not_awaited()
        assert "missing in task environment" in observations[0].content
    else:
        image_call.assert_awaited_once()
        content = image_call.await_args.kwargs["messages"][0]["content"]
        image = next(item for item in content if item["type"] == "image_url")
        assert image["image_url"]["url"] == f"data:image/png;base64,{task_bytes}"
        assert observations[0].content.endswith("image evidence")
    assert chat.messages[-1]["content"] == observations[0].content


def test_each_step_links_its_pre_action_terminal_across_runs(tmp_path):
    agent = runtime(tmp_path)
    saved_state = agent._session.export_state.return_value
    agent._call_llm_with_tools = AsyncMock(side_effect=[
        ToolCallResponse(content="", response_id=f"resp-{i}", tool_calls=[
            call(f"work-{i}", "execute_commands", {"commands": [{"keystrokes": "work\n"}]}),
            call(f"done-{i}", "handoff"),
        ]) for i in range(2)
    ])

    async def execute(*args):
        # The file must exist before tool execution changes the live terminal.
        files = list((tmp_path / "terminal-states").glob("*.json"))
        assert any(json.loads(path.read_text()) == saved_state for path in files)
        saved_state["history_and_screen"] += "\naction output"
        return False, "action output"

    agent._execute_commands.side_effect = execute
    references = []
    for i in range(2):
        before = json.loads(json.dumps(saved_state))
        asyncio.run(agent.run("continue", object(), AgentContext()))
        trajectory = json.loads((tmp_path / "trajectory.json").read_text())
        step = next(s for s in trajectory["steps"] if s["source"] == "agent")
        assert step["extra"]["response_id"] == f"resp-{i}"
        path = tmp_path / step["extra"]["terminal_state"]
        assert json.loads(path.read_text()) == before
        assert path.stat().st_mode & 0o777 == 0o644
        assert path.parent.stat().st_mode & 0o777 == 0o755
        references.append((path, path.read_bytes()))
    assert references[0][0] != references[1][0]
    assert all(path.read_bytes() == data for path, data in references)
    assert saved_state["previous_buffer"] == "already read"


@pytest.mark.parametrize("failure", ["export", "write", "serialize"])
def test_terminal_capture_failure_is_recorded_without_blocking_actions(tmp_path, failure):
    agent = runtime(tmp_path)
    if failure == "export":
        agent._session.export_state.side_effect = RuntimeError("cannot inspect pane")
    elif failure == "write":
        (tmp_path / "terminal-states").write_text("not a directory")
    else:
        agent._session.export_state.return_value = {"invalid": object()}
    agent._call_llm_with_tools = AsyncMock(return_value=ToolCallResponse(
        content="", tool_calls=[
            call("work", "execute_commands", {"commands": [{"keystrokes": "work\n"}]}),
            call("done", "handoff"),
        ],
    ))
    context = AgentContext()
    asyncio.run(agent.run("task", object(), context))
    assert context.metadata["completion_tool"] == "handoff"
    agent._execute_commands.assert_awaited_once()
    step = next(s for s in agent._trajectory_steps if s.source == "agent")
    assert "terminal_state" not in step.extra
    assert step.extra["terminal_state_error"]["type"]


def test_cancelling_terminal_capture_does_not_dispatch_actions(tmp_path):
    agent = runtime(tmp_path)
    agent._session.export_state.side_effect = asyncio.CancelledError()
    agent._call_llm_with_tools = AsyncMock(return_value=ToolCallResponse(
        content="", tool_calls=[call("work", "execute_commands")],
    ))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(agent.run("task", object(), AgentContext()))
    agent._execute_commands.assert_not_awaited()


@pytest.mark.parametrize("text", ["Current investigation summary.", ""])
def test_text_is_nudged_until_handoff_and_next_turn_reuses_chat_and_shell(tmp_path, text):
    agent = runtime(tmp_path)
    session = agent._session
    agent._save_raw_content_in_trajectory = False
    agent._call_llm_with_tools = AsyncMock(
        side_effect=[
            ToolCallResponse(content=text, tool_calls=[], response_id="resp-text"),
            ToolCallResponse(content="", tool_calls=[call("external", "handoff")], response_id="resp-tools"),
            ToolCallResponse(content="", tool_calls=[call("next", "handoff")], response_id="resp-next"),
        ]
    )

    context = AgentContext(metadata={"completion_tool": "stale"})
    assert asyncio.run(agent.run("original task", object(), context)) is None
    assert context.metadata["completion_tool"] == "handoff"
    assert context.metadata["n_episodes"] == 2
    assert agent._call_llm_with_tools.await_count == 2
    second_request = agent._call_llm_with_tools.await_args_list[1].args[0]
    assert any(
        message["role"] == "user" and "no tool calls" in message.get("content", "")
        for message in second_request
    )
    assert agent._trajectory_steps[-2].message == text
    assert agent._trajectory_steps[-2].observation.results
    assert [step.extra["response_id"] for step in agent._trajectory_steps if step.source == "agent"] == [
        "resp-text", "resp-tools",
    ]

    assert asyncio.run(agent.run("caller input", object(), context)) is None
    assert context.metadata["completion_tool"] == "handoff"
    assert agent._session is session
    messages = agent._pending_chat_state["messages"]
    assert any(
        message.get("content") == text and message["role"] == "assistant" for message in messages
    )
    assert "caller input" in next(
        message["content"] for message in reversed(messages) if message["role"] == "user"
    )
    assert messages[-1]["tool_call_id"] == "next"
    assert agent._trajectory_steps[-1].extra["response_id"] == "resp-next"


@pytest.mark.parametrize("failure", [RuntimeError("private error details"), asyncio.CancelledError()])
def test_failed_model_request_does_not_create_a_decision_step(tmp_path, failure):
    agent = runtime(tmp_path)
    agent._call_llm_with_tools = AsyncMock(side_effect=failure)
    with pytest.raises(type(failure)):
        asyncio.run(agent.run("inspect", object(), AgentContext()))
    assert not any(step.source == "agent" for step in agent._trajectory_steps)


def test_auxiliary_image_response_does_not_replace_the_decision_response_id(tmp_path, monkeypatch):
    agent = runtime(tmp_path)
    agent._session.environment = SimpleNamespace(
        exec=AsyncMock(return_value=ExecResult(return_code=0, stdout="AA==")),
    )
    monkeypatch.setattr(agent._llm, "get_model_output_limit", lambda: 100)
    image_call = AsyncMock(return_value={
        "id": "resp-image",
        "choices": [{"message": {"content": "image evidence"}}],
        "usage": {"prompt_tokens": 4, "completion_tokens": 1},
    })
    monkeypatch.setattr("boxbox.terminus_boxbox.terminus.agent.litellm.acompletion", image_call)
    agent._call_llm_with_tools = AsyncMock(side_effect=[
        ToolCallResponse(content="", tool_calls=[call("image", "image_read", {
            "file_path": "/fixture.png", "image_read_instruction": "Inspect this image.",
        })], response_id="resp-decision"),
        ToolCallResponse(content="", tool_calls=[call("done", "handoff")], response_id="resp-done"),
    ])
    asyncio.run(agent.run("Inspect and finish.", object(), AgentContext()))
    steps = [s for s in agent._trajectory_steps if s.source == "agent"]
    image_call.assert_awaited_once()
    assert [step.extra["response_id"] for step in steps] == ["resp-decision", "resp-done"]


def test_handoff_seals_and_executes_the_entire_native_batch(tmp_path):
    agent = runtime(tmp_path)
    agent._call_llm_with_tools = AsyncMock(
        return_value=ToolCallResponse(
            content="",
            tool_calls=[
                call("before", "execute_commands", {"commands": [{"keystrokes": "before\n"}]}),
                call("external", "handoff"),
                call("after", "execute_commands", {"commands": [{"keystrokes": "after\n"}]}),
            ],
        )
    )

    context = AgentContext()
    assert asyncio.run(agent.run("task", object(), context)) is None
    assert context.metadata["completion_tool"] == "handoff"

    assert [
        invocation.args[0][0].keystrokes for invocation in agent._execute_commands.await_args_list
    ] == ["before\n", "after\n"]
    assert [
        message["tool_call_id"]
        for message in agent._pending_chat_state["messages"]
        if message["role"] == "tool"
    ] == ["before", "external", "after"]


def test_completion_tool_can_be_disabled_without_disabling_ordinary_execution(tmp_path):
    agent = runtime(tmp_path)
    agent.configure_completion(None)
    agent._call_llm_with_tools = AsyncMock(
        side_effect=[
            ToolCallResponse(
                content="",
                tool_calls=[
                    call("cleanup", "execute_commands", {"commands": [{"keystrokes": "tidy\n"}]})
                ],
            ),
            ToolCallResponse(content="Ready for the caller.", tool_calls=[]),
        ]
    )

    context = AgentContext()
    assert asyncio.run(agent.run("finish work", object(), context)) is None
    assert context.metadata["completion_tool"] is None
    names = {tool["function"]["name"] for tool in agent._get_tool_definitions()}
    assert names == {"execute_commands", "image_read"}
    agent._execute_commands.assert_awaited_once()


@pytest.mark.parametrize("error", [RuntimeError("tool failed"), asyncio.CancelledError()])
def test_failed_batch_clears_completion_and_preserves_state_for_recovery(tmp_path, error):
    agent = runtime(tmp_path)
    session = agent._session
    agent._call_llm_with_tools = AsyncMock(
        side_effect=[
            ToolCallResponse(content="", tool_calls=[call("previous", "handoff")]),
            ToolCallResponse(
                content="",
                tool_calls=[
                    call("end", "handoff"),
                    call("partial", "execute_commands", {"commands": [{"keystrokes": "work\n"}]}),
                    call("unstarted", "execute_commands"),
                ],
            ),
            ToolCallResponse(content="Inspect the partial workspace.", tool_calls=[]),
            ToolCallResponse(content="", tool_calls=[call("recovered", "handoff")]),
        ]
    )
    context = AgentContext()

    async def scenario():
        await agent.run("first segment", object(), context)
        assert context.metadata["completion_tool"] == "handoff"

        agent._execute_commands.side_effect = error
        with pytest.raises(type(error)):
            await agent.run("continue", object(), context)
        failed_step = agent._trajectory_steps[-1]
        assert (tmp_path / failed_step.extra["terminal_state"]).is_file()
        assert context.metadata["completion_tool"] is None
        messages = agent._pending_chat_state["messages"]
        results = {
            message["tool_call_id"]: message["content"]
            for message in messages
            if message["role"] == "tool"
        }
        assert "INTERRUPTED" in results["partial"]
        assert "NOT EXECUTED" in results["unstarted"]
        if isinstance(error, asyncio.CancelledError):
            session.send_keys.assert_awaited_once_with(
                "C-c", block=False, min_timeout_sec=0.0
            )

        await agent.run("recover", object(), context)
        assert context.metadata["completion_tool"] == "handoff"
        assert agent._session is session
        agent._execute_commands.assert_awaited_once()

    asyncio.run(scenario())
