"""Ordinary runtime behavior, without any benchmark or review mechanism."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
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
    )
    agent._execute_commands = AsyncMock(return_value=(False, "command evidence"))
    return agent


@pytest.mark.parametrize("text", ["Current investigation summary.", ""])
def test_text_is_nudged_until_handoff_and_next_turn_reuses_chat_and_shell(tmp_path, text):
    agent = runtime(tmp_path)
    session = agent._session
    agent._save_raw_content_in_trajectory = False
    agent._call_llm_with_tools = AsyncMock(
        side_effect=[
            ToolCallResponse(content=text, tool_calls=[]),
            ToolCallResponse(content="", tool_calls=[call("external", "handoff")]),
            ToolCallResponse(content="", tool_calls=[call("next", "handoff")]),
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
