from __future__ import annotations

import asyncio
import copy
import json
import os
import shlex
import shutil
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from harbor.agents.terminus_2.terminus_2 import Command
from harbor.llms.chat import Chat

from boxbox.terminus_boxbox.kernel import Kernel, Trap
from boxbox.terminus_boxbox.terminus import Terminus, review
from boxbox.terminus_boxbox.terminus.agent import ToolCallResponse
from boxbox.terminus_boxbox.terminus.boxbox import TerminusBoxBox
from boxbox.terminus_boxbox.terminus.tmux_session import TmuxSession
from boxbox.terminus_boxbox.terminus.validation import (
    LocalAgent,
    LocalEnvironment,
    runtime_kwargs,
)
from perfrace.run.services.gateway import create_server
from perfrace.run.services.session_identity import gateway_api_key


@pytest.mark.asyncio
@pytest.mark.skipif(shutil.which("tmux") is None, reason="real terminal check requires tmux")
async def test_review_can_manage_private_task_files(tmp_path, monkeypatch):
    async with LocalEnvironment(tmp_path / "environment") as environment:
        logs = environment.trial_paths.agent_dir
        monkeypatch.setattr(review, "EnvironmentPaths", SimpleNamespace(agent_dir=logs))
        task = TerminusBoxBox(logs_dir=logs, model_name="openai/test")
        task.set_task_instruction("optimize the task")
        scratch = tmp_path / "task-experiment"
        scratch.mkdir(mode=0o700)
        artifact = scratch / "output"
        artifact.write_text("task result")
        artifact.chmod(0o600)
        workspace_file = tmp_path / "task-source"
        workspace_file.write_text("before review")
        workspace_file.chmod(0o600)
        reviewer = TerminusBoxBox(logs_dir=tmp_path / "review", model_name="openai/test")
        await review.prepare_reviewer(task, reviewer, environment, sequence=1)
        try:
            command = (
                f"cat {shlex.quote(str(artifact))} && "
                f"rm -r {shlex.quote(str(scratch))} && "
                f"printf 'updated by review' > {shlex.quote(str(workspace_file))}\n"
            )
            _, output = await reviewer._execute_commands(
                [Command(keystrokes=command, duration_sec=1)], reviewer._session,
            )
            assert "task result" in output
            assert not scratch.exists()
            assert workspace_file.read_text() == "updated by review"
            observed = await environment.exec(f"cat {shlex.quote(str(workspace_file))}")
            assert observed.stdout == "updated by review"
        finally:
            await reviewer._session.stop()


@pytest.mark.asyncio
async def test_local_execution_and_file_transfer(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    (source / "data.txt").write_text("input data")
    (source / "empty").mkdir()
    (source / "link").symlink_to("data.txt")
    async with LocalEnvironment(tmp_path / "experiment") as env:
        await env.upload_dir(source, "fixture")
        await env.upload_file(source / "data.txt", "copy.txt")
        with env.scoped_exec_env({"CHECK": "overlay"}):
            result = await env.exec(
                'pwd; printf "%s" "$CHECK"; printf error >&2; exit 7',
                cwd=str(Path(env.task_env_config.workdir) / "fixture"),
                env={"CHECK": "per-call"},
            )
        assert result.return_code == 7 and result.stderr == "error"
        assert result.stdout == f"{env.task_env_config.workdir}/fixture\noverlay"
        await env.download_dir("fixture", tmp_path / "output")
        await env.download_file("copy.txt", tmp_path / "download.txt")
        await env.download_file("copy.txt", Path(env.task_env_config.workdir) / "copy.txt")
        assert (tmp_path / "output/link").is_symlink()
        assert (tmp_path / "output/empty").is_dir()
        assert (tmp_path / "download.txt").read_text() == "input data"
        with pytest.raises(PermissionError):
            await env.exec("touch forbidden", user=os.geteuid() + 1)
        assert not (Path(env.task_env_config.workdir) / "forbidden").exists()
    assert (Path(env.task_env_config.workdir) / "copy.txt").is_file()
    with pytest.raises(RuntimeError, match="Start LocalEnvironment"):
        await env.exec("true")


@pytest.mark.asyncio
async def test_background_work_survives_exec_and_stops_with_environment(tmp_path):
    async with LocalEnvironment(tmp_path / "experiment") as env:
        result = await env.exec("sleep 60 > child.log 2>&1 & echo $! > child.pid")
        assert result.return_code == 0
        pid = int((Path(env.task_env_config.workdir) / "child.pid").read_text())
        status = Path(f"/proc/{pid}/stat")
        assert status.exists() and status.read_text().split()[2] != "Z"
    async with asyncio.timeout(2):
        while status.exists() and status.read_text().split()[2] != "Z":
            await asyncio.sleep(0.01)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_timeout_and_cancellation_stop_command_children(tmp_path, cancel):
    async with LocalEnvironment(tmp_path / "experiment") as env:
        task = asyncio.create_task(env.exec(
            "sleep 60 & echo $! > child.pid; wait", timeout_sec=None if cancel else 0.3,
        ))
        pid_file = Path(env.task_env_config.workdir) / "child.pid"
        async with asyncio.timeout(2):
            while not pid_file.exists():
                await asyncio.sleep(0.01)
        pid = int(pid_file.read_text())
        if cancel:
            task.cancel()
        with pytest.raises(asyncio.CancelledError if cancel else TimeoutError):
            await task
        async with asyncio.timeout(2):
            while (status := Path(f"/proc/{pid}/stat")).exists():
                if status.read_text().split()[2] == "Z":
                    break
                await asyncio.sleep(0.01)
        assert (await env.exec("printf still-running")).stdout == "still-running"


@pytest.mark.asyncio
@pytest.mark.skipif(shutil.which("tmux") is None, reason="real terminal check requires tmux")
async def test_private_tmux_cleanup_does_not_stop_other_sessions(tmp_path, monkeypatch):
    # Simulate launching a check from an existing review tmux session.
    monkeypatch.setenv("TMUX", "/tmp/unrelated-review-socket,123,0")
    async with LocalEnvironment(tmp_path / "other") as other:
        assert (await other.exec("tmux new-session -d -s same-name 'sleep 60'")).return_code == 0
        socket = None
        with pytest.raises(ValueError, match="experiment failure"):
            async with LocalEnvironment(tmp_path / "check") as env:
                assert (await env.exec("tmux new-session -d -s same-name 'sleep 60'")).return_code == 0
                socket = (await env.exec("tmux display-message -p '#{socket_path}'")).stdout.strip()
                assert Path(socket).is_socket()
                raise ValueError("experiment failure")
        assert not Path(socket).exists()
        assert (await other.exec("tmux has-session -t same-name")).return_code == 0


@pytest.mark.asyncio
@pytest.mark.skipif(shutil.which("tmux") is None, reason="requires real tmux")
async def test_terminal_state_keeps_history_and_reader_without_consuming_output(tmp_path):
    async with LocalEnvironment(tmp_path / "capture") as env:
        # Use a bounded history so the test exercises rollover without large output.
        seeded = await env.exec(
            "tmux -f /dev/null new-session -d -s seed 'sleep 60' \\; set-option -g history-limit 100"
        )
        assert seeded.return_code == 0
        session = TmuxSession(
            session_name="task", environment=env, logging_path=tmp_path / "task.pane",
            local_asciinema_recording_path=None, remote_asciinema_recording_path=None,
            extra_env={"PRIVATE_CONFIG": "not part of the saved terminal configuration"},
        )
        await session.start()

        async def output(start, end):
            await session.send_keys(
                f"for i in $(seq {start} {end}); do printf 'ROW_%04d\\n' \"$i\"; done\n",
                block=False, min_timeout_sec=0,
            )
            async with asyncio.timeout(5):
                while f"ROW_{end:04d}" not in await session.capture_pane(capture_entire=True):
                    await asyncio.sleep(0.01)

        await output(0, 79)
        await session.get_incremental_output()
        previous = session._previous_buffer
        await output(80, 199)
        retained = await session.capture_pane(capture_entire=True)
        assert previous.strip() not in retained

        state = await session.export_state()
        assert state["errors"] == {}
        assert state["previous_buffer"] == previous == session._previous_buffer
        assert state["history_and_screen"] == retained
        assert state["screen"] == await session.capture_pane()
        assert state["metadata"]["history_limit"] == "100"
        assert int(state["metadata"]["history_size"]) > 0
        assert state["metadata"]["pane_width"] == "160"
        assert not state["process_state_saved"]
        assert "PRIVATE_CONFIG" not in json.dumps(state)
        observation = await session.get_incremental_output()
        assert observation == f"Current Terminal Screen:\n{state['screen']}"

        await env.exec("tmux kill-session -t task")
        unavailable = await session.export_state()
        assert unavailable["previous_buffer"] == retained
        assert set(unavailable["errors"]) == {"metadata", "history_and_screen", "screen"}
        assert unavailable["history_and_screen"] is None


def test_runtime_configuration_uses_container_endpoint_and_current_credentials(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_MODEL_CONFIG", json.dumps({
        "model_name": "openai/gpt-5.5", "reasoning_effort": "high", "temperature": 1,
        "use_responses_api": True, "llm_kwargs": {"num_retries": 0},
    }))
    monkeypatch.setenv("LLM_BASE_URL", "http://host.docker.internal:1234/v1")
    monkeypatch.setenv("LLM_API_KEY", "fixture-session-key")
    runtime = Terminus(**runtime_kwargs(tmp_path))
    assert runtime._llm._api_base == "http://host.docker.internal:1234/v1"
    assert runtime._reasoning_effort == "high" and runtime._temperature == 1
    assert runtime._llm._use_responses_api is True
    assert runtime._llm._llm_kwargs["api_key"] == "fixture-session-key"
    assert runtime._llm._llm_kwargs["num_retries"] == 0
    assert runtime.logs_dir == tmp_path


@pytest.mark.asyncio
@pytest.mark.skipif(shutil.which("tmux") is None, reason="requires real tmux")
@pytest.mark.parametrize("geometry", [(160, 40), (80, 12)])
@pytest.mark.parametrize("resume", ["conversation", "terminal", "both"])
async def test_local_agent_selectively_resumes_and_runs_independent_actions(
    tmp_path, local_model_config, geometry, resume,
):
    async with LocalEnvironment(tmp_path / "source") as environment:
        await environment.exec(
            "tmux -f /dev/null new-session -d -s seed 'sleep 60' \\; set-option -g history-limit 100"
        )
        source = LocalAgent(environment, enable_summarize=False)
        kernel = Kernel(
            runtime_class=TerminusBoxBox, logs=source.logs_dir,
            constructor=runtime_kwargs(source.logs_dir) | {
                "enable_summarize": False,
                "tmux_pane_width": geometry[0], "tmux_pane_height": geometry[1],
            },
        )
        kernel.bind(commit="a" * 40)
        source.runtime = kernel.active_runtime
        async with source:
            source.runtime.set_task_instruction("original task")
            source.runtime._pending_chat_state = {
                "schema_version": 1,
                "messages": [
                    {"role": "system", "content": source.runtime.system_prompt()},
                    {"role": "user", "content": "saved task context"},
                ],
            }
            source.runtime._marker_seq = 7
            for start, end in ((0, 79), (80, 199)):
                await source.session.send_keys(
                    f"for i in $(seq {start} {end}); do printf 'ROW_%04d\\n' \"$i\"; done\n",
                    min_timeout_sec=0,
                )
                async with asyncio.timeout(5):
                    while f"ROW_{end:04d}" not in await source.session.capture_pane(True):
                        await asyncio.sleep(.01)
                if start == 0:
                    await source.session.get_incremental_output()
            trap = await kernel._enter(Trap(cause="submit"), environment)
            path = source.logs_dir / trap.state
            saved_bytes = path.read_bytes()
            saved = json.loads(saved_bytes)["runtime"]
            terminal = saved["components"]["terminal"]
            assert terminal["previous_buffer"].strip() not in terminal["history_and_screen"]

            for name in ("baseline", "candidate"):
                async with LocalEnvironment(tmp_path / name) as env:
                    async with LocalAgent(env, enable_summarize=False, max_turns=2) as agent:
                        if resume in ("conversation", "both"):
                            agent.runtime.import_target_state({
                                "target": saved["target"], "task": saved["task"],
                            })
                            assert agent.runtime.task_instruction == "original task"
                        if resume in ("terminal", "both"):
                            # Select the relevant fields and vary a condition;
                            # the rest of the capture is not required.
                            await agent.session.import_state({
                                "history_and_screen": terminal["history_and_screen"],
                                "previous_buffer": terminal["previous_buffer"],
                                "metadata": {"history_limit": "300"},
                            })
                            restored = await agent.session.export_state()
                            assert "ROW_0199" in restored["history_and_screen"]
                            assert restored["previous_buffer"] == terminal["previous_buffer"]
                            assert restored["metadata"]["history_limit"] == "300"
                            assert restored["metadata"]["pane_current_path"] == env.task_env_config.workdir
                        else:
                            assert "ROW_0199" not in await agent.session.capture_pane(True)
                        requests = []
                        output = Path(env.task_env_config.workdir) / "result.txt"

                        async def scripted(messages, requests=requests, output=output):
                            requests.append(copy.deepcopy(messages))
                            action = "execute_commands" if len(requests) == 1 else "finish"
                            arguments = {"commands": [{
                                "keystrokes": f"printf 'restored-%s\\n' action > {shlex.quote(str(output))}; cat {shlex.quote(str(output))}",
                                "duration": 1,
                            }]} if len(requests) == 1 else {}
                            return ToolCallResponse(content="", tool_calls=[{
                                "id": f"local-{len(requests)}", "type": "function",
                                "function": {"name": action, "arguments": json.dumps(arguments)},
                            }])

                        agent.runtime._call_llm_with_tools = scripted
                        await agent.run("Check this action using the restored state.")
                        assert any(m.get("content") == "saved task context" for m in requests[0]) == (resume in ("conversation", "both"))
                        assert any(m.get("role") == "tool" and "restored-action" in m.get("content", "") for m in requests[1])
                        assert output.read_text() == "restored-action\n"
                    assert path.read_bytes() == saved_bytes
                    assert source.session._previous_buffer == terminal["previous_buffer"]
                    assert await source.session.capture_pane(True) == terminal["history_and_screen"]



@pytest.mark.asyncio
@pytest.mark.skipif(shutil.which("tmux") is None, reason="requires real tmux")
async def test_reader_state_can_be_set_without_rebuilding_the_terminal(tmp_path, local_model_config):
    async with LocalEnvironment(tmp_path / "reader") as env, LocalAgent(env) as agent:
        pane = (await agent.session.export_state())["metadata"]["pane_id"]
        await agent.session.import_state({"previous_buffer": "selected reader position"})
        after = await agent.session.export_state()
        assert after["metadata"]["pane_id"] == pane
        assert after["previous_buffer"] == "selected reader position"


@pytest.mark.asyncio
@pytest.mark.skipif(shutil.which("tmux") is None, reason="requires real tmux")
async def test_terminal_import_failure_cleans_up_the_local_session(tmp_path, local_model_config):
    async with LocalEnvironment(tmp_path / "failure") as env:
        await env.exec("tmux new-session -d -s unrelated 'sleep 60'")

        async def unavailable(*args, **kwargs):
            raise OSError("fixture transfer failure")

        env.upload_file = unavailable
        agent = LocalAgent(env)
        with pytest.raises(OSError, match="fixture transfer failure"):
            async with agent:
                await agent.session.import_state({"history_and_screen": "selected output\n"})
        assert agent.runtime._session is None
        sessions = await env.exec("tmux list-sessions -F '#{session_name}'")
        assert sessions.stdout.strip() == "unrelated"


@pytest.fixture
def local_model_config(monkeypatch):
    monkeypatch.setenv("HARNESS_MODEL_CONFIG", json.dumps({
        "model_name": "openai/gpt-5.5", "reasoning_effort": "high",
    }))
    monkeypatch.setenv("LLM_BASE_URL", "http://unused.invalid/v1")
    monkeypatch.setenv("LLM_API_KEY", "unused-local-test-key")


@pytest.mark.asyncio
@pytest.mark.skipif(shutil.which("tmux") is None, reason="requires real tmux")
async def test_step_terminal_state_replays_the_recorded_action(tmp_path, local_model_config):
    calls = [{
        "id": "source-read", "type": "function",
        "function": {"name": "execute_commands", "arguments": json.dumps({
            "commands": [{
                "keystrokes": "for i in $(seq 1 30); do printf 'SOURCE_%03d\\n' \"$i\"; done",
                "duration": 1,
            }],
        })},
    }]
    async with LocalEnvironment(tmp_path / "original") as env:
        await env.exec(
            "tmux -f /dev/null new-session -d -s seed 'sleep 60' \\; set-option -g history-limit 100"
        )
        async with LocalAgent(env, enable_summarize=False, max_turns=1, tmux_pane_height=12) as agent:
            await agent.session.send_keys("PS1=''; printf 'INITIAL_READ\\n'\n", min_timeout_sec=0)
            async with asyncio.timeout(5):
                while "INITIAL_READ" not in (await agent.session.capture_pane(True)).splitlines():
                    await asyncio.sleep(.01)

            async def scripted(messages):
                # Simulate output arriving during a model call, after the last
                # incremental read but before its chosen action is dispatched.
                await agent.session.send_keys(
                    "for i in $(seq 0 259); do printf 'PRE_%04d\\n' \"$i\"; done\n",
                    min_timeout_sec=0,
                )
                async with asyncio.timeout(5):
                    while "PRE_0259" not in (await agent.session.capture_pane(True)).splitlines():
                        await asyncio.sleep(.01)
                return ToolCallResponse(content="", tool_calls=calls, response_id="resp-read")

            agent.runtime._call_llm_with_tools = scripted
            await agent.run("Read the source.")
            trajectory_file = agent.logs_dir / "0001/trajectory.json"
            trajectory = json.loads(trajectory_file.read_text())
            step = next(s for s in trajectory["steps"] if s["source"] == "agent")
            state_file = trajectory_file.parent / step["extra"]["terminal_state"]
            saved_bytes = state_file.read_bytes()
            saved = json.loads(saved_bytes)
            assert saved["errors"] == {}
            assert saved["metadata"]["history_limit"] == "100"
            assert "PRE_0259" in saved["history_and_screen"].splitlines()
            assert "SOURCE_001" not in saved["history_and_screen"]
            assert saved["previous_buffer"].strip() not in saved["history_and_screen"]
            original_observation = step["observation"]["results"][0]["content"]

            async with (
                LocalEnvironment(tmp_path / "replay") as replay_env,
                LocalAgent(replay_env, enable_summarize=False) as replay,
            ):
                await replay.session.import_state(saved)
                restored = await replay.session.export_state()
                assert restored["previous_buffer"] == saved["previous_buffer"]
                assert restored["metadata"]["history_limit"] == "100"
                # The snapshot is pre-action: dispatch directly without an
                # initial prompt read consuming the restored output cursor.
                chat = Chat(replay.runtime._llm)
                chat._messages.append({"role": "assistant", "tool_calls": calls})
                observations = []
                await replay.runtime._execute_tool_batch(calls, chat, "", observations)
                original_lines = [s for s in original_observation.splitlines() if s.startswith("SOURCE_")]
                replay_lines = [s for s in observations[0].content.splitlines() if s.startswith("SOURCE_")]
                assert original_lines and replay_lines == original_lines
                assert chat.messages[-1]["content"] == observations[0].content
            assert state_file.read_bytes() == saved_bytes


@pytest.mark.asyncio
@pytest.mark.skipif(shutil.which("tmux") is None, reason="requires real tmux")
async def test_local_agent_keeps_conversation_shell_and_each_runs_logs(
    tmp_path, local_model_config,
):
    requests = []
    actions = iter(enumerate([
        ("execute_commands", {"commands": [{
            "keystrokes": "export PROBE=kept; mkdir nested; cd nested; printf 'first-result\\n'",
            "duration": 1,
        }]}),
        ("finish", {}),
        ("execute_commands", {"commands": [{
            "keystrokes": 'printf "%s:%s\\n" "$PROBE" "${PWD##*/}"', "duration": 1,
        }]}),
        ("finish", {}),
        ("finish", {}),
    ], start=1))

    async def scripted(messages):
        requests.append(copy.deepcopy(messages))
        index, (name, arguments) = next(actions)
        return ToolCallResponse(content=None, tool_calls=[{
            "id": f"local-{index}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }])

    async with asyncio.timeout(20), LocalEnvironment(tmp_path / "check") as env:
        agent = LocalAgent(env, enable_summarize=False, max_turns=2)
        with pytest.raises(RuntimeError, match="Start LocalAgent"):
            _ = agent.session
        async with agent:
            agent.runtime._call_llm_with_tools = scripted
            first = await agent.run("First instruction.")
            first_log = agent.logs_dir / "0001/trajectory.json"
            first_bytes = first_log.read_bytes()
            session = agent.session
            second = await agent.run("Continue the experiment.")
            assert first is not second
            assert first.metadata["completion_tool"] == second.metadata["completion_tool"] == "finish"
            assert first_log.read_bytes() == first_bytes
            assert (agent.logs_dir / "0002/trajectory.json").is_file()
            assert agent.session is session
            assert any(m.get("tool_call_id") == "local-1" for m in requests[2])
            assert any(
                m.get("role") == "tool" and "kept:nested" in m.get("content", "")
                for m in requests[3]
            )
            state = agent.runtime.export_target_state()
            assert state["task"] == "First instruction."
        assert not await session.is_session_alive()
        with pytest.raises(RuntimeError, match="Start LocalAgent"):
            _ = agent.session
        assert (await env.exec("printf environment-still-usable")).stdout == "environment-still-usable"
        async with LocalAgent(env, enable_summarize=False, max_turns=1) as restored:
            restored.runtime.import_target_state(state)
            restored.runtime._call_llm_with_tools = scripted
            await restored.run("Use the restored conversation.")
            assert restored.runtime.export_target_state()["task"] == "First instruction."
            assert any(m.get("tool_call_id") == "local-3" for m in requests[-1])
            assert restored.logs_dir != agent.logs_dir
        assert first_log.read_bytes() == first_bytes


@pytest.mark.asyncio
@pytest.mark.skipif(shutil.which("tmux") is None, reason="requires real tmux")
@pytest.mark.parametrize("failure", ["setup", "run", "cancel"])
async def test_local_agent_cleans_its_session_after_failure(
    tmp_path, monkeypatch, local_model_config, failure,
):
    async with asyncio.timeout(20), LocalEnvironment(tmp_path / "check") as env:
        assert (await env.exec("tmux new-session -d -s unrelated 'sleep 60'")).return_code == 0
        agent = LocalAgent(env, enable_summarize=False, max_turns=1)
        sessions = []
        setup = agent.runtime.setup

        async def setup_and_record(*args, **kwargs):
            await setup(*args, **kwargs)
            sessions.append(agent.runtime._session)
            if failure == "setup":
                raise RuntimeError("setup interrupted")

        async def failed_response(messages):
            if failure == "cancel":
                raise asyncio.CancelledError()
            raise RuntimeError("model request failed")

        monkeypatch.setattr(agent.runtime, "setup", setup_and_record)
        monkeypatch.setattr(agent.runtime, "_call_llm_with_tools", failed_response)
        with pytest.raises(asyncio.CancelledError if failure == "cancel" else RuntimeError):
            async with agent:
                await agent.run("Inspect the failure.")
        assert sessions and not await sessions[0].is_session_alive()
        assert agent.runtime._session is None
        assert (await env.exec("tmux has-session -t unrelated")).return_code == 0
        assert (agent.logs_dir / "terminus_2.pane").exists()
        if failure != "setup":
            assert (agent.logs_dir / "0001/trajectory.json").exists()


@pytest.mark.asyncio
@pytest.mark.skipif(shutil.which("tmux") is None, reason="real terminal check requires tmux")
@pytest.mark.parametrize("responses", [False, True])
@pytest.mark.parametrize("single_turn", [False, True])
async def test_candidate_loop_uses_real_terminal_and_gateway(
    tmp_path, monkeypatch, responses, single_turn,
):
    import litellm

    monkeypatch.setattr(litellm, "route_all_chat_openai_to_responses", responses)
    requests = []

    def forward(**kwargs):
        requests.append(kwargs)
        number = len(requests)
        assert number <= 2
        args = {"commands": [{"keystrokes": "printf probe-output > result.txt; cat result.txt", "duration": 1}]}
        function = {
            "name": "execute_commands" if number == 1 else "finish",
            "arguments": json.dumps(args if number == 1 else {}),
        }
        if responses:
            return 200, {}, json.dumps({
                "id": f"resp-check-{number}", "object": "response", "created_at": 1,
                "model": "gpt-5.5", "status": "completed", "output": [{
                    "type": "function_call", "id": f"fc-check-{number}",
                    "call_id": f"call-check-{number}", "status": "completed", **function,
                }], "usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
            }).encode()
        return 200, {}, json.dumps({
            "id": f"chatcmpl-check-{number}", "object": "chat.completion", "created": 1,
            "model": "gpt-5.5", "choices": [{"index": 0, "finish_reason": "tool_calls",
                "message": {"role": "assistant", "content": None, "tool_calls": [{
                    "id": f"call-check-{number}", "type": "function", "function": function,
                }]},
            }], "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
        }).encode()

    monkeypatch.setattr("perfrace.run.services.gateway._forward_json", forward)
    server, state = create_server(
        host="127.0.0.1", port=0, upstream_base_url="http://unused.invalid/v1",
        upstream_api_key=None, log_dir=tmp_path / "gateway",
    )
    thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01))
    thread.start()
    monkeypatch.setenv("HARNESS_MODEL_CONFIG", json.dumps({
        "model_name": "openai/gpt-5.5", "use_responses_api": responses,
        "llm_kwargs": {"num_retries": 0},
    }))
    monkeypatch.setenv("LLM_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setenv("LLM_API_KEY", gateway_api_key("review", "gpt-5.5", secret=state.secret))
    try:
        async with LocalEnvironment(tmp_path / "check") as env:
            async with LocalAgent(env, max_turns=1 if single_turn else 2, enable_summarize=False) as agent:
                async with asyncio.timeout(20):
                    context = await agent.run("Print probe-output, then finish.")
                    if single_turn:
                        assert len(requests) == 1
                        assert context.metadata["completion_tool"] is None
                        messages = agent.runtime.export_target_state()["target"]["messages"]
                        call = next(m for m in messages if m.get("tool_calls"))
                        assert call["tool_calls"][0]["function"]["name"] == "execute_commands"
                        result = next(m for m in messages if m.get("role") == "tool")
                        assert result["tool_call_id"] == call["tool_calls"][0]["id"]
                        assert "probe-output" in result["content"]
                        assert "probe-output" in await agent.session.capture_pane(capture_entire=True)
                        trajectory = json.loads((agent.logs_dir / "0001/trajectory.json").read_text())
                        step = next(s for s in trajectory["steps"] if s.get("tool_calls"))
                        assert step["tool_calls"][0]["function_name"] == "execute_commands"
                        assert "probe-output" in step["observation"]["results"][0]["content"]
                        context = await agent.run("Continue after inspecting the observation.")
                        assert (agent.logs_dir / "0002/trajectory.json").is_file()
            assert context.metadata["completion_tool"] == "finish"
            assert (Path(env.task_env_config.workdir) / "result.txt").read_text() == "probe-output"
            assert (agent.logs_dir / "terminus_2.pane").is_file()
            assert (agent.logs_dir / "0001/trajectory.json").is_file()
        records = [json.loads(line) for line in Path(state.summary("review")["log_path"]).read_text().splitlines()]
        assert len(records) == 2
        assert {r["session_id"] for r in records} == {"review"}
        assert records[0]["response_id"] == ("resp-check-1" if responses else "chatcmpl-check-1")
        body = records[1]["request_body"]
        if responses:
            outputs = [m for m in body["input"] if m["type"] == "function_call_output"]
            assert any("probe-output" in part["text"] for m in outputs for part in m["output"])
        else:
            assert any(m["role"] == "tool" and "probe-output" in m["content"] for m in body["messages"])
        assert records[0]["bodies_recorded"] is True
        assert state.summary("review")["requests"] == 2
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
