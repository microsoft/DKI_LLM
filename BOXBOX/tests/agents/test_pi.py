"""Offline contracts; CLI integration runs when PI_TEST_CLI points to Pi 1.2.0."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
from harbor.models.agent.context import AgentContext

from agents.pi.agent import PiAgent, read_segment
from perfrace.run.config import ApiGatewayConfig
from perfrace.run.services.gateway import gateway_api_key, run_gateway


def test_segment_uses_final_messages_and_requires_confirmed_submission(tmp_path):
    message = {
        "role": "assistant",
        "stopReason": "toolUse",
        "usage": {"input": 7, "cacheRead": 3, "output": 2},
    }
    tool = {
        "role": "toolResult",
        "toolName": "submit",
        "toolCallId": "call-1",
        "details": {"perfraceSubmission": "seg"},
    }
    events = [
        {"type": "message_update", "message": message},
        {"type": "message_end", "message": message},
        {"type": "message_end", "message": tool},
        {"type": "agent_settled", "aborted": True},
    ]
    (tmp_path / "events.jsonl").write_text("\n".join(json.dumps(event) for event in events))
    (tmp_path / "submission.json").write_text(
        json.dumps({"segment": "seg", "toolCallIds": ["call-1"]})
    )
    assert read_segment(tmp_path, "seg") == {
        "input": 10,
        "output": 2,
        "cached": 3,
        "submitted": True,
    }
    with pytest.raises(RuntimeError, match="marker"):
        read_segment(tmp_path, "another-segment")


@pytest.mark.parametrize("reason", ["error", "length", "aborted"])
def test_segment_rejects_model_failure_even_when_cli_exits_zero(tmp_path, reason):
    events = [
        {"type": "message_end", "message": {"role": "assistant", "stopReason": reason}},
        {"type": "agent_settled", "aborted": reason == "aborted"},
    ]
    (tmp_path / "events.jsonl").write_text("\n".join(json.dumps(event) for event in events))
    with pytest.raises(RuntimeError, match=reason):
        read_segment(tmp_path, "seg")


class LocalEnvironment:
    """Run the real CLI in a temporary workspace, without Docker or model access."""

    capabilities = SimpleNamespace(mounted=False)

    def __init__(self, cwd, cli):
        self.cwd = cwd
        self.cli = cli
        self.processes = []

    async def exec(self, command, env=None, timeout_sec=None, **kwargs):
        process = await asyncio.create_subprocess_exec(
            "bash",
            "-c",
            command,
            cwd=self.cwd,
            env={**os.environ, "PATH": f"{self.cli.parent}:{os.environ['PATH']}", **(env or {})},
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        self.processes.append(process)
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout_sec)
        return SimpleNamespace(
            return_code=process.returncode, stdout=stdout.decode(), stderr=stderr.decode()
        )

    async def upload_file(self, source, destination):
        Path(destination).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)

    async def download_file(self, source, destination):
        shutil.copyfile(source, destination)


class LocalPi(PiAgent):
    _NODE_ENV = ""

    async def install(self, environment):
        pass


@pytest.fixture
def cli():
    path = os.environ.get("PI_TEST_CLI")
    if not path:
        pytest.skip(
            "Set PI_TEST_CLI to the installed Pi 1.2.0 executable for offline CLI integration"
        )
    return Path(path).absolute()


def tool(index, name, arguments):
    return {
        "type": "function_call",
        "id": f"fc_{index}",
        "call_id": f"call_{index}",
        "name": name,
        "arguments": json.dumps(arguments),
        "status": "completed",
    }


def text(index, value):
    return {
        "type": "message",
        "id": f"msg_{index}",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": value, "annotations": []}],
    }


def sse_response(index, output):
    events = []
    for position, item in enumerate(output):
        events.extend(
            [
                {"type": "response.output_item.added", "output_index": position, "item": item},
                {"type": "response.output_item.done", "output_index": position, "item": item},
            ]
        )
    events.append(
        {
            "type": "response.completed",
            "response": {
                "id": f"resp_{index}",
                "status": "completed",
                "output": output,
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 2,
                    "total_tokens": 12,
                    "input_tokens_details": {"cached_tokens": 3},
                },
            },
        }
    )
    return b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)


@contextmanager
def model_server(outputs):
    requests = []

    class Model(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            index = len(requests)
            requests.append(body)
            if index >= len(outputs) or outputs[index] is None:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error":{"message":"mock failure"}}')
                return
            raw = sse_response(index, outputs[index])
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Model)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def local_agent(tmp_path, settings, cli):
    workspace = tmp_path / "project"
    workspace.mkdir()
    agent = LocalPi(
        logs_dir=tmp_path / "host-logs",
        model_name="mock-model",
        extra_env={
            "LLM_BASE_URL": settings["host_gateway_base_url"] + "/v1",
            "LLM_API_KEY": gateway_api_key(
                "pi-test", "mock-model", secret=settings["gateway_secret"]
            ),
            "LLM_MODEL": "mock-model",
        },
    )
    agent._ROOT = tmp_path / "remote-logs/pi"
    agent._ASSETS = tmp_path / "installed-pi"
    return agent, LocalEnvironment(workspace, cli)


@pytest.mark.parametrize("mixed_batch", [False, True])
@pytest.mark.parametrize("mounted", [False, True])
async def test_real_cli_submits_resumes_finalizes_and_replays_reasoning(
    tmp_path, cli, mixed_batch, mounted
):
    reasoning = {
        "type": "reasoning",
        "id": "rs_test",
        "summary": [{"type": "summary_text", "text": "Inspect first"}],
        "encrypted_content": "opaque-test-reasoning",
    }
    outputs = [
        [
            reasoning,
            tool(1, "read", {"path": "input.txt"}),
            tool(2, "bash", {"command": "printf candidate > candidate.txt"}),
        ],
        [tool(3, "submit", {})]
        + ([tool(4, "bash", {"command": "printf batch > batch.txt"})] if mixed_batch else []),
        [text(5, "Continue optimization.")],
        [text(6, "Final handoff.")],
    ]
    with (
        model_server(outputs) as (base, requests),
        run_gateway(ApiGatewayConfig(base_url=base, log_dir=tmp_path / "usage")) as settings,
    ):
        agent, environment = local_agent(tmp_path, settings, cli)
        if mounted:
            environment.capabilities = SimpleNamespace(mounted=True)
            agent._ROOT = agent.logs_dir / "pi"
        (environment.cwd / "input.txt").write_text("inspection evidence")
        await agent.setup(environment)
        first = AgentContext()
        await asyncio.wait_for(agent.run("Optimize this project", environment, first), timeout=40)
        assert first.metadata["perfrace_verification_requested"] is True
        assert len(requests) == 2, "Submission caused an extra model call"
        if mixed_batch:
            assert (environment.cwd / "batch.txt").read_text() == "batch"
        assert (environment.cwd / "candidate.txt").read_text() == "candidate"
        assert first.n_input_tokens == 20 and first.n_cache_tokens == 6
        session_before = (agent._ROOT / "session.jsonl").read_bytes()

        second = AgentContext()
        await asyncio.wait_for(
            agent.resume("Official result: CORRECT. Continue optimizing.", environment, second),
            timeout=40,
        )
        assert not second.metadata["perfrace_verification_requested"]
        assert second.n_input_tokens == 10 and second.n_cache_tokens == 3
        assert (agent._ROOT / "session.jsonl").read_bytes().startswith(session_before)

        final = AgentContext()
        await asyncio.wait_for(agent.finalize("Finish the run", environment, final), timeout=40)
        assert not final.metadata["perfrace_verification_requested"]
        assert len(requests) == 4
        assert all(request["stream"] for request in requests)
        assert "submit" not in {item.get("name") for item in requests[-1]["tools"]}
        assert "opaque-test-reasoning" in json.dumps(requests[1]["input"])
        assert "opaque-test-reasoning" in json.dumps(requests[2]["input"])
        assert "Official result: CORRECT" in json.dumps(requests[2]["input"])
        assert "inspection evidence" in json.dumps(requests[1]["input"])
        calls = [
            item["call_id"] for item in requests[2]["input"] if item.get("type") == "function_call"
        ]
        results = [
            item["call_id"]
            for item in requests[2]["input"]
            if item.get("type") == "function_call_output"
        ]
        assert sorted(calls) == sorted(results)
    records = [
        json.loads(line)
        for line in (tmp_path / "usage/gateway/pi-test.jsonl").read_text().splitlines()
    ]
    assert len(records) == 4 and all(record["status"] == "success" for record in records)
    assert sum(record["usage"]["input_tokens"] for record in records) == 40


async def test_real_cli_provider_failure_is_not_submission(tmp_path, cli):
    with (
        model_server([None, [text(1, "Recovered")]]) as (base, requests),
        run_gateway(ApiGatewayConfig(base_url=base, log_dir=tmp_path / "usage")) as settings,
    ):
        agent, environment = local_agent(tmp_path, settings, cli)
        await agent.setup(environment)
        context = AgentContext()
        with pytest.raises(RuntimeError, match="error"):
            await asyncio.wait_for(agent.run("Optimize", environment, context), timeout=40)
        assert not context.metadata["perfrace_verification_requested"]
        assert len(requests) == 1
        resumed = AgentContext()
        await agent.resume("Retry the task", environment, resumed)
        assert len(requests) == 2 and resumed.n_input_tokens == 10
        assert not resumed.metadata["perfrace_verification_requested"]


async def test_real_cli_cancellation_stops_tool_processes(tmp_path, cli):
    with (
        model_server(
            [
                [tool(1, "bash", {"command": "echo $$ > tool.pid; sleep 60"})],
                [text(2, "Resumed after cancellation")],
            ]
        ) as (base, requests),
        run_gateway(ApiGatewayConfig(base_url=base, log_dir=tmp_path / "usage")) as settings,
    ):
        agent, environment = local_agent(tmp_path, settings, cli)
        await agent.setup(environment)
        context = AgentContext()
        task = asyncio.create_task(agent.run("Optimize", environment, context))
        try:
            async with asyncio.timeout(30):
                while not (environment.cwd / "tool.pid").exists():
                    if task.done():
                        await task
                    await asyncio.sleep(0.05)
            pid = int((environment.cwd / "tool.pid").read_text())
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            stat = Path(f"/proc/{pid}/stat")
            assert not stat.exists() or stat.read_text().split(") ", 1)[1].startswith("Z ")
            assert not context.metadata["perfrace_verification_requested"]
            resumed = AgentContext()
            await asyncio.wait_for(
                agent.resume("Continue after interruption", environment, resumed), timeout=30
            )
            assert len(requests) == 2 and resumed.n_input_tokens == 10
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            for process in environment.processes:
                await asyncio.wait_for(process.wait(), timeout=5)
