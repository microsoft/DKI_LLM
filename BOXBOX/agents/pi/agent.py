"""Run the official Pi CLI inside the task environment."""

from __future__ import annotations

import asyncio
import json
import shlex
from pathlib import Path
from typing import Any
from uuid import uuid4

from harbor.agents.installed.base import BaseInstalledAgent
from harbor.agents.installed.node_install import nvm_node_install_snippet
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

PI_VERSION = "1.2.0"
PACKAGE = f"@earendil-works/pi-coding-agent@{PI_VERSION}"
SUBMIT_INSTRUCTION = (
    "Use submit to request official verification of the current candidate. "
    "A textual reply does not request verification. Verification feedback will "
    "arrive in a continuation of this session."
)
FINAL_INSTRUCTION = (
    "Leave the best candidate clean and coherent, then finish with a concise "
    "textual handoff. Do not request another evaluation."
)


class PiAgent(BaseInstalledAgent):
    """PerfRace submission lifecycle around one persistent Pi session."""

    SUPPORTS_RESUME = True
    _ROOT = Path("/logs/agent/pi")
    _ASSETS = Path("/installed-agent/perfrace-pi")
    _NODE_ENV = ". ~/.nvm/nvm.sh; "

    def __init__(
        self,
        *args: Any,
        thinking: str = "high",
        context_window: int = 200000,
        max_tokens: int = 32768,
        version: str | None = None,
        **kwargs: Any,
    ):
        if version not in (None, PI_VERSION):
            raise ValueError(f"This adapter requires Pi {PI_VERSION}")
        if "checkpoint" in kwargs:
            raise ValueError(
                "Pi supports session continuation, not interaction checkpoint snapshots"
            )
        if thinking not in {"off", "minimal", "low", "medium", "high", "xhigh"}:
            raise ValueError("Invalid Pi thinking level")
        if not 0 < max_tokens < context_window:
            raise ValueError("Require 0 < max_tokens < context_window")
        super().__init__(*args, version=PI_VERSION, **kwargs)
        if not self.model_name:
            raise ValueError("Pi requires model_name")
        if self.mcp_servers:
            raise ValueError("The PerfRace Pi adapter does not configure MCP servers")
        self.thinking = thinking
        self.context_window = context_window
        self.max_tokens = max_tokens

    @staticmethod
    def name() -> str:
        return "pi"

    async def install(self, environment: BaseEnvironment) -> None:
        await self.exec_as_root(
            environment,
            "apt-get update && apt-get install -y curl",
            env={"DEBIAN_FRONTEND": "noninteractive"},
        )
        await self.exec_as_agent(
            environment,
            f"set -e; {nvm_node_install_snippet()} && npm install -g {PACKAGE}",
        )

    async def setup(self, environment: BaseEnvironment) -> None:
        for key in ("LLM_BASE_URL", "LLM_API_KEY"):
            if not self.extra_env.get(key):
                raise ValueError(f"Pi requires {key} from the PerfRace gateway configuration")
        await self.install(environment)
        result = await environment.exec(command=self._NODE_ENV + "pi --version")
        if result.return_code or (result.stdout or "").strip().splitlines()[-1:] != [PI_VERSION]:
            raise RuntimeError(f"Expected installed Pi version {PI_VERSION}")
        await self.exec_as_root(environment, f"mkdir -p {shlex.quote(str(self._ASSETS))}")
        for name in ("submit.ts", "launch.mjs"):
            await environment.upload_file(Path(__file__).with_name(name), str(self._ASSETS / name))

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        await self._run(instruction, environment, context, resume=False, final=False)

    async def resume(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        await self._run(instruction, environment, context, resume=True, final=False)

    async def finalize(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        await self._run(instruction, environment, context, resume=True, final=True)

    async def _write_json(self, environment: BaseEnvironment, path: Path, value: Any) -> None:
        # Shell-quote data; environment.exec does not expose a stdin argument.
        payload = shlex.quote(json.dumps(value))
        await self.exec_as_agent(
            environment,
            f"mkdir -p {shlex.quote(str(path.parent))} && printf %s {payload} > {shlex.quote(str(path))}",
        )

    async def _run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
        *,
        resume: bool,
        final: bool,
    ) -> None:
        segment = uuid4().hex
        remote = self._ROOT / "segments" / segment
        local = self.logs_dir / "pi" / "segments" / segment
        context.metadata = {
            **(context.metadata or {}),
            "perfrace_verification_requested": False,
            "pi_segment": segment,
            "pi_session": str(self._ROOT / "session.jsonl"),
        }
        session = self._ROOT / "session.jsonl"
        check = "-f" if resume else "! -e"
        await self.exec_as_agent(environment, f"test {check} {shlex.quote(str(session))}")
        model = self.extra_env.get("LLM_MODEL", self.model_name)
        await self._write_json(
            environment,
            self._ROOT / "config/models.json",
            {
                "providers": {
                    "perfrace": {
                        "baseUrl": self.extra_env["LLM_BASE_URL"],
                        "api": "openai-responses",
                        "apiKey": "${LLM_API_KEY}",
                        "models": [
                            {
                                "id": model,
                                "name": model,
                                "reasoning": True,
                                "input": ["text", "image"],
                                "contextWindow": self.context_window,
                                "maxTokens": self.max_tokens,
                                "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                            }
                        ],
                    }
                },
            },
        )
        await self._write_json(
            environment,
            self._ROOT / "config/settings.json",
            {
                "transport": "sse",
                "retry": {"enabled": False, "provider": {"maxRetries": 0}},
            },
        )
        args = [
            "--print",
            "--mode",
            "json",
            "--offline",
            "--no-extensions",
            "--no-mcp",
            "--no-skills",
            "--no-prompt-templates",
            "--no-themes",
            "--extension",
            str(self._ASSETS / "submit.ts"),
            "--session",
            str(session),
            "--provider",
            "perfrace",
            "--model",
            model,
            "--thinking",
            self.thinking,
            "--tools",
            "read,bash,edit,write" + ("" if final else ",submit"),
            "--append-system-prompt",
            FINAL_INSTRUCTION if final else SUBMIT_INSTRUCTION,
        ]
        if self.skills_dir:
            args.extend(["--skill", self.skills_dir])
        args.extend(["--", self.render_instruction(instruction)])
        await self._write_json(environment, remote / "request.json", {"args": args})
        env = {
            **self.extra_env,
            "PI_CODING_AGENT_DIR": str(self._ROOT / "config"),
            "PI_OFFLINE": "1",
            "PERFRACE_PI_FINALIZE": "1" if final else "0",
            "PERFRACE_PI_SUBMISSION_FILE": str(remote / "submission.json"),
            "PERFRACE_PI_SEGMENT": segment,
        }
        launcher = f"node {shlex.quote(str(self._ASSETS / 'launch.mjs'))}"
        result = None
        try:
            result = await environment.exec(
                command=self._NODE_ENV + f"exec {launcher} run {shlex.quote(str(remote))}",
                env=env,
            )
        except BaseException:
            # Docker exec cancellation alone does not stop processes in the container.
            await asyncio.shield(
                environment.exec(
                    command=self._NODE_ENV + f"{launcher} stop {shlex.quote(str(remote))}",
                    timeout_sec=10,
                )
            )
            raise
        finally:
            if not environment.capabilities.mounted:
                local.mkdir(parents=True, exist_ok=True)
                for name in ("events.jsonl", "stderr.log", "exit.json", "submission.json"):
                    try:
                        await environment.download_file(str(remote / name), local / name)
                    except Exception:  # noqa: BLE001 - artifacts may be absent after interruption
                        self.logger.debug("Pi segment artifact unavailable: %s", name)
        summary = read_segment(local, segment)
        context.n_input_tokens = summary["input"]
        context.n_output_tokens = summary["output"]
        context.n_cache_tokens = summary["cached"]
        context.metadata.update(pi_usage=summary)
        if result.return_code != 0:
            raise RuntimeError(
                f"Pi CLI exited with status {result.return_code}; see pi/segments/{segment}"
            )
        context.metadata["perfrace_verification_requested"] = summary["submitted"] and not final


def read_segment(directory: Path, segment: str) -> dict[str, Any]:
    """Use finalized messages from this invocation, not replayed session history."""
    events = [
        json.loads(line) for line in (directory / "events.jsonl").read_text().split("\n") if line
    ]
    messages = [event["message"] for event in events if event.get("type") == "message_end"]
    assistants = [message for message in messages if message.get("role") == "assistant"]
    settled = [event for event in events if event.get("type") == "agent_settled"]
    if not assistants or not settled:
        raise RuntimeError("Pi CLI did not complete its run; inspect segment events and stderr")
    marker_path = directory / "submission.json"
    submitted = False
    if marker_path.exists():
        marker = json.loads(marker_path.read_text())
        successful = {
            message["toolCallId"]
            for message in messages
            if message.get("role") == "toolResult"
            and message.get("toolName") == "submit"
            and not message.get("isError")
            and message.get("details", {}).get("perfraceSubmission") == segment
        }
        submitted = (
            marker.get("segment") == segment
            and bool(marker.get("toolCallIds"))
            and set(marker["toolCallIds"]).issubset(successful)
        )
        if not submitted:
            raise RuntimeError("Pi submission marker does not match finalized tool results")
    stop_reason = assistants[-1].get("stopReason")
    last = assistants[-1]
    # Pi 1.2.0 emits a local, zero-usage error after aborting a mixed submit batch.
    # Require a verified submission and settled cancellation before accepting it.
    submission_abort = (
        submitted
        and not last.get("content")
        and not last.get("responseId")
        and last.get("errorMessage") == "This operation was aborted"
        and not any(
            last.get("usage", {}).get(key, 0)
            for key in ("input", "output", "cacheRead", "cacheWrite")
        )
        and settled[-1].get("aborted")
    )
    if not submission_abort and (
        stop_reason not in {"stop", "toolUse"} or (settled[-1].get("aborted") and not submitted)
    ):
        raise RuntimeError(f"Pi model response ended with {stop_reason}; inspect segment events")
    usage = [message.get("usage", {}) for message in assistants]
    return {
        "input": sum(item.get("input", 0) + item.get("cacheRead", 0) for item in usage),
        "output": sum(item.get("output", 0) for item in usage),
        "cached": sum(item.get("cacheRead", 0) for item in usage),
        "submitted": submitted,
    }
