"""Native-tool Terminus runtime, independent of controllers and review mechanisms."""

import asyncio
import copy
import json
import math
import shlex
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import litellm
from harbor.agents.terminus_2 import Terminus2
from harbor.agents.terminus_2.terminus_2 import Command
from harbor.environments.base import BaseEnvironment
from harbor.llms.base import (
    ContextLengthExceededError,
    OutputLengthExceededError,
)
from harbor.llms.chat import Chat
from harbor.models.agent.context import AgentContext
from harbor.models.metric import UsageInfo
from harbor.models.trajectories import (
    Metrics,
    Observation,
    ObservationResult,
    Step,
    SubagentTrajectoryRef,
    ToolCall,
)
from harbor.models.trial.paths import EnvironmentPaths
from litellm.exceptions import (
    AuthenticationError as LiteLLMAuthenticationError,
)
from litellm.exceptions import (
    BadRequestError,
    ContentPolicyViolationError,
)
from litellm.exceptions import (
    ContextWindowExceededError as LiteLLMContextWindowExceededError,
)
from tenacity import (
    retry,
    retry_if_exception_type,
    retry_if_not_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from .caching import add_anthropic_caching
from .tmux_session import TmuxSession


class BlockError(Exception):
    """Raised when infrastructure API call blocks for too long."""

    pass


BLOCK_TIMEOUT_SEC = 600  # 10 minutes
CANCEL_INTERRUPT_TIMEOUT_SEC = 2.0
_MARKER_PREFIX = "__CMDEND__"  # Marker prefix for command completion detection
_PERSISTENT_SHELL_PREAMBLE = (
    'set +e\nexit() { if ((BASH_SUBSHELL)); then builtin exit "$@"; '
    'else return "${1:-0}"; fi; }; '
    'logout() { if ((BASH_SUBSHELL)); then builtin logout "$@"; '
    'else return "${1:-0}"; fi; }\n'
)


@dataclass
class ToolCallResponse:
    """Extended response that includes tool calls."""

    content: str | None
    tool_calls: list[dict[str, Any]]
    reasoning_content: str | None = None
    usage: UsageInfo | None = None
    response_id: str | None = None


@dataclass
class ImageReadRequest:
    """Request to read and analyze an image file."""

    file_path: str
    image_read_instruction: str


ParsedTools = tuple[list[Command], str | None, str, str, str, ImageReadRequest | None, str | None]


# Tool description strings
_EXECUTE_COMMANDS_DESC = (
    "Call this to execute commands in the terminal with your analysis and plan."
)

_ANALYSIS_DESC = (
    "Analyze the current state based on the terminal output provided. "
    "What do you see? What has been accomplished? What still needs to be done?"
)

_PLAN_DESC = (
    "Describe your plan for the next steps. "
    "What commands will you run and why? "
    "Be specific about what you expect each command to accomplish."
)

_COMMANDS_DESC = "The commands array can be empty if you want to wait without taking action."

_KEYSTROKES_DESC = (
    "String containing the exact keystrokes to send to the terminal. "
    "Write commands exactly as you want them sent to the terminal. "
    "Most bash commands should end with a newline (\\n) to cause them to execute. "
    "The terminal is a persistent shell. Use tmux-style `C-c` to interrupt foreground "
    "work; `C-d` is rejected because it would terminate the shell. Other keystrokes are "
    "sent exactly as written. "
    "Do not include extra whitespace before or after the keystrokes unless it's part of the intended command. "
    "Top-level `exit` and `logout` are guarded. Scope fail-fast behavior to a subshell "
    "such as `(set -e; commands...)`; when a child scope must return a status, use "
    '`(command; rc=$?; printf \'COMMAND_RC=%s\\n\' "$rc"; exit "$rc")`.'
)

_DURATION_DESC = (
    "Number of seconds to wait for the command to complete (default: 1.0) "
    "before the next command will be executed. "
    "On immediate tasks (e.g., cd, ls, echo, cat) set a duration of 0.1 seconds. "
    "On commands (e.g., gcc, find, rustc) set a duration of 1.0 seconds. "
    "On slow commands (e.g., make, python3 [long running script], wget [file]) set an appropriate duration as you determine necessary. "
    "It is better to set a smaller duration than a longer duration. "
    "It is always possible to wait again if the prior output has not finished, "
    "by running empty keystrokes with a duration on subsequent requests to wait longer. "
    "Never wait longer than 60 seconds; prefer to poll to see intermediate result status."
)

_FINISH_DESC = "Finish the current task and return control to the caller."
_IMAGE_READ_DESC = (
    "Read and analyze an image file. "
    "Use this ONLY for image files that you need to visually analyze. "
    "Do NOT use this for text files — use shell commands (cat, head, etc.) instead. "
    "The image will be sent to the model for visual analysis "
    "and you will receive a text description in the next turn."
)

_FILE_PATH_DESC = "Absolute path to the image file. Supported formats: PNG, JPG, JPEG, GIF, WEBP."

_IMAGE_READ_INSTRUCTION_DESC = (
    "A text instruction describing what you want to learn from the image. "
    "Be specific about what information to extract."
)

# Tool definitions for native tool use
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "execute_commands",
            "description": _EXECUTE_COMMANDS_DESC,
            "parameters": {
                "type": "object",
                "properties": {
                    "analysis": {
                        "type": "string",
                        "description": _ANALYSIS_DESC,
                    },
                    "plan": {
                        "type": "string",
                        "description": _PLAN_DESC,
                    },
                    "commands": {
                        "type": "array",
                        "description": _COMMANDS_DESC,
                        "items": {
                            "type": "object",
                            "properties": {
                                "keystrokes": {
                                    "type": "string",
                                    "description": _KEYSTROKES_DESC,
                                },
                                "duration": {
                                    "type": "number",
                                    "description": _DURATION_DESC,
                                },
                            },
                            "required": ["keystrokes"],
                        },
                    },
                },
                "required": ["analysis", "plan", "commands"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": _FINISH_DESC,
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "image_read",
            "description": _IMAGE_READ_DESC,
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": _FILE_PATH_DESC,
                    },
                    "image_read_instruction": {
                        "type": "string",
                        "description": _IMAGE_READ_INSTRUCTION_DESC,
                    },
                },
                "required": ["file_path", "image_read_instruction"],
            },
        },
    },
]


class Terminus(Terminus2):
    """Own model, terminal and conversation execution across ordinary turns."""

    def __init__(self, *args, **kwargs):
        self._target_completion_name = kwargs.pop("completion_name", "finish")
        self._target_completion_description = kwargs.pop("completion_description", _FINISH_DESC)
        self._completion_response = kwargs.pop(
            "completion_response", "Control requested. The caller will handle this action."
        )
        super().__init__(*args, **kwargs)
        self._marker_seq = 0
        self._marker_nonce = uuid.uuid4().hex[:12]
        self._handoff: str | None = None
        self._task_instruction: str | None = None
        self._base_system_prompt = self._prompt_template
        self._system_prompt = self._base_system_prompt
        self._prompt_template = (
            "Task Description:\n{instruction}\n\nCurrent terminal state:\n{terminal_state}"
        )
        self.configure_completion(self._target_completion_name)

    async def setup(
        self,
        environment: BaseEnvironment,
        *,
        session_name: str | None = None,
        terminal_log_dir: Path | None = None,
    ) -> None:
        """Start the terminal using this harness revision's implementation."""
        remote_logs = terminal_log_dir or EnvironmentPaths.agent_dir
        if self._record_terminal_session:
            local_recording_path = environment.trial_paths.agent_dir / "recording.cast"
            if terminal_log_dir is not None:
                local_recording_path = self.logs_dir / "recording.cast"
            remote_recording_path = remote_logs / "recording.cast"
        else:
            local_recording_path = None
            remote_recording_path = None

        self._session = TmuxSession(
            session_name=session_name or self.name(),
            environment=environment,
            logging_path=remote_logs / "terminus_2.pane",
            local_asciinema_recording_path=local_recording_path,
            remote_asciinema_recording_path=remote_recording_path,
            pane_width=self._tmux_pane_width,
            pane_height=self._tmux_pane_height,
            extra_env=self._extra_env,
            user=environment.default_user,
        )
        await self._session.start()

    @property
    def environment(self) -> BaseEnvironment:
        """Access target files and processes through the currently attached session."""
        if self._session is None:
            raise RuntimeError("Active Terminus has no target session")
        return self._session.environment

    def configure_completion(self, name: str | None) -> None:
        """Select the caller's handoff tool, or allow only ordinary text returns."""
        if name is not None and (
            not isinstance(name, str) or not name or name in {"execute_commands", "image_read"}
        ):
            raise ValueError("Completion tool must have a non-empty, distinct name")
        self._completion_tool_name = name
        self._completion_tool_description = self._target_completion_description

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        """Run one segment and report its completion tool through AgentContext.

        Successful runs set metadata["completion_tool"] to the called tool's
        name, or None for an ordinary return. Failures never report completion.
        The caller owns the meaning of that tool and any decision to continue.
        """
        self._handoff = None
        context.metadata = {**(context.metadata or {}), "completion_tool": None}
        if self._pending_chat_state is None:
            self._pending_chat_state = {
                "schema_version": 1,
                "messages": [{"role": "system", "content": self.system_prompt()}],
            }
        try:
            await super().run(instruction, environment, context)
        except asyncio.CancelledError:
            await self._interrupt_terminal_on_cancel()
            raise
        finally:
            # Harbor replaces metadata when collecting metrics, including on failure.
            context.metadata = {**(context.metadata or {}), "completion_tool": None}
            if self._chat is not None:
                self._close_unfinished_calls(self._chat)
                self._pending_chat_state = self._chat.dump_state()
        context.metadata["completion_tool"] = self._handoff

    def export_target_state(self) -> dict[str, Any]:
        """Copy target continuity without prescribing a controller's state format."""
        return copy.deepcopy(
            {
                "target": self._pending_chat_state
                or {
                    "schema_version": 1,
                    "messages": [{"role": "system", "content": self.system_prompt()}],
                },
                "task": self._task_instruction,
            }
        )

    def import_target_state(self, data: dict[str, Any]) -> None:
        target = copy.deepcopy(data.get("target"))
        if not isinstance(target, dict):
            raise TypeError("Target state must contain a Chat state dictionary")
        messages = target.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("Target Chat has no messages")
        messages[0] = {"role": "system", "content": self.system_prompt()}
        self._pending_chat_state = target
        self._chat = None
        self._task_instruction = data.get("task")

    def _get_tool_definitions(self) -> list[dict[str, Any]]:
        tools = []
        for tool in TOOLS:
            if tool["function"]["name"] != "finish":
                tools.append(tool)
            elif self._completion_tool_name is not None:
                tools.append(
                    {
                        **tool,
                        "function": {
                            **tool["function"],
                            "name": self._completion_tool_name,
                            "description": self._completion_tool_description,
                        },
                    }
                )
        return tools

    def _text_return_feedback(self) -> str | None:
        """Require the configured completion tool; otherwise allow text returns."""
        if self._completion_tool_name is not None:
            return (
                "WARNINGS: Your response contained no tool calls. "
                "Please use execute_commands to run commands."
            )
        return None

    def _validate_tool_batch(self, calls: list[dict[str, Any]]) -> str | None:
        """Extensions may reserve an exclusive tool without changing the dispatcher."""
        return None

    def _parse_extra_tool(
        self, name: str, arguments: dict[str, Any]
    ) -> tuple[str | None, str, str | None]:
        available = ", ".join(t["function"]["name"] for t in self._get_tool_definitions())
        return None, f"WARNINGS: Unknown function '{name}'. Please use one of: {available}.", None

    def _parse_tool_calls(self, tool_calls: list[dict[str, Any]]) -> ParsedTools:
        commands, handoff, feedback, analysis, plan, image, observation = (
            [],
            None,
            "",
            "",
            "",
            None,
            None,
        )
        if rejection := self._validate_tool_batch(tool_calls):
            return commands, handoff, rejection, analysis, plan, image, observation
        if not tool_calls:
            return (
                commands,
                handoff,
                self._text_return_feedback() or "",
                analysis,
                plan,
                image,
                observation,
            )
        for call in tool_calls:
            name = call.get("function", {}).get("name", "")
            try:
                arguments = self._tool_arguments(call)
            except (ValueError, TypeError) as exc:
                feedback = f"ERROR: Invalid arguments for {name}: {exc}. Not executed."
                continue
            if name == "execute_commands":
                analysis, plan = arguments.get("analysis", ""), arguments.get("plan", "")
                commands.extend(
                    Command(
                        keystrokes=command.get("keystrokes", ""),
                        duration_sec=min(command.get("duration", 1.0), 60),
                    )
                    for command in arguments.get("commands", [])
                )
            elif name == self._completion_tool_name:
                handoff = name
            elif name == "image_read":
                image = ImageReadRequest(
                    file_path=arguments["file_path"],
                    image_read_instruction=arguments["image_read_instruction"],
                )
            else:
                requested, feedback, observation = self._parse_extra_tool(name, arguments)
                if requested is not None:
                    handoff = requested
        return commands, handoff, feedback, analysis, plan, image, observation

    def _before_tool_batch(self) -> None:
        """Start any extension-owned bookkeeping for one model response."""

    def _after_tool_result(self, name: str, commands: list[Command]) -> None:
        """Observe a successful tool without owning its dispatch."""

    def _after_tool_batch(self) -> None:
        """Publish extension bookkeeping after success or interruption."""

    def _handoff_response(self, handoff: str) -> str:
        return self._completion_response

    async def _execute_tool_batch(
        self,
        calls: list[dict[str, Any]],
        chat: Chat,
        original_instruction: str,
        results: list[ObservationResult],
    ) -> tuple[str | None, str, str]:
        """Seal every native call, then yield the batch's last handoff request."""
        handoff = None
        analyses, plans = [], []
        rejection = self._validate_tool_batch(calls)
        self._before_tool_batch()
        try:
            for index, call in enumerate(calls):
                try:
                    if rejection:
                        output = f"REJECTED: {rejection} No tools in this batch were executed."
                    else:
                        commands, requested, feedback, analysis, plan, image, direct = (
                            self._parse_tool_calls([call])
                        )
                        analyses.append(analysis)
                        plans.append(plan)
                        name = call["function"]["name"]
                        if feedback:
                            output = feedback
                        elif image is not None:
                            output = await self._execute_image_read(
                                image, chat, original_instruction
                            )
                        elif direct is not None:
                            output = direct
                        elif requested is not None:
                            handoff = requested
                            output = self._handoff_response(requested)
                        elif name == "execute_commands":
                            _, output = await self._with_block_timeout(
                                self._execute_commands(commands, self._session)
                            )
                        else:
                            output = "ERROR: Tool produced no result."
                        if not feedback:
                            self._after_tool_result(name, commands)
                    results.append(self._append_tool_result(chat, call["id"], output))
                except BaseException as exc:
                    results.append(
                        self._append_tool_result(
                            chat,
                            call["id"],
                            f"INTERRUPTED ({type(exc).__name__}: {exc}): "
                            "This call may have partially completed. "
                            "Inspect the workspace before continuing; the call was not replayed.",
                        )
                    )
                    for remaining in calls[index + 1 :]:
                        results.append(
                            self._append_tool_result(
                                chat,
                                remaining["id"],
                                "NOT EXECUTED: The tool batch was interrupted before this call.",
                            )
                        )
                    raise
        finally:
            self._after_tool_batch()
        return handoff, "\n".join(filter(None, analyses)), "\n".join(filter(None, plans))

    async def _with_block_timeout(self, coro, timeout_sec: int = BLOCK_TIMEOUT_SEC):
        """Wrap coroutine with block detection timeout."""
        try:
            return await asyncio.wait_for(coro, timeout=timeout_sec)
        except asyncio.TimeoutError:
            raise BlockError(f"Infrastructure API blocked for {timeout_sec}s")

    async def _recover_dead_session(
        self,
        session: TmuxSession,
        *,
        command: str,
        error: Exception | None = None,
    ) -> str:
        """Start a fresh shell and report that the interrupted command is ambiguous."""
        session._previous_buffer = None
        await session.start()
        detail = f" Terminal error: {error}" if error is not None else ""
        return (
            "ERROR: The persistent terminal shell exited while executing the "
            "previous command. A fresh shell was started, but the command may "
            "have partially completed and shell-local state such as the working "
            "directory, exported variables, and shell options was lost. Inspect "
            "the workspace before continuing; the command was not replayed."
            f"{detail}\nInterrupted command:\n{command}"
        )

    def _completion_marker(self, sequence: int) -> str:
        """Return one runtime-scoped shell completion marker."""
        return f"{_MARKER_PREFIX}{self._marker_nonce}_{sequence}__"

    def _completion_marker_command(self, sequence: int) -> str:
        """Print the marker without embedding its complete text in terminal input."""
        return (
            "printf '\\n%s%s%s%s\\n' "
            f"'{_MARKER_PREFIX}' '{self._marker_nonce}' '_{sequence}' '__'\n"
        )

    async def _execute_commands(
        self,
        commands: list[Command],
        session: TmuxSession,
    ) -> tuple[bool, str]:
        """Execute commands with marker-based polling for early completion detection.

        Sends a unique echo marker after each command. If the marker appears in
        the         output before duration_sec, we move on immediately instead of waiting
        for the full duration. This reduces unnecessary wait time for fast commands.
        """
        for command in commands:
            if command.keystrokes.strip() == "C-c":
                try:
                    await session.send_keys(
                        "C-c",
                        block=False,
                        min_timeout_sec=min(0.2, command.duration_sec),
                    )
                except RuntimeError as exc:
                    if await session.is_session_alive():
                        raise
                    recovered = await self._recover_dead_session(
                        session,
                        command=command.keystrokes,
                        error=exc,
                    )
                    return False, recovered
                continue
            if command.keystrokes.strip() == "C-d":
                return (
                    False,
                    "REJECTED: C-d would send EOF to the persistent shell and "
                    "terminate it. Use C-c to interrupt foreground work, or run "
                    "exit inside an explicit subshell when only a child process "
                    "should terminate.",
                )
            self._marker_seq += 1
            marker = self._completion_marker(self._marker_seq)
            start = time.monotonic()

            try:
                await session.send_keys(
                    _PERSISTENT_SHELL_PREAMBLE,
                    block=False,
                    min_timeout_sec=0.0,
                )
                await session.send_keys(
                    command.keystrokes,
                    block=False,
                    min_timeout_sec=0.0,
                )
                marker_command = self._completion_marker_command(self._marker_seq)
                if command.keystrokes and not command.keystrokes.endswith("\n"):
                    marker_command = f"\n{marker_command}"
                # Send marker: will execute when shell returns after command
                await session.send_keys(
                    marker_command,
                    block=False,
                    min_timeout_sec=0.0,
                )
            except RuntimeError as exc:
                if await session.is_session_alive():
                    raise
                recovered = await self._recover_dead_session(
                    session,
                    command=command.keystrokes,
                    error=exc,
                )
                return False, recovered

            # Poll for marker, exit early if found before duration
            await asyncio.sleep(min(0.3, command.duration_sec))
            while time.monotonic() - start < command.duration_sec:
                try:
                    pane_content = await session.capture_pane()
                except RuntimeError as exc:
                    if await session.is_session_alive():
                        raise
                    recovered = await self._recover_dead_session(
                        session,
                        command=command.keystrokes,
                        error=exc,
                    )
                    return False, recovered
                if marker in pane_content:
                    break
                if not pane_content and not await session.is_session_alive():
                    recovered = await self._recover_dead_session(
                        session,
                        command=command.keystrokes,
                    )
                    return False, recovered
                await asyncio.sleep(0.5)

            saved = command.duration_sec - (time.monotonic() - start)
            if saved > 0.1:
                self.logger.debug(
                    f"[polling] saved {saved:.1f}s "
                    f"(duration={command.duration_sec:.1f}s) "
                    f"cmd={command.keystrokes!r}"
                )

        # Filter out marker lines from output so LLM sees clean output
        output = await session.get_incremental_output()
        markers = {self._completion_marker(seq) for seq in range(1, self._marker_seq + 1)}
        lines = output.split("\n")
        lines = [line for line in lines if not any(marker in line for marker in markers)]
        output = "\n".join(lines)
        return False, self._limit_output_length(output)

    @staticmethod
    def name() -> str:
        return "terminus"

    def version(self) -> str | None:
        return "1.0.0"

    def system_prompt(self) -> str:
        """Return the system prompt installed during agent-session restoration."""
        return self._system_prompt

    async def ensure_agent_session(self) -> None:
        """Restart the active terminal if its persistent shell exited."""
        if self._session is None:
            raise RuntimeError("Active Terminus has no target session")
        if not await self._session.is_session_alive():
            await self._session.start()

    def release_session(self) -> Any:
        """Release the live target session for Kernel-controlled activation."""
        if self._session is None:
            raise RuntimeError("Active Terminus has no live target session")
        session = self._session
        self._session = None
        return session

    def attach_session(self, session: Any) -> Any:
        """Attach the live target session after state validation."""
        if self._session is not None:
            raise RuntimeError("Candidate Terminus already owns a target session")
        # Keep the live terminal and state; dispatch methods from this revision.
        # Reattaching to the predecessor restores its implementation on rollback.
        session.__class__ = TmuxSession
        self._session = session
        return session

    async def restart_session(self, session: Any) -> Any:
        """Discard a faulting pane and start a fresh shell with the same session."""
        session_name = getattr(session, "_session_name", None)
        user = getattr(session, "_user", None)
        if not isinstance(session_name, str) or not session_name:
            raise RuntimeError("Target TmuxSession has no session name")
        # Recovery must use the confirmed implementation, before attach_session.
        session.__class__ = TmuxSession
        killed = await session.environment.exec(
            command=f"tmux kill-session -t {shlex.quote(session_name)} 2>/dev/null || true",
            user=user,
        )
        if killed.return_code != 0:
            raise RuntimeError(
                killed.stdout or killed.stderr or "failed to discard target tmux session"
            )
        session._previous_buffer = None
        await session.start()
        return session

    def override_target_system_prompt(self, prompt: str) -> None:
        """Select the configured initial task prompt."""
        if not prompt.strip():
            raise ValueError("Target system prompt override must be non-empty")
        self._base_system_prompt = prompt
        self._system_prompt = prompt

    def set_task_instruction(self, instruction: str) -> None:
        """Set the task retained across continuation prompts."""
        if not instruction.strip():
            raise ValueError("Task instruction must be non-empty")
        self._task_instruction = instruction

    @property
    def task_instruction(self) -> str:
        """Return the original task retained across continuations."""
        if self._task_instruction is None:
            raise RuntimeError("Terminus target task is unavailable")
        return self._task_instruction

    async def _interrupt_terminal_on_cancel(self) -> None:
        """Bound cleanup independently of repeated cancellation of the phase."""
        if self._session is None:
            return
        self.logger.info(
            "Phase cancelled; attempting C-c without closing the session. "
            "Foreground work may have partially completed and will not be replayed."
        )
        try:
            interrupt = asyncio.create_task(
                self._session.send_keys("C-c", block=False, min_timeout_sec=0.0)
            )
        except Exception:
            self.logger.exception("Could not start terminal interrupt cleanup")
            return
        loop = asyncio.get_running_loop()
        deadline = loop.time() + CANCEL_INTERRUPT_TIMEOUT_SEC
        while not interrupt.done() and loop.time() < deadline:
            try:
                await asyncio.wait({interrupt}, timeout=max(0.0, deadline - loop.time()))
            except asyncio.CancelledError:
                # A second deadline/cancel must not abandon the first interrupt,
                # nor extend its cleanup budget.
                continue
        if not interrupt.done():
            interrupt.cancel()
            # Do not wait indefinitely for a transport that ignores cancellation.
            interrupt.add_done_callback(self._consume_interrupt_result)
            self.logger.warning(
                "Terminal interrupt cleanup timed out; foreground state is unknown"
            )
        else:
            self._consume_interrupt_result(interrupt)

    def _consume_interrupt_result(self, interrupt: asyncio.Task) -> None:
        try:
            interrupt.result()
        except (Exception, asyncio.CancelledError) as exc:
            self.logger.warning(
                "Terminal interrupt failed; foreground state is unknown: %s", exc, exc_info=True
            )
        else:
            self.logger.info("C-c sent; foreground termination has not been confirmed")

    def _get_parser(self):
        """Return None since we use native tool calling instead of parsing."""
        return None

    def _get_prompt_template_path(self) -> Path:
        """Return the path to the prompt template for native tool use."""
        return Path(__file__).parent / "prompt-templates" / "task.txt"

    def _get_error_response_type(self) -> str:
        """Return error response type for native tool use."""
        return "response with valid tool calls"

    def _setup_episode_logging(
        self, logging_dir: Path | None, episode: int
    ) -> tuple[Path | None, Path | None, Path | None]:
        """Compatibility shim for Harbor versions without this Terminus2 helper."""
        if logging_dir is None:
            return None, None, None
        episode_logging_dir = logging_dir / f"episode-{episode}"
        episode_logging_dir.mkdir(parents=True, exist_ok=True)
        return (
            episode_logging_dir / "debug.json",
            episode_logging_dir / "prompt.txt",
            episode_logging_dir / "response.txt",
        )

    def _resolve_completion_request(
        self,
        trap: str | None,
        output: str,
    ) -> tuple[str, bool]:
        """Resolve a trap request and report whether the runtime should return."""
        if trap is None:
            return output, False
        self._handoff = self._trajectory_action_name(trap)
        return output, True

    def _trajectory_action_name(self, trap: str) -> str:
        """Return the stable trajectory name for a handled runtime trap."""
        return trap

    def _limit_output_length(self, output: str, max_bytes: int = 30000) -> str:
        return super()._limit_output_length(output, max_bytes)

    def _extract_tool_calls(self, response) -> list[dict[str, Any]]:
        """Extract tool calls from litellm response."""
        tool_calls = []
        try:
            message = response.choices[0].message
            if hasattr(message, "tool_calls") and message.tool_calls:
                for tc in message.tool_calls:
                    tool_calls.append(
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                    )
        except (AttributeError, IndexError):
            pass
        return tool_calls

    def _extract_usage_info(self, response) -> UsageInfo | None:
        """Extract usage info from litellm response."""
        try:
            usage = response.usage
            if usage:
                usage_data = usage.model_dump() if hasattr(usage, "model_dump") else dict(usage)
                details = (
                    usage_data.get("prompt_tokens_details")
                    or usage_data.get("input_tokens_details")
                    or {}
                )
                hidden = getattr(response, "_hidden_params", {}) or {}
                return UsageInfo(
                    prompt_tokens=int(
                        usage_data.get("prompt_tokens") or usage_data.get("input_tokens") or 0
                    ),
                    completion_tokens=int(
                        usage_data.get("completion_tokens") or usage_data.get("output_tokens") or 0
                    ),
                    cache_tokens=int(details.get("cached_tokens") or 0),
                    cost_usd=hidden.get("response_cost") or 0.0,
                )
        except (AttributeError, TypeError, ValueError):
            pass
        return None

    @staticmethod
    def _tool_arguments(tool_call: dict[str, Any]) -> dict[str, Any]:
        """Validate a whole invocation before sending any of its commands."""
        function = tool_call["function"]
        raw = function.get("arguments", "{}")
        arguments = json.loads(raw) if isinstance(raw, str) else raw
        if not isinstance(arguments, dict):
            raise TypeError("tool arguments must be an object")
        if function.get("name") == "execute_commands":
            for field in ("analysis", "plan"):
                if not isinstance(arguments.get(field, ""), str):
                    raise TypeError(f"{field} must be a string")
            commands = arguments.get("commands", [])
            if not isinstance(commands, list):
                raise TypeError("commands must be an array")
            for command in commands:
                if not isinstance(command, dict):
                    raise TypeError("each command must be an object")
                if not isinstance(command.get("keystrokes", ""), str):
                    raise TypeError("keystrokes must be a string")
                duration = command.get("duration", 1.0)
                if (
                    isinstance(duration, bool)
                    or not isinstance(duration, (int, float))
                    or (isinstance(duration, float) and not math.isfinite(duration))
                    or duration < 0
                ):
                    raise ValueError("duration must be a finite non-negative number")
        elif function.get("name") == "image_read":
            for field in ("file_path", "image_read_instruction"):
                if not isinstance(arguments.get(field), str) or not arguments[field]:
                    raise ValueError(f"{field} must be a non-empty string")
        return arguments

    @retry(
        stop=stop_after_attempt(8),
        wait=wait_exponential(multiplier=5, min=5, max=60),
        retry=(
            retry_if_exception_type(Exception)
            & retry_if_not_exception_type(
                (
                    BadRequestError,
                    LiteLLMAuthenticationError,
                    ContextLengthExceededError,
                    OutputLengthExceededError,
                )
            )
        ),
        reraise=True,
    )
    async def _call_llm_for_image(
        self,
        messages: list[dict],
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> object:
        """Call litellm.acompletion with retry for transient errors.

        Retries on rate limit, network, and server errors.
        Does NOT retry on BadRequestError (e.g. image too large).
        """
        kwargs = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "timeout": 900,  # 15 minutes timeout, retry on timeout
            "drop_params": True,
        }
        api_base = getattr(self._llm, "_api_base", None)
        if api_base:
            kwargs["api_base"] = api_base
        kwargs.update(getattr(self._llm, "_llm_kwargs", {}))
        # Image analysis doesn't need high reasoning effort
        # Skip reasoning_effort to use default (faster response)
        return await litellm.acompletion(**kwargs)

    async def _execute_image_read(
        self,
        image_read: ImageReadRequest,
        chat: Chat,
        original_instruction: str = "",
    ) -> str:
        """Execute a file read command to analyze an image file.

        Reads the file from the container via base64, sends it as a multimodal
        message to the LLM, and returns the analysis result.
        """
        file_path = image_read.file_path

        # Read image from container as base64 via harbor environment exec
        result = await self._with_block_timeout(
            self.environment.exec(command=f"base64 {file_path}")
        )
        if result.return_code != 0:
            error_output = result.stderr or ""
            return f"ERROR: Failed to read file '{file_path}': {error_output}"

        b64 = (result.stdout or "").replace("\n", "")

        # Determine MIME type from file extension
        ext = Path(file_path).suffix.lower()
        mime_map = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".gif": "image/gif",
            ".webp": "image/webp",
        }
        mime = mime_map.get(ext)
        if mime is None:
            return (
                f"ERROR: Unsupported image format '{ext}'. "
                f"Convert to PNG first (e.g. convert image{ext} to image.png), "
                f"then use `image_read` on the PNG file."
            )

        # Construct multimodal user message
        multimodal_messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": image_read.image_read_instruction},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{b64}"},
                    },
                ],
            },
        ]

        messages = add_anthropic_caching(multimodal_messages, self._model_name)

        # Call LLM with retry logic
        try:
            response = await self._call_llm_for_image(
                messages=messages,
                model=self._model_name,
                temperature=self._temperature,
                max_tokens=self._llm.get_model_output_limit(),
            )
        except Exception as e:
            return f"ERROR: {e}"

        response_text = response["choices"][0]["message"]["content"]

        # Manually update token counts from litellm response
        usage = response.get("usage", {})
        if usage:
            chat._cumulative_input_tokens += usage.get("prompt_tokens", 0)
            chat._cumulative_output_tokens += usage.get("completion_tokens", 0)
            prompt_details = usage.get("prompt_tokens_details")
            cached = getattr(prompt_details, "cached_tokens", 0) if prompt_details else 0
            chat._cumulative_cache_tokens += cached or 0

        return f"File Read Result for '{file_path}':\n{response_text}"

    @retry(
        stop=stop_after_attempt(8),
        wait=wait_exponential(multiplier=5, min=5, max=60),
        retry=(
            retry_if_exception_type(Exception)
            & retry_if_not_exception_type(
                (
                    BadRequestError,
                    LiteLLMAuthenticationError,
                    ContextLengthExceededError,
                    OutputLengthExceededError,
                )
            )
        ),
        reraise=True,
    )
    async def _call_llm_with_tools(
        self,
        messages: list[dict],
    ) -> ToolCallResponse:
        """Call LLM directly with tools parameter.

        This bypasses harbor's Chat class to get access to tool_calls.
        """
        # Apply Anthropic caching
        messages = add_anthropic_caching(messages, self._model_name)

        # Build completion kwargs
        completion_kwargs = {
            "model": self._model_name,
            "messages": messages,
            "temperature": self._temperature,
            "tools": self._get_tool_definitions(),
            "timeout": 900,  # 15 minutes timeout, retry on timeout
            "drop_params": True,
        }

        api_base = getattr(self._llm, "_api_base", None)
        if api_base:
            completion_kwargs["api_base"] = api_base
        completion_kwargs.update(getattr(self._llm, "_llm_kwargs", {}))
        if getattr(self._llm, "_use_responses_api", False):
            completion_kwargs["use_responses_api"] = True

        # Add reasoning effort if available
        # When reasoning_effort is set, temperature MUST be 1 (API requirement)
        if self._reasoning_effort:
            completion_kwargs["reasoning_effort"] = self._reasoning_effort
            completion_kwargs["temperature"] = 1

        try:
            response = await litellm.acompletion(**completion_kwargs)
        except LiteLLMContextWindowExceededError:
            raise ContextLengthExceededError()

        # Extract response data
        message = response.choices[0].message
        content = message.content or ""
        tool_calls = self._extract_tool_calls(response)
        usage_info = self._extract_usage_info(response)

        # Check for truncation
        finish_reason = response.choices[0].finish_reason
        if finish_reason == "length":
            raise OutputLengthExceededError(
                "Response was truncated due to max tokens limit",
                truncated_response=content,
            )

        # Extract reasoning content (for models that support it)
        reasoning_content = None
        if hasattr(message, "reasoning_content"):
            reasoning_content = message.reasoning_content

        return ToolCallResponse(
            content=content,
            tool_calls=tool_calls,
            reasoning_content=reasoning_content,
            usage=usage_info,
            response_id=getattr(response, "id", None),
        )

    @staticmethod
    def _compact_chat_after_policy_rejection(chat: Chat) -> None:
        """Keep task grounding while dropping potentially flagged tool history."""
        messages = chat.messages
        compact: list[dict[str, Any]] = []
        system = next(
            (message for message in messages if message.get("role") == "system"),
            None,
        )
        first_user = next(
            (message for message in messages if message.get("role") == "user"),
            None,
        )
        for message in (system, first_user):
            if message is not None:
                compact.append(copy.deepcopy(message))
        if not compact:
            raise RuntimeError("Cannot recover policy-rejected Chat without task context")
        chat._messages = compact
        chat.reset_response_chain()

    def _copy_chat(self, chat: Chat) -> Chat:
        temporary = Chat(self._llm, interleaved_thinking=self._interleaved_thinking)
        temporary.load_state(chat.dump_state())
        return temporary

    def _unwind_messages_to_free_tokens(self, chat: Chat, target_free_tokens: int = 4000) -> None:
        """Trim complete turns, never detach native results from their calls."""
        context_limit = self._llm.get_model_context_limit()
        first_user = next(
            (i for i, message in enumerate(chat.messages) if message.get("role") == "user"),
            0,
        )
        keep = first_user + 1
        while len(chat.messages) > keep:
            if context_limit - self._count_total_tokens(chat) >= target_free_tokens:
                break
            start = len(chat.messages) - 1
            while start > keep and chat.messages[start].get("role") == "tool":
                start -= 1
            if (
                chat.messages[start].get("role") == "assistant"
                and start > keep
                and chat.messages[start - 1].get("role") == "user"
            ):
                start -= 1
            chat._messages = chat.messages[: max(keep, start)]
        chat.reset_response_chain()

    async def _summarize(
        self, chat: Chat, original_instruction: str, session: TmuxSession
    ) -> tuple[str, list[SubagentTrajectoryRef] | None]:
        """Give the Terminus2 three-step handoff a lossless text view of tools."""
        temporary = self._copy_chat(chat)
        messages = []
        for message in temporary.messages:
            role = message["role"]
            content = message.get("content") or ""
            if message.get("tool_calls"):
                content = f"{content}\nNative tool calls:\n" + json.dumps(
                    message["tool_calls"], ensure_ascii=False
                )
            elif role == "tool":
                role = "user"
                content = f"Tool result for {message['tool_call_id']}:\n{content}"
            messages.append({"role": role, "content": content})
        temporary._messages = messages
        handoff, refs = await super()._summarize(temporary, original_instruction, session)
        if refs is not None:
            # Install the answers with the compressed history, before another
            # await can cancel the phase and leave an incomplete handoff.
            temporary._messages.append({"role": "user", "content": handoff})
            chat._messages = copy.deepcopy(temporary.messages)
            chat.reset_response_chain()
        return handoff, refs

    async def _request_tools(self, chat: Chat, prompt: str | None) -> ToolCallResponse:
        messages = chat.messages.copy()
        if prompt is not None:
            messages.append({"role": "user", "content": prompt})
        start = time.monotonic()
        response = await self._call_llm_with_tools(messages)
        self._api_request_times.append((time.monotonic() - start) * 1000)
        return response

    async def _handle_llm_interaction(
        self,
        chat: Chat,
        prompt: str | None,
        logging_paths: tuple[Path | None, Path | None, Path | None],
        original_instruction: str = "",
        session: TmuxSession | None = None,
    ) -> ToolCallResponse:
        """Accept an assistant response; execution owns its eventual tool results."""
        _, prompt_path, response_path = logging_paths
        if prompt_path is not None:
            start = len(chat.messages)
            while start and chat.messages[start - 1].get("role") == "tool":
                start -= 1
            prompt_path.write_text(
                prompt if prompt is not None else json.dumps(chat.messages[start:])
            )
        request_chat = chat
        try:
            response = await self._request_tools(request_chat, prompt)
        except ContentPolicyViolationError:
            self.logger.warning("Content-policy rejection; retrying from compact task context")
            self._compact_chat_after_policy_rejection(chat)
            prompt = (
                "Continue the original task from the current terminal state. "
                "Use the available tools to inspect the workspace and take the "
                "next evidence-backed action without repeating earlier transcript."
            )
            response = await self._request_tools(chat, prompt)
        except ContextLengthExceededError:
            if not self._enable_summarize:
                raise
            if session is None:
                raise RuntimeError("Cannot handle context length error without session")
            # Trim a candidate, not the live history: a failed summary or retry
            # must leave a resumable original conversation behind.
            request_chat = self._copy_chat(chat)
            self._unwind_messages_to_free_tokens(request_chat, target_free_tokens=4000)
            handoff = None
            try:
                handoff, refs = await self._with_block_timeout(
                    self._summarize(request_chat, original_instruction, session)
                )
                self._pending_subagent_refs = refs
                self._pending_handoff_prompt = handoff
                prompt = None if refs is not None else handoff
            except Exception as exc:
                self.logger.debug("SUMMARIZATION failed: %s", exc)
            if handoff is None:
                screen = await self._with_block_timeout(session.capture_pane(capture_entire=False))
                prompt = f"{original_instruction}\n\nCurrent state: {(screen or '')[-1000:]}"
            response = await self._request_tools(request_chat, prompt)
        except OutputLengthExceededError:
            if prompt is not None:
                chat._messages.append({"role": "user", "content": prompt})
            chat._messages.extend(
                [
                    {"role": "assistant", "content": "[truncated]"},
                    {
                        "role": "user",
                        "content": "ERROR!! Your response was truncated. "
                        "Please provide a shorter response with fewer commands.",
                    },
                ]
            )
            chat.reset_response_chain()
            prompt = None
            response = await self._request_tools(chat, prompt)

        if response.usage:
            chat._cumulative_input_tokens += response.usage.prompt_tokens
            chat._cumulative_output_tokens += response.usage.completion_tokens
            chat._cumulative_cache_tokens += response.usage.cache_tokens
            chat._cumulative_cost += response.usage.cost_usd

        # A missing/duplicate ID cannot be answered truthfully on the native
        # protocol. Reject the response before accepting or executing its calls.
        ids = set()
        for call in response.tool_calls:
            call_id = call.get("id")
            if not isinstance(call_id, str) or not call_id or call_id in ids:
                raise ValueError("Native tool calls require distinct non-empty IDs")
            if not isinstance(call.get("function"), dict):
                raise TypeError("Native tool calls require a function object")
            if not isinstance(call["function"].get("name"), str) or not call["function"]["name"]:
                raise ValueError("Native tool calls require a non-empty function name")
            ids.add(call_id)
        if response_path is not None:
            response_path.write_text(
                f"Content: {response.content or ''}\n\n"
                f"Tool Calls: {json.dumps(response.tool_calls, indent=2)}"
            )
        if request_chat is not chat:
            chat._messages = copy.deepcopy(request_chat.messages)
            chat.reset_response_chain()
        if prompt is not None:
            chat._messages.append({"role": "user", "content": prompt})
        assistant = {"role": "assistant", "content": response.content}
        if response.tool_calls:
            assistant["tool_calls"] = copy.deepcopy(response.tool_calls)
        chat._messages.append(assistant)
        return response

    @staticmethod
    def _append_tool_result(chat: Chat, call_id: str, output: str) -> ObservationResult:
        result = ObservationResult(source_call_id=call_id, content=output)
        chat._messages.append({"role": "tool", "tool_call_id": call_id, "content": output})
        chat.reset_response_chain()
        return result

    @staticmethod
    def _close_unfinished_calls(chat: Chat) -> None:
        """Keep state transferable even if bookkeeping fails before dispatch."""
        pending = {}
        for message in chat.messages:
            for call in message.get("tool_calls") or []:
                pending[call["id"]] = call
            if message.get("role") == "tool":
                pending.pop(message["tool_call_id"], None)
        for call_id in pending:
            Terminus._append_tool_result(
                chat,
                call_id,
                "INTERRUPTED: No result was recorded. Execution state is unknown; "
                "inspect the workspace before continuing. The call was not replayed.",
            )

    @staticmethod
    def _trajectory_tool_calls(calls: list[dict[str, Any]]) -> list[ToolCall]:
        recorded = []
        for call in calls:
            raw = call["function"].get("arguments", "{}")
            try:
                arguments = json.loads(raw) if isinstance(raw, str) else raw
            except (ValueError, TypeError):
                arguments = {"invalid_arguments": raw}
            recorded.append(
                ToolCall(
                    tool_call_id=call["id"],
                    function_name=call["function"].get("name") or "unknown",
                    arguments=arguments
                    if isinstance(arguments, dict)
                    else {"invalid_arguments": raw},
                )
            )
        return recorded

    async def _capture_terminal_state(self) -> dict[str, Any]:
        """Save the pre-action terminal without advancing its output reader.

        References are relative to the trajectory directory, so moving run
        artifacts does not detach steps from their saved terminal state.
        """
        try:
            async with asyncio.timeout(30):
                state = await self._session.export_state()
            payload = json.dumps(state, ensure_ascii=True, allow_nan=False)
            relative = Path("terminal-states") / f"{uuid.uuid4().hex}.json"
            path = self.logs_dir / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            # Saved evidence may be inspected under a different UID.
            self.logs_dir.chmod(self.logs_dir.stat().st_mode | 0o111)
            path.parent.chmod(0o755)
            with path.open("x", encoding="utf-8") as stream:
                stream.write(payload + "\n")
            path.chmod(0o644)
            return {"terminal_state": relative.as_posix()}
        except Exception as error:  # noqa: BLE001 -- Evidence failure must not block task work.
            return {"terminal_state_error": {
                "type": type(error).__name__, "message": str(error),
            }}

    async def _run_agent_loop(
        self,
        initial_prompt: str,
        chat: Chat,
        logging_dir: Path | None = None,
        original_instruction: str = "",
    ) -> int:
        """Dispatch native batches and record the same results the model receives."""
        original_instruction = self._task_instruction or original_instruction
        if self._context is None or self._session is None:
            raise RuntimeError("Agent context and session must be set")
        prompt = initial_prompt
        self._context.n_input_tokens = 0
        self._context.n_output_tokens = 0
        self._context.n_cache_tokens = 0
        self._context.cost_usd = None
        for episode in range(self._max_episodes):
            self._n_episodes = episode + 1
            if not await self._with_block_timeout(self._session.is_session_alive()):
                raise RuntimeError("The persistent terminal shell exited")
            if original_instruction and self._enable_summarize:
                summary = await self._with_block_timeout(
                    self._check_proactive_summarization(chat, original_instruction, self._session)
                )
                if summary:
                    handoff, self._pending_subagent_refs = summary
                    self._pending_handoff_prompt = handoff
                    prompt = None if self._pending_subagent_refs is not None else handoff
            logging_paths = self._setup_episode_logging(logging_dir, episode)
            input_before, output_before = chat.total_input_tokens, chat.total_output_tokens
            cache_before, cost_before = chat.total_cache_tokens, chat.total_cost
            response = await self._handle_llm_interaction(
                chat, prompt, logging_paths, original_instruction, self._session
            )
            if self._pending_subagent_refs:
                self._trajectory_steps.append(
                    Step(
                        step_id=len(self._trajectory_steps) + 1,
                        timestamp=datetime.now(timezone.utc).isoformat(),
                        source="system",
                        message="Performed context summarization and handoff to continue task.",
                        observation=Observation(
                            results=[
                                ObservationResult(
                                    subagent_trajectory_ref=self._pending_subagent_refs
                                )
                            ]
                        ),
                    )
                )
                self._pending_subagent_refs = None
            if self._pending_handoff_prompt:
                if self._linear_history:
                    self._split_trajectory_on_summarization(self._pending_handoff_prompt)
                else:
                    self._trajectory_steps.append(
                        Step(
                            step_id=len(self._trajectory_steps) + 1,
                            timestamp=datetime.now(timezone.utc).isoformat(),
                            source="user",
                            message=self._pending_handoff_prompt,
                        )
                    )
                self._pending_handoff_prompt = None
            results = []
            analysis = plan = ""
            calls = self._trajectory_tool_calls(response.tool_calls)
            extra = {"response_id": response.response_id} if response.response_id else {}
            try:
                extra.update(await self._capture_terminal_state())
                trap, analysis, plan = await self._execute_tool_batch(
                    response.tool_calls, chat, original_instruction, results
                )
                if not response.tool_calls and (prompt := self._text_return_feedback()):
                    results.append(ObservationResult(content=prompt))
                else:
                    # Native results already supply the next model input.
                    prompt = None
            finally:
                self._context.n_input_tokens = chat.total_input_tokens
                self._context.n_output_tokens = chat.total_output_tokens
                self._context.n_cache_tokens = chat.total_cache_tokens
                self._context.cost_usd = chat.total_cost if chat.total_cost > 0 else None
                message = response.content or ""
                if response.tool_calls and not self._save_raw_content_in_trajectory:
                    message = "\n".join(
                        f"{label}: {text}"
                        for label, text in (("Analysis", analysis), ("Plan", plan))
                        if text
                    )
                self._trajectory_steps.append(
                    Step(
                        step_id=len(self._trajectory_steps) + 1,
                        timestamp=datetime.now(timezone.utc).isoformat(),
                        source="agent",
                        model_name=self._model_name,
                        message=message,
                        reasoning_content=response.reasoning_content,
                        extra=extra or None,
                        tool_calls=calls or None,
                        observation=Observation(results=results),
                        metrics=Metrics(
                            prompt_tokens=chat.total_input_tokens - input_before,
                            completion_tokens=chat.total_output_tokens - output_before,
                            cached_tokens=(chat.total_cache_tokens - cache_before) or None,
                            cost_usd=(chat.total_cost - cost_before) or None,
                        ),
                    )
                )
                self._dump_trajectory()
            _, complete = self._resolve_completion_request(trap, "")
            if complete:
                return episode + 1
            if not response.tool_calls and not prompt:
                # Ordinary target completion yields to the caller without
                # requesting verification; the caller owns continuation.
                return episode + 1
        return self._n_episodes
