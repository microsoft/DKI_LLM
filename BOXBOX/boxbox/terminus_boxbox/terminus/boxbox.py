"""Editable review behavior and continuity for the bundle-local Terminus."""

from __future__ import annotations

import copy
import json
import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from boxbox.terminus_boxbox.kernel.interfaces import (
    FaultReport,
    ReviewResult,
    RuntimeState,
    Trap,
)

from . import review
from .agent import Terminus

REVIEW_TRAJECTORY_NAME = "review-trajectory.jsonl"


@dataclass(frozen=True)
class ReviewContextPhase:
    """Mechanical index entry for one phase in an incremental review context."""

    phase: int
    step_count: int
    complete: bool


@dataclass(frozen=True)
class ReviewContextWindow:
    """Authoritative bounds for the target records exposed to one review."""

    first_sequence: int | None
    last_sequence: int | None
    record_count: int
    phases: tuple[ReviewContextPhase, ...]


@dataclass(frozen=True)
class ReviewContextCapture:
    """Accepted-harness epoch and newly presented delta for one review."""

    through_sequence: int
    through_offset: int
    accepted_sequence: int
    accepted_offset: int
    presented_sequence: int
    presented_offset: int
    epoch: ReviewContextWindow
    delta: ReviewContextWindow


REVIEW_COOLDOWN_SEC = 30 * 60


class TerminusBoxBox(Terminus):
    """Own BOXBOX-specific policy while delegating target execution to Terminus."""

    def __init__(self, *args, **kwargs):
        if kwargs.get("completion_name") in {"boxbox", "read_trajectory"}:
            raise ValueError("Completion tool conflicts with a BOXBOX tool")
        super().__init__(*args, **kwargs)
        self._boxbox_enabled = False
        self._review_eligible = False
        self._review_cooldown_until: float | None = None
        self._runtime_trap: Trap | None = None
        self._boxbox_system_prompt = (
            Path(__file__).parent / "prompt-templates/self-review.txt"
        ).read_text(encoding="utf-8")
        self._review_system_prompt = (
            Path(__file__).parent / "prompt-templates/review.txt"
        ).read_text(encoding="utf-8")
        self._review_policy_override: str | None = None
        self._review_feedback_ready = False
        self._review_trajectory_sequence = 0
        self._review_trajectory_phase = 0
        self._accepted_trajectory_sequence = 0
        self._accepted_trajectory_offset = 0
        self._last_presented_trajectory_sequence = 0
        self._last_presented_trajectory_offset = 0
        self._review_phase = False
        self._task_trajectory: tuple[Path, int] | None = None

    @staticmethod
    def name() -> str:
        return "terminus-boxbox"

    async def run_until_trap(self, instruction, environment, context) -> Trap | None:
        self._runtime_trap = None
        try:
            await self.run(instruction, environment, context)
        finally:
            self._append_review_trajectory(context)
        return self._runtime_trap

    def _resolve_completion_request(self, trap, output):
        output, complete = super()._resolve_completion_request(trap, output)
        if complete:
            self._runtime_trap = Trap(cause=trap)
        return output, complete

    def _trajectory_action_name(self, trap: str) -> str:
        return self._completion_tool_name if trap == "submit" else trap

    def _get_tool_definitions(self):
        tools = super()._get_tool_definitions()
        if self._review_phase:
            tools.append({
                "type": "function",
                "function": {
                    "name": "read_trajectory",
                    "description": (
                        "Read complete raw task trajectory records by inclusive sequence "
                        "range, directly from the JSONL file without terminal capture. "
                        "All fields are returned without summarization or truncation. "
                        "Choose a focused range; use the review instruction's sequence bounds."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "start": {"type": "integer", "minimum": 1},
                            "end": {"type": "integer", "minimum": 1},
                        },
                        "required": ["start", "end"],
                        "additionalProperties": False,
                    },
                },
            })
        if self._boxbox_enabled:
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": "boxbox",
                        "description": (
                            "Pause target work and request an independent review once enough "
                            "trajectory evidence has accumulated. The review may retain the "
                            "current harness or activate a successor while preserving the "
                            "target conversation, terminal session, and workspace."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {},
                            "required": [],
                            "additionalProperties": False,
                        },
                    },
                }
            )
        return tools

    def _parse_tool_calls(self, calls):
        parsed = super()._parse_tool_calls(calls)
        if parsed[1] is not None and parsed[1] == self._completion_tool_name:
            return parsed[0], "submit", *parsed[2:]
        return parsed

    def _parse_extra_tool(self, name, arguments):
        if name == "read_trajectory" and self._review_phase:
            if self._task_trajectory is None:
                return None, "ERROR: Task trajectory is not available for this review.", None
            try:
                output = review.read_trajectory(*self._task_trajectory, **arguments)
            except (OSError, ValueError, TypeError, KeyError) as error:
                return None, f"ERROR: Cannot read trajectory: {error}", None
            return None, "", output
        if name == "boxbox" and self._boxbox_enabled:
            remaining = self._review_cooldown_remaining_sec()
            if remaining > 0:
                minutes = max(1, int((remaining + 59) // 60))
                return (
                    None,
                    (
                        "WARNINGS: Another harness review is available after the "
                        f"30-minute post-review cooldown. About {minutes} minute(s) remain. "
                        "Continue substantive target work and use the active harness capability "
                        "before requesting another review."
                    ),
                    None,
                )
            if self._review_eligible:
                return "boxbox", "", None
            return (
                None,
                (
                    "WARNINGS: The recent Target trajectory does not yet support another "
                    "harness review. Continue substantive target work until new evidence "
                    "reveals a useful adaptation opportunity."
                ),
                None,
            )
        return super()._parse_extra_tool(name, arguments)

    def _text_return_feedback(self) -> None:
        """Let both task and review text returns yield to their caller."""

    def _before_tool_batch(self):
        self._batch_review_eligible = self._review_eligible

    def _after_tool_result(self, name, commands):
        if not self._review_phase and (
            name in {"image_read", self._completion_tool_name}
            or any(command.keystrokes.strip() for command in commands)
        ):
            self._batch_review_eligible = True

    def _after_tool_batch(self):
        self._review_eligible = self._batch_review_eligible

    def _handoff_response(self, handoff):
        if handoff == "boxbox":
            return "Harness review requested. This is not a review result."
        if self._review_phase:
            return "Review completion requested."
        return super()._handoff_response(handoff)

    async def review(
        self,
        environment: BaseEnvironment,
        context: AgentContext,
        *,
        sequence: int,
        reviewer: Any,
        fault_report: FaultReport | None,
    ) -> ReviewResult:
        """Run evolvable review policy and candidate preparation."""
        return await review.run(
            self,
            environment,
            context,
            sequence=sequence,
            reviewer=reviewer,
            fault_report=fault_report,
            feedback_enabled=(
                fault_report is None
                and self._runtime_trap is not None
                and self._runtime_trap.cause == "boxbox"
            ),
        )

    def export_state(self) -> RuntimeState:
        """Export task continuity and review bookkeeping with a runtime-owned schema."""
        return RuntimeState.capture(
            {
                **self.export_target_state(),
                "review_trajectory": {
                    "sequence": self._review_trajectory_sequence,
                    "phase": self._review_trajectory_phase,
                    "accepted_sequence": self._accepted_trajectory_sequence,
                    "accepted_offset": self._accepted_trajectory_offset,
                    "last_presented_sequence": self._last_presented_trajectory_sequence,
                    "last_presented_offset": self._last_presented_trajectory_offset,
                },
                "review_feedback_ready": self._review_feedback_ready,
                "review_eligible": self._review_eligible,
                "review_cooldown_until": self._review_cooldown_until,
            }
        )

    def import_state(self, state: RuntimeState) -> None:
        """Import predecessor runtime state."""
        data = state.data
        self.import_target_state(data)
        review_trajectory = data.get("review_trajectory", {})
        if not isinstance(review_trajectory, dict):
            raise TypeError("RuntimeState review trajectory must be a dictionary")
        sequence = review_trajectory.get("sequence", 0)
        phase = review_trajectory.get("phase", 0)
        legacy_sequence = review_trajectory.get("last_reviewed_sequence", 0)
        legacy_offset = review_trajectory.get("last_reviewed_offset", 0)
        accepted = review_trajectory.get("accepted_sequence", legacy_sequence)
        accepted_offset = review_trajectory.get("accepted_offset", legacy_offset)
        last_presented = review_trajectory.get("last_presented_sequence", legacy_sequence)
        last_presented_offset = review_trajectory.get(
            "last_presented_offset",
            legacy_offset,
        )
        if any(
            type(value) is not int or value < 0
            for value in (
                sequence,
                phase,
                accepted,
                accepted_offset,
                last_presented,
                last_presented_offset,
            )
        ):
            raise ValueError("RuntimeState review trajectory values must be non-negative integers")
        if accepted > last_presented or last_presented > sequence:
            raise ValueError("RuntimeState review trajectory cursors are out of order")
        if accepted_offset > last_presented_offset:
            raise ValueError("RuntimeState review trajectory offsets are out of order")
        self._review_trajectory_sequence = sequence
        self._review_trajectory_phase = phase
        self._accepted_trajectory_sequence = accepted
        self._accepted_trajectory_offset = accepted_offset
        self._last_presented_trajectory_sequence = last_presented
        self._last_presented_trajectory_offset = last_presented_offset
        review_feedback_ready = data.get("review_feedback_ready", False)
        if type(review_feedback_ready) is not bool:
            raise ValueError("RuntimeState review feedback flag must be a boolean")
        self._review_feedback_ready = review_feedback_ready
        review_eligible = data.get("review_eligible", False)
        if type(review_eligible) is not bool:
            raise ValueError("RuntimeState review eligibility flag must be a boolean")
        self._review_eligible = review_eligible
        review_cooldown_until = data.get("review_cooldown_until")
        if review_cooldown_until is not None and (
            type(review_cooldown_until) not in (int, float)
            or not 0 <= float(review_cooldown_until) < 1e20
        ):
            raise ValueError("RuntimeState review cooldown deadline must be non-negative")
        self._review_cooldown_until = (
            float(review_cooldown_until) if review_cooldown_until is not None else None
        )

    async def capture_state(self) -> RuntimeState:
        """Save the suspended runtime and independently inspect its components."""
        data = self.snapshot()
        data["loop"] = {
            "marker_nonce": self._marker_nonce,
            "marker_seq": self._marker_seq,
            "handoff": self._handoff,
            "episodes": self._n_episodes,
            "pending_handoff_prompt": self._pending_handoff_prompt,
            "pending_subagent_refs": (
                [ref.model_dump(mode="json") for ref in self._pending_subagent_refs]
                if self._pending_subagent_refs is not None else None
            ),
        }
        terminal = None
        if self._session is not None:
            try:
                terminal = await self._session.export_state()
            except Exception as error:  # noqa: BLE001 -- Keep runtime state when a component fails.
                terminal = {"error": {"type": type(error).__name__, "message": str(error)}}
        data["components"] = {"terminal": terminal}
        return RuntimeState.capture(data)

    def snapshot(self) -> dict[str, Any]:
        """Save task/review continuity without carrying a live terminal."""
        data = self.export_state().data
        deadline = data.pop("review_cooldown_until")
        data["review_cooldown_remaining_sec"] = (
            max(0.0, deadline - time.time()) if deadline is not None else None
        )
        data["runtime_trap"] = self._runtime_trap.cause if self._runtime_trap else None
        data["boxbox_enabled"] = self._boxbox_enabled
        return data

    @contextmanager
    def pause_time(self) -> Iterator[None]:
        """Exclude host maintenance from the live runtime's review cooldown."""
        started = time.time()
        try:
            yield
        finally:
            if self._review_cooldown_until is not None:
                self._review_cooldown_until += time.time() - started

    def restore(self, snapshot: dict[str, Any]) -> None:
        """Restore a snapshot with cooldown time measured from this restore."""
        if self._session is not None or self._chat is not None:
            raise RuntimeError("Restore requires a fresh runtime without a terminal")
        data = copy.deepcopy(snapshot)
        remaining = data.pop("review_cooldown_remaining_sec")
        if remaining is not None and (
            type(remaining) not in (int, float)
            or not math.isfinite(remaining)
            or remaining < 0
        ):
            raise ValueError("Snapshot cooldown must be finite and non-negative")
        cause = data.pop("runtime_trap")
        if cause not in (None, "submit", "boxbox"):
            raise ValueError("Invalid snapshot runtime trap")
        enabled = data.pop("boxbox_enabled")
        if type(enabled) is not bool:
            raise ValueError("Snapshot boxbox flag must be a boolean")
        data["review_cooldown_until"] = (
            time.time() + remaining if remaining is not None else None
        )
        self.configure_target_phase(boxbox_enabled=enabled)
        self.import_state(RuntimeState.capture(data))
        self._runtime_trap = Trap(cause=cause) if cause is not None else None

    def prepare_resume(self, instruction: str) -> str:
        """Preserve incoming feedback and prepare every resumed Target segment."""
        if self._pending_chat_state is None:
            raise RuntimeError("Selected TerminusBoxBox has no target Chat state")
        messages = self._pending_chat_state.get("messages")
        if not isinstance(messages, list) or not messages:
            raise RuntimeError("Selected TerminusBoxBox target Chat has no messages")
        messages[0] = {"role": "system", "content": self.system_prompt()}
        if not self._boxbox_enabled:
            return instruction
        if self._review_feedback_ready:
            self._review_feedback_ready = False
            instruction = (
                f"{instruction}\n\n"
                f"Read {review.FEEDBACK_FILE}. Use that review feedback as evidence, "
                "then continue the original task."
            )
        if self._review_eligible and self._review_cooldown_remaining_sec() <= 0:
            instruction = (
                f"{instruction}\n\n"
                "You may use boxbox when an independent review would help."
            )
        return instruction

    def configure_target_phase(
        self,
        *,
        boxbox_enabled: bool,
    ) -> None:
        """Configure target completion and optional internal self-review traps."""
        self._completion_tool_name = self._target_completion_name
        self._completion_tool_description = self._target_completion_description
        self._review_phase = False
        self._task_trajectory = None
        self._boxbox_enabled = boxbox_enabled
        self._system_prompt = self._base_system_prompt
        if boxbox_enabled:
            self._system_prompt = f"{self._base_system_prompt}\n\n{self._boxbox_system_prompt}"
        if self._pending_chat_state is not None:
            messages = self._pending_chat_state.get("messages")
            if not isinstance(messages, list) or not messages:
                raise RuntimeError("TerminusBoxBox target Chat has no messages")
            messages[0] = {"role": "system", "content": self._system_prompt}

    def configure_review_phase(
        self,
        *,
        policy: str,
    ) -> None:
        """Configure a fresh runtime instance for harness review."""
        self._review_phase = True
        self._system_prompt = self._review_system_prompt
        if policy:
            self._system_prompt += f"\n\n{policy}"
        self._completion_tool_name = "finish"
        self._completion_tool_description = "Call this when the review is complete."
        self._boxbox_enabled = False

    def boxbox_policy(self) -> str:
        """Return any additional policy selected for the next review."""
        return self._review_policy_override or ""

    def override_boxbox_policy(self, policy: str) -> None:
        """Select the configured initial review policy."""
        if not policy.strip():
            raise ValueError("Harness optimization policy override must be non-empty")
        self._review_policy_override = policy

    def mark_review_feedback_ready(self) -> None:
        """Mark the latest voluntary review feedback for Agent handoff."""
        self._review_feedback_ready = True

    def _append_review_trajectory(self, context: AgentContext) -> None:
        """Append one target phase to the cross-run review trajectory."""
        self._review_trajectory_phase += 1
        phase = self._review_trajectory_phase
        records: list[dict[str, Any]] = []
        for step in self._trajectory_steps:
            self._review_trajectory_sequence += 1
            records.append(
                {
                    "schema_version": 1,
                    "sequence": self._review_trajectory_sequence,
                    "phase": phase,
                    "kind": "step",
                    "step": step.model_dump(exclude_none=True, mode="json"),
                }
            )
        self._review_trajectory_sequence += 1
        records.append(
            {
                "schema_version": 1,
                "sequence": self._review_trajectory_sequence,
                "phase": phase,
                "kind": "phase_end",
                "final_metrics": {
                    "total_prompt_tokens": context.n_input_tokens,
                    "total_completion_tokens": context.n_output_tokens,
                    "total_cached_tokens": context.n_cache_tokens,
                    "total_cost_usd": context.cost_usd,
                },
            }
        )
        journal = self.logs_dir / REVIEW_TRAJECTORY_NAME
        journal.parent.mkdir(parents=True, exist_ok=True)
        with journal.open("a", encoding="utf-8") as stream:
            for record in records:
                stream.write(f"{json.dumps(record, ensure_ascii=True, separators=(',', ':'))}\n")

    def _review_window(
        self,
        *,
        from_sequence: int,
        from_offset: int,
        through_sequence: int,
        through_offset: int,
    ) -> ReviewContextWindow:
        """Index one bounded slice of the target trajectory journal."""
        journal = self.logs_dir / REVIEW_TRAJECTORY_NAME
        if not journal.is_file():
            if through_sequence or through_offset:
                raise RuntimeError("Review trajectory journal is missing")
            return ReviewContextWindow(
                first_sequence=None,
                last_sequence=None,
                record_count=0,
                phases=(),
            )
        journal_size = journal.stat().st_size
        if (
            from_offset > through_offset
            or through_offset > journal_size
            or from_sequence > through_sequence
        ):
            raise RuntimeError("Review trajectory cursor exceeds the journal size")
        with journal.open("rb") as stream:
            stream.seek(from_offset)
            payload = stream.read(through_offset - from_offset)
        if payload and not payload.endswith(b"\n"):
            raise ValueError("Review trajectory ends with an incomplete record")
        latest_sequence = from_sequence
        first_sequence: int | None = None
        record_count = 0
        phase_steps: dict[int, int] = {}
        completed_phases: set[int] = set()
        for line_number, raw_line in enumerate(payload.splitlines(), start=1):
            if not raw_line:
                continue
            try:
                record = json.loads(raw_line)
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ValueError(
                    f"Review trajectory delta line {line_number} is invalid JSON"
                ) from error
            sequence = record.get("sequence")
            if type(sequence) is not int or sequence <= latest_sequence:
                raise ValueError("Review trajectory sequences must increase")
            phase = record.get("phase")
            if type(phase) is not int or phase <= 0:
                raise ValueError("Review trajectory phases must be positive integers")
            kind = record.get("kind")
            if kind == "step":
                phase_steps[phase] = phase_steps.get(phase, 0) + 1
            elif kind == "phase_end":
                completed_phases.add(phase)
                phase_steps.setdefault(phase, 0)
            else:
                raise ValueError("Review trajectory record kind is invalid")
            if first_sequence is None:
                first_sequence = sequence
            latest_sequence = sequence
            record_count += 1
        if latest_sequence != through_sequence:
            raise RuntimeError("Review trajectory journal and runtime state disagree")
        return ReviewContextWindow(
            first_sequence=first_sequence,
            last_sequence=latest_sequence if record_count else None,
            record_count=record_count,
            phases=tuple(
                ReviewContextPhase(
                    phase=phase,
                    step_count=step_count,
                    complete=phase in completed_phases,
                )
                for phase, step_count in sorted(phase_steps.items())
            ),
        )

    def capture_review_context(self) -> ReviewContextCapture:
        """Capture boundaries for two logical views of the canonical trajectory."""
        through_sequence = self._review_trajectory_sequence
        journal = self.logs_dir / REVIEW_TRAJECTORY_NAME
        through_offset = journal.stat().st_size if journal.is_file() else 0
        epoch = self._review_window(
            from_sequence=self._accepted_trajectory_sequence,
            from_offset=self._accepted_trajectory_offset,
            through_sequence=through_sequence,
            through_offset=through_offset,
        )
        delta = self._review_window(
            from_sequence=self._last_presented_trajectory_sequence,
            from_offset=self._last_presented_trajectory_offset,
            through_sequence=through_sequence,
            through_offset=through_offset,
        )
        return ReviewContextCapture(
            through_sequence=through_sequence,
            through_offset=through_offset,
            accepted_sequence=self._accepted_trajectory_sequence,
            accepted_offset=self._accepted_trajectory_offset,
            presented_sequence=self._last_presented_trajectory_sequence,
            presented_offset=self._last_presented_trajectory_offset,
            epoch=epoch,
            delta=delta,
        )

    def reconcile_review_trajectory(self) -> None:
        """Adopt records appended by a failed provisional runtime."""
        journal = self.logs_dir / REVIEW_TRAJECTORY_NAME
        if not journal.is_file():
            if self._review_trajectory_sequence or self._review_trajectory_phase:
                raise RuntimeError("Review trajectory journal is missing")
            return
        payload = journal.read_bytes()
        if payload and not payload.endswith(b"\n"):
            raise ValueError("Review trajectory ends with an incomplete record")

        latest_sequence = 0
        latest_phase = 0
        for line_number, raw_line in enumerate(payload.splitlines(), start=1):
            if not raw_line:
                continue
            try:
                record = json.loads(raw_line)
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ValueError(
                    f"Review trajectory line {line_number} is invalid JSON"
                ) from error
            sequence = record.get("sequence")
            phase = record.get("phase")
            if type(sequence) is not int or sequence <= latest_sequence:
                raise ValueError("Review trajectory sequences must increase")
            if type(phase) is not int or phase <= 0 or phase < latest_phase:
                raise ValueError("Review trajectory phases must be positive and ordered")
            if record.get("kind") not in {"step", "phase_end"}:
                raise ValueError("Review trajectory record kind is invalid")
            latest_sequence = sequence
            latest_phase = phase

        if (
            self._accepted_trajectory_sequence > latest_sequence
            or self._last_presented_trajectory_sequence > latest_sequence
            or self._accepted_trajectory_offset > len(payload)
            or self._last_presented_trajectory_offset > len(payload)
        ):
            raise RuntimeError("Review trajectory rollback cursor exceeds the journal")
        self._review_trajectory_sequence = latest_sequence
        self._review_trajectory_phase = latest_phase

    def _validate_review_context_cursor(
        self,
        through_sequence: int,
        through_offset: int,
    ) -> None:
        """Validate a captured target-trajectory position."""
        if (
            type(through_sequence) is not int
            or through_sequence < 0
            or through_sequence > self._review_trajectory_sequence
            or type(through_offset) is not int
            or through_offset < 0
        ):
            raise ValueError("Invalid review trajectory cursor")
        journal = self.logs_dir / REVIEW_TRAJECTORY_NAME
        journal_size = journal.stat().st_size if journal.is_file() else 0
        if through_offset > journal_size:
            raise ValueError("Invalid review trajectory offset")

    def _review_cooldown_remaining_sec(self) -> float:
        """Return wall-clock time remaining before another voluntary review."""
        if self._review_cooldown_until is None:
            return 0.0
        return max(0.0, self._review_cooldown_until - time.time())

    def mark_review_context_presented(
        self,
        through_sequence: int,
        through_offset: int,
    ) -> None:
        """Advance only the delta cursor after a completed reviewer judgment."""
        self._validate_review_context_cursor(through_sequence, through_offset)
        if (
            through_sequence < self._last_presented_trajectory_sequence
            or through_offset < self._last_presented_trajectory_offset
        ):
            raise ValueError("Review context presentation cursor cannot move backwards")
        self._last_presented_trajectory_sequence = through_sequence
        self._last_presented_trajectory_offset = through_offset
        self._review_eligible = False
        self._review_cooldown_until = time.time() + REVIEW_COOLDOWN_SEC

    def mark_harness_context_accepted(
        self,
        through_sequence: int,
        through_offset: int,
    ) -> None:
        """Start a new trajectory epoch after Kernel accepts this harness."""
        self._validate_review_context_cursor(through_sequence, through_offset)
        if (
            through_sequence > self._last_presented_trajectory_sequence
            or through_offset > self._last_presented_trajectory_offset
        ):
            raise ValueError("Accepted harness boundary was not presented to review")
        self._accepted_trajectory_sequence = through_sequence
        self._accepted_trajectory_offset = through_offset
        self._last_presented_trajectory_sequence = through_sequence
        self._last_presented_trajectory_offset = through_offset
