"""Minimal contract between the fixed Kernel and evolvable TerminusBoxBox runtimes."""

from __future__ import annotations

import copy
from contextlib import AbstractContextManager
from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal, Protocol, runtime_checkable

from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext


@dataclass(frozen=True)
class RuntimeState:
    """An isolated copy of runtime-owned state; Kernel does not interpret it."""

    data: dict[str, Any]

    @classmethod
    def capture(cls, data: dict[str, Any]) -> RuntimeState:
        """Capture an isolated copy of runtime-owned data."""
        if not isinstance(data, dict):
            raise TypeError("RuntimeState data must be a dictionary")
        return cls(data=copy.deepcopy(data))


@dataclass(frozen=True)
class FaultReport:
    """New fault-journal evidence available to one review."""

    last_reviewed_at: str | None
    latest_event_at: str


@dataclass(frozen=True)
class ReviewResult:
    """Target-trajectory boundary covered by one completed review."""

    context_through_sequence: int = 0
    context_through_offset: int = 0

    def __post_init__(self) -> None:
        if type(self.context_through_sequence) is not int or self.context_through_sequence < 0:
            raise ValueError("ReviewResult context sequence must be a non-negative integer")
        if type(self.context_through_offset) is not int or self.context_through_offset < 0:
            raise ValueError("ReviewResult context offset must be a non-negative integer")


class KernelState(str, Enum):
    """Execution boundaries inspected between calls to Kernel.step()."""

    TASK_READY = "TASK_READY"
    REVIEW_READY = "REVIEW_READY"
    REVIEW_DONE = "REVIEW_DONE"
    DONE = "DONE"


@dataclass
class Trap:
    """One suspended task operation and its handler's result.

    Runtime supplies the cause; Kernel fills origin, fault, and result.
    origin is the loaded commit at entry; fault links to its fault-journal event.
    A review result is the canonical transition summary. A submission result is
    the host's feedback. state locates the entry capture relative to agent logs;
    its contents are defined by Runtime.
    """

    cause: Literal["submit", "boxbox", "fault"]
    origin: str | None = None
    fault: str | None = None
    result: dict[str, Any] | None = None
    state: str | None = None


@runtime_checkable
class Runtime(Protocol):
    """Behavior Kernel needs from an evolvable runtime."""

    async def review(
        self,
        environment: BaseEnvironment,
        context: AgentContext,
        *,
        sequence: int,
        reviewer: Runtime,
        fault_report: FaultReport | None,
    ) -> ReviewResult:
        """Run evolvable candidate-generation policy."""

    def export_state(self) -> RuntimeState:
        """Export runtime-owned state."""

    def import_state(self, state: RuntimeState) -> None:
        """Import or migrate predecessor state."""

    async def capture_state(self) -> RuntimeState:
        """Copy execution and component state without consuming observations."""

    def snapshot(self) -> dict[str, Any]:
        """Save runtime continuity as JSON data, with suspended timers."""

    def restore(self, snapshot: dict[str, Any]) -> None:
        """Restore saved continuity into a fresh runtime without a live session."""

    def pause_time(self) -> AbstractContextManager[None]:
        """Suspend runtime-owned timers during host maintenance."""

    def release_session(self) -> Any:
        """Release the live target session."""

    def attach_session(self, session: Any) -> Any:
        """Attach the live target session after validation."""

    async def restart_session(self, session: Any) -> Any:
        """Replace a failed runtime's terminal with a fresh shell."""

    def prepare_resume(self, instruction: str) -> str:
        """Preserve caller feedback and prepare every resumed Target input."""

    def reconcile_review_trajectory(self) -> None:
        """Reconcile runtime trajectory counters with the canonical journal."""

    def mark_harness_context_accepted(
        self,
        through_sequence: int,
        through_offset: int,
    ) -> None:
        """Start a new trajectory epoch after Kernel accepts this harness."""

    async def ensure_agent_session(self) -> None:
        """Ensure the target session is usable."""

    def configure_target_phase(self, *, boxbox_enabled: bool) -> None:
        """Configure the next target phase."""

    async def run_until_trap(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> Trap | None:
        """Return a fresh submit/boxbox trap, or None on ordinary return."""
