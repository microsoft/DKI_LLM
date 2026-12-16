"""Wrap an agent's execution while delegating its identity and lifecycle."""

from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID

from harbor.agents.factory import AgentFactory
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from harbor.models.trial.config import AgentConfig

from boxbox.terminus_boxbox.kernel import KernelState
from perfrace.debug.capture import capture_trial

if TYPE_CHECKING:
    from harbor.trial.trial import Trial


def wrap(
    config: AgentConfig, *, until: Literal["REVIEW_DONE", "DONE"] | None = None,
) -> AgentConfig:
    """Select the wrapper through Harbor's existing custom-agent configuration."""
    kwargs = {
        **config.kwargs,
        "wrapped_agent": {"name": config.name, "import_path": config.import_path},
    }
    if until is not None:
        kwargs["until"] = until
    return config.model_copy(
        update={
            "name": None,
            "import_path": "perfrace.debug.agent:DebugAgent",
            "kwargs": kwargs,
        }
    )


def unwrap(config: AgentConfig) -> AgentConfig:
    """Recover the adapter configuration before selecting capture or replay control."""
    kwargs = dict(config.kwargs)
    identity = kwargs.pop("wrapped_agent")
    kwargs.pop("until", None)
    return config.model_copy(update={**identity, "kwargs": kwargs})


class DebugAgent:
    """Drive capture or replay through the adapter's execution boundaries.

    Without ``until``, save each review entry. With ``until``, replay without
    capturing and stop at that state. Task submissions return to Trial for
    feedback; Trial also owns final delivery when replay continues to DONE.
    """

    def __init__(
        self,
        *,
        wrapped_agent: dict[str, str | None],
        logs_dir: Path,
        model_name: str | None = None,
        extra_env: dict[str, str] | None = None,
        until: Literal["REVIEW_DONE", "DONE"] | None = None,
        **kwargs: Any,
    ) -> None:
        config = AgentConfig(
            **wrapped_agent, model_name=model_name, env=extra_env or {}, kwargs=kwargs
        )
        self.agent: Any = AgentFactory.create_agent_from_config(config, logs_dir=logs_dir)
        if not all(
            callable(getattr(self.agent, name, None))
            for name in ("step", "snapshot", "pause_time")
        ) or not hasattr(self.agent, "execution_state"):
            raise ValueError(f"Agent '{self.agent.name()}' does not support debug control")
        self.trial: Trial | None = None
        self.until = KernelState(until) if until is not None else None
        self.attempted_snapshots: set[int] = set()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.agent, name)

    @property
    def session_id(self) -> str | None:
        return self.agent.session_id

    @session_id.setter
    def session_id(self, value: str | None) -> None:
        self.agent.session_id = value

    @property
    def context_id(self) -> UUID | None:
        return self.agent.context_id

    @context_id.setter
    def context_id(self, value: UUID | None) -> None:
        self.agent.context_id = value

    def bind_trial(self, trial: "Trial") -> None:
        """Receive host capture and timing facilities from PerfRace assembly."""
        self.trial = trial

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
        *,
        initial_task: bool = True,
    ) -> None:
        if self.until is None and self.trial is None:
            raise RuntimeError("Debug capture requires a bound trial")
        initial_task = initial_task and self.until is None
        while self.agent.execution_state is not self.until:
            if self.until is None and self.agent.execution_state is KernelState.REVIEW_READY:
                with self.agent.pause_time(), self.trial.pause_agent_time():
                    try:
                        snapshot = self.agent.snapshot()
                        sequence = snapshot["sequence"]
                    except Exception as error:  # noqa: BLE001 -- Snapshot export failure must not block review execution.
                        self.trial.logger.warning("Unable to snapshot review entry: %s", error)
                    else:
                        if sequence not in self.attempted_snapshots:
                            # Mark before saving so cancellation does not repeat
                            # a capture when execution resumes at the same entry.
                            self.attempted_snapshots.add(sequence)
                            transitions = self.agent.logs_dir / "transitions"
                            await capture_trial(
                                self.trial,
                                transitions / f"{sequence:04d}" / "capture",
                                snapshot,
                                sorted(transitions.glob("*/capture")),
                            )
            await self.agent.step(instruction, environment, context, initial_task=initial_task)
            if self.agent.execution_state in {KernelState.TASK_READY, KernelState.DONE}:
                return
            instruction = ""
            initial_task = False

    async def resume(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        await self.run(instruction, environment, context, initial_task=False)
