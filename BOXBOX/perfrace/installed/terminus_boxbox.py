"""Run Terminus-BOXBOX on the host through Harbor's native agent interface."""

from __future__ import annotations

import asyncio
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from boxbox.terminus_boxbox import terminus
from boxbox.terminus_boxbox.kernel import Kernel, KernelState, Trap
from boxbox.terminus_boxbox.kernel import validation
from boxbox.terminus_boxbox.seed import materialize
from boxbox.terminus_boxbox.terminus.boxbox import TerminusBoxBox


class TerminusBoxBoxAgent(BaseAgent):
    """Keep the kernel and runtime alive across PerfRace evaluations."""

    SUPPORTS_RESUME = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        source = kwargs.pop("harness_source", None)
        self._harness_source = Path(source) if source is not None else None
        self._harness_revision = kwargs.pop("harness_revision", None)
        if self._harness_revision is not None and self._harness_source is None:
            raise ValueError("A harness revision requires an explicit source repository")
        runtime_kwargs = dict(kwargs)
        super().__init__(*args, **kwargs)
        if not self.model_name:
            raise ValueError("PerfRace agents require model_name")
        model_name = self.model_name if "/" in self.model_name else f"openai/{self.model_name}"
        api_base = self.extra_env.get("LLM_BASE_URL")
        if api_base:
            api_base = api_base.replace("://host.docker.internal:", "://127.0.0.1:")
        llm_kwargs = dict(runtime_kwargs.pop("llm_kwargs", {}) or {})
        if self.extra_env.get("LLM_API_KEY"):
            llm_kwargs.setdefault("api_key", self.extra_env["LLM_API_KEY"])
        runtime_kwargs.update(
            logs_dir=self.logs_dir,
            model_name=model_name,
            api_base=api_base,
            llm_kwargs=llm_kwargs,
            extra_env={
                **self.extra_env,
                "GIT_PAGER": "cat",
                "GIT_TERMINAL_PROMPT": "0",
                "PAGER": "cat",
                "SYSTEMD_PAGER": "cat",
            },
            record_terminal_session=False,
            use_responses_api=True,
            completion_name="submit",
            completion_description="Call this to request official verification of the current candidate.",
            completion_response="Submission requested. This is not an official verification result.",
        )
        self._kernel = Kernel(
            runtime_class=TerminusBoxBox,
            logs=self.logs_dir,
            constructor=runtime_kwargs,
        )

    @staticmethod
    def name() -> str:
        return "terminus-boxbox"

    def version(self) -> str:
        return "1.0.0"

    @property
    def execution_state(self) -> KernelState:
        return self._kernel.state

    @property
    def trap(self) -> Trap | None:
        return self._kernel.trap

    def snapshot(self) -> dict[str, Any]:
        """Export restorable state at a saveable boundary; otherwise raise."""
        return self._kernel.snapshot()

    def pause_time(self) -> AbstractContextManager[None]:
        """Exclude host work from runtime timers; the host owns its task budget."""
        return self._kernel.active_runtime.pause_time()

    def restore(self, snapshot: dict[str, Any], *, source: Path) -> None:
        """Restore before setup, after the host restores files and evidence."""
        self._kernel.restore(snapshot, source=source)

    async def setup(self, environment: BaseEnvironment) -> None:
        workdir = environment.task_env_config.workdir
        if not workdir:
            raise ValueError("TerminusBoxBoxAgent requires a workdir")
        if self._kernel.state is KernelState.TASK_READY:
            source = materialize(
                self._harness_source or Path(terminus.__file__).parent,
                self.logs_dir / "initial-harness",
                revision=self._harness_revision,
            )
            await self._kernel.setup(environment, workdir=workdir, source=source)
        else:
            # Captures include the launcher; refresh it so worktree selection
            # follows the current host adapter while retaining its dependencies.
            await validation.refresh_launcher(environment, logs=self.logs_dir)
        await self._kernel.active_runtime.setup(environment)

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        initial_task = self._kernel.state is KernelState.TASK_READY
        await self.step(
            instruction, environment, context, initial_task=initial_task
        )
        while self.execution_state not in {KernelState.TASK_READY, KernelState.DONE}:
            await self.step("", environment, context)

    async def resume(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        await self.step(instruction, environment, context)
        while self.execution_state not in {KernelState.TASK_READY, KernelState.DONE}:
            await self.step("", environment, context)

    async def step(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
        *,
        initial_task: bool = False,
    ) -> Trap | None:
        """Advance one boundary and report submission requests to the host context.

        initial_task records the original task instruction before its first step.
        """
        context.metadata = {**(context.metadata or {}), "perfrace_verification_requested": False}
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        if initial_task and self._kernel.state is KernelState.TASK_READY:
            self._kernel.active_runtime.set_task_instruction(instruction)
        trap = await self._kernel.step(
            instruction,
            environment,
            context,
            initial_task=initial_task,
        )
        context.metadata = {
            **(context.metadata or {}),
            "perfrace_verification_requested": trap is not None and trap.cause == "submit",
        }
        return trap

    async def finalize(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
        *,
        timeout_sec: float,
    ) -> None:
        """Deliver the best candidate and close agent execution."""
        context.metadata = {**(context.metadata or {}), "perfrace_verification_requested": False}
        instruction = (
            f"{instruction}\n\n"
            "After leaving the best candidate clean and coherent, call `submit` "
            "exactly once to complete final delivery. This final-delivery submission "
            "is required even when the best candidate is unchanged and does not "
            "require another local measurement."
        )
        try:
            if timeout_sec > 0:
                async with asyncio.timeout(timeout_sec):
                    await self._kernel.step(instruction, environment, context, review=False)
        finally:
            self._kernel.finish()
