"""PerfRace adapter for the fixed, standalone Terminus Frozen harness."""

from __future__ import annotations

import asyncio
from typing import Any

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from boxbox.terminus_boxbox.terminus import Terminus


class TerminusFrozenAgent(BaseAgent):
    """Run ordinary Terminus without a Kernel or reviewer lifecycle."""

    SUPPORTS_RESUME = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        unsupported = {"harness_source", "harness_revision"} & kwargs.keys()
        if unsupported:
            raise ValueError(
                "Terminus Frozen uses the installed harness; unsupported options: "
                + ", ".join(sorted(unsupported))
            )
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
        self._runtime_kwargs = runtime_kwargs
        self._runtime: Terminus | None = None

    @staticmethod
    def name() -> str:
        return "terminus-frozen"

    def version(self) -> str:
        return "1.0.0"

    @property
    def runtime(self) -> Terminus:
        if self._runtime is None:
            raise RuntimeError("Terminus Frozen setup has not completed")
        return self._runtime

    async def setup(self, environment: BaseEnvironment) -> None:
        runtime = Terminus(**self._runtime_kwargs)
        await runtime.setup(environment)
        self._runtime = runtime

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        context.metadata = {
            **(context.metadata or {}),
            "perfrace_verification_requested": False,
        }
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.runtime.set_task_instruction(instruction)
        await self.resume(instruction, environment, context)

    async def resume(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        context.metadata = {
            **(context.metadata or {}),
            "perfrace_verification_requested": False,
        }
        self.runtime.configure_completion("submit")
        await self.runtime.ensure_agent_session()
        await self.runtime.run(instruction, environment, context)
        completion = (context.metadata or {}).get("completion_tool")
        if completion is not None and completion != "submit":
            raise RuntimeError(
                f"Terminus Frozen runtime reported an unavailable completion tool: {completion!r}"
            )
        context.metadata = {
            **(context.metadata or {}),
            "perfrace_verification_requested": completion == "submit",
        }

    async def finalize(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
        *,
        timeout_sec: float,
    ) -> None:
        """Deliver within the remaining budget; zero budget requires no model work."""
        context.metadata = {
            **(context.metadata or {}),
            "perfrace_verification_requested": False,
        }
        if timeout_sec <= 0:
            return
        async with asyncio.timeout(timeout_sec):
            self.runtime.configure_completion(None)
            await self.runtime.ensure_agent_session()
            await self.runtime.run(
                f"{instruction}\n\nLeave the best candidate clean and coherent, then "
                "finish with a concise textual handoff. Do not request another evaluation.",
                environment,
                context,
            )
            completion = (context.metadata or {}).get("completion_tool")
            if completion is not None:
                raise RuntimeError(
                    f"Terminus Frozen runtime reported an unavailable completion tool: {completion!r}"
                )
