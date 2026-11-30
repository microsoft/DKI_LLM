"""Patch-application agent for PerfRace's ``--patch`` (submission replay) runs.

Applies a fixed, already-known git patch to the agent-editable workspace
instead of running an LLM-backed optimizer. Registered as a job-global
candidate agent (``AgentConfig(import_path=..., kwargs={"patches_by_instance":
...}, scale_with_attempts=False)``) alongside the
unconditional ``nop`` baseline -- Harbor gives every trial its own agent
identity for free, so a ``PatchAgent`` trial never gets confused with the
``nop`` trial for the same task, the way a job-global ``VerifierConfig``
cannot tell them apart.

Patch application runs in the active task's Harbor ``[environment].workdir``.
Every PerfRace instance declares that setting as its primary project root,
and a submission patch must modify only paths relative to that root.

``environment.environment_name`` is the only per-task identity available
inside an agent (Harbor sets it to ``Task.short_name`` -- the task's
``[task].name`` without its org prefix, or the task directory name when a
task declares no ``[task]`` table at all). Every PerfRace instance's
``[task].name`` follows ``"perfrace/<directory-name>"``, so
``short_name == directory name == submission.py``'s ``instance_id``, and
``patches_by_instance`` (built by ``submission.py::load_submission_patches``,
keyed by that same ``instance_id``) can be looked up directly.
"""

from __future__ import annotations

import shlex
from pathlib import Path

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

CONTAINER_PATCH_PATH = "/tmp/perfrace-submission.patch"


class PatchAgent(BaseAgent):
    """Apply one task's submission patch to its agent-editable workspace."""

    def __init__(
        self,
        *args,
        patches_by_instance: dict[str, str] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._patches_by_instance = dict(patches_by_instance or {})

    @staticmethod
    def name() -> str:
        return "patch"

    def version(self) -> str | None:
        return "0.1"

    async def setup(self, environment: BaseEnvironment) -> None:
        pass

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        instance_id = environment.environment_name
        patch_path = self._patches_by_instance.get(instance_id)
        if patch_path is None:
            raise FileNotFoundError(
                f"No submission patch configured for task {instance_id!r}; "
                "the submission's predictions.jsonl must cover every task in this job."
            )

        await environment.upload_file(Path(patch_path), CONTAINER_PATCH_PATH)
        result = await environment.exec(command=f"git apply {shlex.quote(CONTAINER_PATCH_PATH)}")

        self.logs_dir.mkdir(parents=True, exist_ok=True)
        (self.logs_dir / "return-code.txt").write_text(str(result.return_code))
        if result.stdout:
            (self.logs_dir / "stdout.txt").write_text(result.stdout)
        if result.stderr:
            (self.logs_dir / "stderr.txt").write_text(result.stderr)
        if result.return_code != 0:
            raise RuntimeError(
                f"Failed to apply submission patch for {instance_id!r}: "
                f"{result.stdout or ''}{result.stderr or ''}"
            )
