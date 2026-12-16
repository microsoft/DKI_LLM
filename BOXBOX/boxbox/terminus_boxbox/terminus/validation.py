"""Run candidate harness experiments inside the existing task container."""

from __future__ import annotations

import asyncio
import json
import os
import pwd
import shlex
import shutil
import signal
import tempfile
from pathlib import Path
from typing import Any, Self
from uuid import uuid4

from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.models.agent.context import AgentContext
from harbor.models.task.config import EnvironmentConfig
from harbor.models.trial.paths import TrialPaths

from . import Terminus
from .tmux_session import TmuxSession


def runtime_kwargs(logs_dir: Path) -> dict[str, Any]:
    """Use the review's model settings and container-facing Gateway credentials."""
    config = json.loads(os.environ["HARNESS_MODEL_CONFIG"])
    return {
        **config,
        "api_base": os.environ["LLM_BASE_URL"],
        "llm_kwargs": {**config.get("llm_kwargs", {}), "api_key": os.environ["LLM_API_KEY"]},
        "logs_dir": logs_dir,
        "record_terminal_session": False,
    }


class LocalAgent:
    """Run the editable runtime with a private session in a LocalEnvironment.

    Calls to run() retain conversation and shell state. Each call returns its
    AgentContext and writes runtime logs to a separate numbered directory.
    The environment is owned by the caller; closing the agent stops its session.
    """

    def __init__(self, environment: LocalEnvironment, **runtime_options: Any) -> None:
        self.environment = environment
        self._session_name = f"local-agent-{uuid4().hex}"
        self.logs_dir = environment.trial_paths.agent_dir / self._session_name
        self.logs_dir.mkdir(parents=True)
        self.runtime = Terminus(**(runtime_kwargs(self.logs_dir) | runtime_options))
        self._run_number = 0

    async def __aenter__(self) -> Self:
        if self.runtime._session is not None:
            raise RuntimeError("LocalAgent is already started")
        try:
            await self.runtime.setup(
                self.environment,
                session_name=self._session_name,
                terminal_log_dir=self.logs_dir,
            )
        except BaseException:
            await self._close()
            raise
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> None:
        await self._close()

    @property
    def session(self) -> TmuxSession:
        """Return the live terminal used by this local agent."""
        if self.runtime._session is None:
            raise RuntimeError("Start LocalAgent before accessing its session")
        return self.runtime._session

    async def _close(self) -> None:
        if self.runtime._session is None:
            return
        session = self.runtime.release_session()
        async with asyncio.timeout(10):
            try:
                await session.stop()
            finally:
                await self.environment.exec(
                    f"tmux kill-session -t {shlex.quote(self._session_name)} "
                    "2>/dev/null || true",
                    timeout_sec=5,
                )

    async def run(self, instruction: str) -> AgentContext:
        """Execute a real runtime segment and preserve its logs, including on failure."""
        if self.runtime._session is None:
            raise RuntimeError("Start LocalAgent before running it")
        self._run_number += 1
        self.runtime.logs_dir = self.logs_dir / f"{self._run_number:04d}"
        self.runtime.logs_dir.mkdir()
        if self.runtime._task_instruction is None:
            self.runtime.set_task_instruction(instruction)
        context = AgentContext()
        await self.runtime.run(instruction, self.environment, context)
        return context


class LocalEnvironment(BaseEnvironment):
    """Execute as the current user with experiment-owned processes and tmux.

    This reuses the container's filesystem and network policy. It neither creates
    a sandbox nor switches users. The async context manager keeps experiment
    files and logs, and stops its processes and private tmux server on exit.
    """

    def __init__(self, directory: Path) -> None:
        directory = directory.resolve()
        super().__init__(
            environment_dir=directory,
            environment_name="harness-validation",
            session_id=directory.name,
            trial_paths=TrialPaths(trial_dir=directory),
            task_env_config=EnvironmentConfig(workdir=str(directory / "workspace")),
        )
        self.default_user = os.geteuid()
        self._process_groups: set[int] = set()
        self._terminal: tempfile.TemporaryDirectory | None = None

    @staticmethod
    def type() -> str:
        return "local-validation"

    def _validate_definition(self) -> None:
        pass

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> None:
        await self.stop()

    async def start(self, force_build: bool = False) -> None:
        if force_build:
            raise ValueError("Local validation uses the existing container")
        if self._terminal is not None:
            raise RuntimeError("Local validation is already running")
        self.trial_paths.mkdir()
        Path(self.task_env_config.workdir).mkdir(parents=True, exist_ok=True)
        # A short path fits Unix socket limits even when experiment paths are long.
        self._terminal = tempfile.TemporaryDirectory(prefix="harness-tmux-")

    @staticmethod
    def _kill(group: int) -> None:
        try:
            os.killpg(group, signal.SIGKILL)
        except ProcessLookupError:
            pass

    async def stop(self, delete: bool = False) -> None:
        if self._terminal is None:
            return
        for group in self._process_groups:
            self._kill(group)
        self._process_groups.clear()
        try:
            # TMUX_TMPDIR selects only this experiment's server.
            if shutil.which("tmux"):
                await self.exec("tmux kill-server", timeout_sec=5)
        finally:
            self._terminal.cleanup()
            self._terminal = None
        if delete:
            shutil.rmtree(self.trial_paths.trial_dir)

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        if self._terminal is None:
            raise RuntimeError("Start LocalEnvironment before executing commands")
        requested = self._resolve_user(user)
        if isinstance(requested, str):
            requested = int(requested) if requested.isdecimal() else pwd.getpwnam(requested).pw_uid
        if requested is not None and requested != os.geteuid():
            raise PermissionError("Local validation cannot switch users")
        variables = {**os.environ, **(self._merge_env(env) or {})}
        variables.pop("TMUX", None)
        variables["TMUX_TMPDIR"] = self._terminal.name
        process = await asyncio.create_subprocess_exec(
            "/bin/bash", "-c", command,
            cwd=cwd or self.task_env_config.workdir,
            env=variables,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        self._process_groups.add(process.pid)
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout_sec)
            return ExecResult(
                stdout=stdout.decode(errors="replace"),
                stderr=stderr.decode(errors="replace"),
                return_code=process.returncode,
            )
        except BaseException:
            self._kill(process.pid)
            await process.wait()
            raise
        finally:
            # Background work may outlive its launching shell; keep it until stop().
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                self._process_groups.discard(process.pid)

    def _path(self, path: str) -> Path:
        return Path(self.task_env_config.workdir) / path

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        target = self._path(target_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(shutil.copy2, source_path, target)

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        source = self._path(source_path)
        target = Path(target_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        # Local recordings can already be at their destination.
        if target.exists() and source.samefile(target):
            return
        await asyncio.to_thread(shutil.copy2, source, target)

    async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
        await asyncio.to_thread(
            shutil.copytree, source_dir, self._path(target_dir),
            dirs_exist_ok=True, symlinks=True,
        )

    async def download_dir(self, source_dir: str, target_dir: Path | str) -> None:
        await asyncio.to_thread(
            shutil.copytree, self._path(source_dir), target_dir,
            dirs_exist_ok=True, symlinks=True,
        )
