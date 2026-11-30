"""PerfRace-owned multi-checkpoint trial.

Runs agent checkpoints against one task instance inside a single, persistent
container. ``AgentConfig.task_budget_sec`` is the shared budget in seconds: agent turns and
official verification share work time equal to that value times the task's
resolved agent timeout. It does not limit how many times the agent may return.
When the fixed agent budget reaches its final five minutes, the current turn
may finish naturally before one delivery reminder is sent. All agent turns
still share the same hard deadline.

The budget multiplier comes from run-config data
(``AgentConfig.task_budget_sec``, a PerfRace local patch to ``vendor/harbor``
-- see ``Trial.create()``), so a plain task instance can be evaluated this
way with zero changes to its own ``task.toml``.

``CheckpointTrial`` subclasses ``Trial`` directly, archiving each
checkpoint's output under its own ``checkpoints/<name>/`` directory, and
reuses ``Trial``'s generic phase methods (``_run_agent_phase``,
``_collect_artifacts_phased``,
``_sync_agent_output``, ``_upload_agent_logs``, ``_stop_agent_environment``)
for the agent/verify work itself.

Agent session files and cumulative logs stay in the trial's ``agent/``
directory. Checkpoints snapshot ``trajectory*.json`` files, preserving their
relative paths, so later agent turns cannot overwrite earlier trajectories.

Every checkpoint's verify step instantiates the run config's own
``[verifier].import_path`` (``PerfRaceVerifier``) via
``_verify_checkpoint()``, so build/correctness/performance are always
measured by the instance's own ``tests/test.sh``.

Verification work includes image preparation, the verifier invocation, source
capture, image cleanup, and output archiving. The trial owns the evaluation
image through source capture and cleanup.

``_run()`` passes the task's real ``instruction.md`` to the first checkpoint.
After each verification, it converts that checkpoint's archived
``measurement.json`` into textual continuation guidance and passes the text as
the next resumed instruction. Agents therefore consume verifier feedback
without depending on PerfRace's measurement schema.
Ordinary successful returns without an explicit verification request instead
receive a continuation prompt, without invoking the verifier.
"""

from __future__ import annotations

import asyncio
import json
import math
import shutil
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Any, Coroutine, cast, override

from harbor.environments.docker.docker import DockerEnvironment
from harbor.models.agent.context import AgentContext
from harbor.models.task.task import Task
from harbor.models.trial.config import TrialConfig
from harbor.models.trial.result import ExceptionInfo, StepResult, TimingInfo
from harbor.models.verifier.result import VerifierResult
from harbor.tasks.client import TaskDownloadResult
from harbor.trial.errors import VerifierTimeoutError
from harbor.trial.trial import Trial
from harbor.verifier.factory import VerifierFactory

from perfrace.run.feedback import (
    continuation_guidance,
    interrupted_turn_guidance,
    unsubmitted_turn_guidance,
)
from perfrace.run.services.gateway import read_gateway_summary
from perfrace.run.services.session_identity import gateway_api_key
from perfrace.run.snapshots import SnapshotRecorder
from perfrace.run.types import Measurement
from perfrace.run.verifier import MEASUREMENT_FILENAME
from perfrace.run.verifier.shadow import (
    ImageScope,
    sanitize_image_tag,
    snapshot_image,
)


def _with_trial_gateway_env(config: TrialConfig) -> TrialConfig:
    """Route a checkpoint agent through its per-trial gateway identity."""
    verifier_kwargs = getattr(getattr(config, "verifier", None), "kwargs", {})
    base_url = verifier_kwargs.get("container_gateway_base_url")
    secret = verifier_kwargs.get("gateway_secret")
    model = getattr(config.agent, "model_name", None)
    if not isinstance(base_url, str) or not isinstance(secret, str) or not model:
        return config

    session_id = f"{config.trial_name}__agent"
    env = {
        **config.agent.env,
        "LLM_BASE_URL": f"{base_url.rstrip('/')}/v1",
        "LLM_API_KEY": gateway_api_key(session_id, model, secret=secret),
        "LLM_MODEL": model,
    }
    return config.model_copy(update={"agent": config.agent.model_copy(update={"env": env})})


@dataclass(frozen=True)
class _GatewayUsage:
    """One cumulative gateway summary used for checkpoint deltas."""

    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    requests: int
    cost_usd: float | None

    @classmethod
    def from_summary(cls, summary: dict[str, Any]) -> "_GatewayUsage":
        """Validate the cumulative counters returned by the gateway."""
        try:
            usage = cls(
                input_tokens=int(summary["input_tokens"]),
                cached_input_tokens=int(summary["cached_input_tokens"]),
                output_tokens=int(summary["output_tokens"]),
                requests=int(summary["requests"]),
                cost_usd=(
                    float(summary["cost_usd"]) if summary.get("cost_usd") is not None else None
                ),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("gateway summary has invalid usage") from exc
        numeric = (
            usage.input_tokens,
            usage.cached_input_tokens,
            usage.output_tokens,
            usage.requests,
        )
        if min(numeric) < 0 or (usage.cost_usd is not None and usage.cost_usd < 0):
            raise ValueError("gateway summary has negative usage")
        return usage

    def delta_from(self, previous: "_GatewayUsage") -> "_GatewayUsage":
        """Return usage accumulated since an earlier cumulative summary."""
        previous_cost = previous.cost_usd
        if previous_cost is None and previous.requests == 0:
            previous_cost = 0.0
        cost_usd = None
        if self.cost_usd is not None and previous_cost is not None:
            cost_usd = self.cost_usd - previous_cost
        delta = _GatewayUsage(
            input_tokens=self.input_tokens - previous.input_tokens,
            cached_input_tokens=self.cached_input_tokens - previous.cached_input_tokens,
            output_tokens=self.output_tokens - previous.output_tokens,
            requests=self.requests - previous.requests,
            cost_usd=cost_usd,
        )
        numeric = (
            delta.input_tokens,
            delta.cached_input_tokens,
            delta.output_tokens,
            delta.requests,
        )
        if min(numeric) < 0 or (delta.cost_usd is not None and delta.cost_usd < -1e-9):
            raise ValueError("gateway cumulative usage moved backwards")
        return delta


class CheckpointTrial(Trial):
    """Runs natural agent turns until their shared active-time budget expires.

    Explicit submissions are verified while budget remains; ordinary returns
    resume without evaluation. Agent-phase failures also resume without evaluating
    the partial workspace. Final delivery resumes the native agent session and is always
    followed by final scoring.
    """

    # Bounds _sync_agent_output()/_upload_agent_logs() -- copying agent
    # logs between the container and the host. A stuck docker exec here
    # has no timeout of its own and can hang indefinitely; must fail only
    # this checkpoint, not the whole trial.
    _LOG_SYNC_TIMEOUT_SEC = 300.0
    _FINAL_DELIVERY_NOTICE_SEC = 300.0
    _FINAL_DELIVERY_INSTRUCTION = (
        "Finish the current optimization run. Stop starting new work. Leave the "
        "current workspace clean and coherent, then finish."
    )

    def __init__(
        self,
        config: TrialConfig,
        *,
        _task: Task | None = None,
        _task_download_result: TaskDownloadResult,
    ):
        task_budget_sec = config.agent.task_budget_sec
        if task_budget_sec is None or not math.isfinite(task_budget_sec) or task_budget_sec <= 300:
            raise ValueError("CheckpointTrial requires finite task_budget_sec > 300")
        config = _with_trial_gateway_env(config)
        super().__init__(
            config,
            _task=_task,
            _task_download_result=_task_download_result,
        )
        verifier_kwargs = getattr(getattr(config, "verifier", None), "kwargs", {})
        host_gateway_base_url = verifier_kwargs.get("host_gateway_base_url")
        self._host_gateway_base_url = (
            host_gateway_base_url.rstrip("/")
            if isinstance(host_gateway_base_url, str)
            else None
        )
        trial_name = getattr(config, "trial_name", "")
        self._gateway_session_id = f"{trial_name}__agent" if trial_name else ""
        self._pending_gateway_usage: _GatewayUsage | None = None
        if (
            self._agent_timeout_sec is None
            or not math.isfinite(self._agent_timeout_sec)
            or self._agent_timeout_sec <= 0
        ):
            raise ValueError("CheckpointTrial requires a finite positive agent timeout")
        self._total_agent_budget_sec = float(task_budget_sec)
        if self._total_agent_budget_sec <= self._FINAL_DELIVERY_NOTICE_SEC:
            raise ValueError(
                "CheckpointTrial total agent budget must exceed its final delivery notice"
            )
        if not self.agent.SUPPORTS_RESUME:
            raise ValueError(
                f"Agent '{self.agent.name()}' does not support resume; "
                "cannot run a time-budgeted checkpoint trial"
            )
        if not callable(getattr(self.agent, "finalize", None)):
            raise ValueError(f"Agent '{self.agent.name()}' does not support final delivery")
        if not isinstance(self.agent_environment, DockerEnvironment):
            raise ValueError("CheckpointTrial requires Docker")
        self._snapshot_recorder = SnapshotRecorder(
            task_dir=self.task.task_dir,
            environment=self.agent_environment,
            trial_dir=self.paths.trial_dir,
            task_checksum=self.task.checksum,
            logger=self.logger,
        )

    @override
    async def _setup_agent(self) -> None:
        await self._snapshot_recorder.initialize()
        await super()._setup_agent()

    # -- checkpoint path helpers ------------------------------------------------
    # Own archiving layout under "checkpoints/<name>/", distinct from
    # Harbor's own "steps/<name>/" (TrialPaths.step_dir()).

    def _checkpoint_dir(self, name: str) -> Path:
        return self.paths.trial_dir / "checkpoints" / name

    def _checkpoint_verifier_dir(self, name: str) -> Path:
        return self._checkpoint_dir(name) / "verifier"

    def _checkpoint_agent_dir(self, name: str) -> Path:
        return self._checkpoint_dir(name) / "agent"

    def _checkpoint_artifacts_dir(self, name: str) -> Path:
        return self._checkpoint_dir(name) / "artifacts"

    def _checkpoint_resumes(self, index: int) -> bool:
        return index > 1

    def _iteration_name(self, index: int) -> str:
        return f"checkpoint-{index:02d}"

    async def _read_agent_gateway_usage(self) -> _GatewayUsage | None:
        """Read cumulative audited usage for this trial's agent session."""
        if self._host_gateway_base_url is None:
            return None
        summary = await read_gateway_summary(
            self._host_gateway_base_url,
            self._gateway_session_id,
        )
        if summary.get("session_id") != self._gateway_session_id:
            raise ValueError(
                "gateway summary session mismatch: "
                f"expected {self._gateway_session_id!r}, "
                f"got {summary.get('session_id')!r}"
            )
        return _GatewayUsage.from_summary(summary)

    async def _begin_checkpoint_token_accounting(self) -> None:
        """Capture the starting gateway counter for the next verified workspace."""
        if self._pending_gateway_usage is not None:
            return
        self._pending_gateway_usage = await self._read_agent_gateway_usage()

    async def _settle_checkpoint_token_accounting(self, step_result: StepResult) -> None:
        """Overwrite checkpoint token fields with the audited gateway delta."""
        before = self._pending_gateway_usage
        if before is None:
            return
        after = await self._read_agent_gateway_usage()
        if after is None:
            raise RuntimeError("gateway became unavailable during checkpoint accounting")
        delta = after.delta_from(before)
        context = step_result.agent_result or AgentContext()
        context.n_input_tokens = delta.input_tokens
        context.n_cache_tokens = delta.cached_input_tokens
        context.n_output_tokens = delta.output_tokens
        context.cost_usd = max(delta.cost_usd, 0.0) if delta.cost_usd is not None else None
        metadata = dict(context.metadata or {})
        metadata["token_accounting"] = {
            "source": "token-proxy",
            "requests": delta.requests,
        }
        context.metadata = metadata
        step_result.agent_result = context
        self._pending_gateway_usage = None

    def _clear_agent_reported_token_usage(self, step_result: StepResult) -> None:
        """Reserve token fields for gateway accounting when the gateway is enabled."""
        if self._host_gateway_base_url is None or step_result.agent_result is None:
            return
        step_result.agent_result.n_input_tokens = None
        step_result.agent_result.n_cache_tokens = None
        step_result.agent_result.n_output_tokens = None
        step_result.agent_result.cost_usd = None

    async def _run_log_sync(
        self, coro: Coroutine[Any, Any, None], *, step_result: StepResult
    ) -> None:
        """Run ``_sync_agent_output()``/``_upload_agent_logs()`` under
        ``_LOG_SYNC_TIMEOUT_SEC``, recording (not raising) a timeout or
        any other failure -- an existing exception on ``step_result``
        (from the agent phase) is kept, not overwritten.
        """
        try:
            await asyncio.wait_for(coro, timeout=self._LOG_SYNC_TIMEOUT_SEC)
        except Exception as exc:
            if step_result.exception_info is None:
                step_result.exception_info = ExceptionInfo.from_exception(exc)

    # -- reset helpers (mirrors MultiStepTrial's own intent, own paths) --------

    async def _reset_agent_logs_for_checkpoint(self, *, resume: bool) -> None:
        if self.agent_environment.capabilities.mounted:
            return
        # A resumed checkpoint continues the previous checkpoint's session,
        # which lives under the agent dir -- must survive, not be emptied.
        if resume:
            return
        await self.agent_environment.empty_dirs(
            [self.agent_env_paths.agent_dir],
            chmod=True,
        )

    async def _reset_shared_verifier_dirs_for_checkpoint(self) -> None:
        await self.agent_environment.empty_dirs(
            [self.agent_env_paths.verifier_dir],
            chmod=True,
        )
        await self.agent_environment.empty_dirs(
            [self.agent_env_paths.tests_dir],
            chmod=False,
        )

    def _archive_checkpoint_outputs(self, name: str) -> None:
        self._artifact_handler.move_dir_contents(
            self.paths.verifier_dir, self._checkpoint_verifier_dir(name)
        )
        # Copy only trajectories: native logs and session files belong to the
        # live trial, including after final delivery. Real copies keep snapshots
        # independent of files the next agent turn may rewrite.
        for source in sorted(self.paths.agent_dir.rglob("trajectory*.json")):
            if not source.is_file():
                continue
            destination = self._checkpoint_agent_dir(name) / source.relative_to(
                self.paths.agent_dir
            )
            try:
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
            except (OSError, shutil.Error) as exc:
                self.logger.warning(
                    "Checkpoint %r: failed to snapshot trajectory %s; "
                    "live agent files are unchanged: %s",
                    name,
                    source,
                    exc,
                )
        try:
            self._artifact_handler.move_dir_contents_preserving(
                self.paths.artifacts_dir,
                self._checkpoint_artifacts_dir(name),
                preserve_dirs=[self._main_artifacts_mount_dir],
            )
        except (OSError, shutil.Error) as exc:
            self.logger.warning(f"Checkpoint {name!r}: failed to archive the artifacts dir: {exc}")

    # -- checkpoint measurement -------------------------------------------

    def _checkpoint_measurement(self, name: str) -> Measurement | None:
        """Read and parse this checkpoint's own archived measurement.json
        into a Measurement. Returns None if it's missing or invalid.
        """
        report_path = self._checkpoint_verifier_dir(name) / MEASUREMENT_FILENAME
        try:
            text = report_path.read_text(encoding="utf-8")
        except OSError:
            return None
        try:
            return Measurement.model_validate(json.loads(text))
        except ValueError:
            return None

    async def _run_agent_iteration(
        self,
        *,
        name: str,
        instruction: str,
        timeout_sec: float | None,
        resume: bool,
    ) -> tuple[StepResult, bool, float]:
        step_result = StepResult(step_name=name)
        step_results = self.result.step_results
        if step_results is None:
            raise RuntimeError("Agent iteration requires initialized step results")
        step_results.append(step_result)
        self._checkpoint_dir(name).mkdir(parents=True, exist_ok=True)
        await self._reset_agent_logs_for_checkpoint(resume=resume)
        await self._begin_checkpoint_token_accounting()

        succeeded = True
        started = asyncio.get_running_loop().time()
        try:
            await self._run_agent_phase(
                target=step_result,
                instruction=instruction,
                timeout_sec=timeout_sec,
                user=self.task.config.agent.user,
                resume=resume,
            )
        except Exception as exc:
            succeeded = False
            step_result.exception_info = ExceptionInfo.from_exception(exc)
        finally:
            elapsed_sec = asyncio.get_running_loop().time() - started
            self._clear_agent_reported_token_usage(step_result)
            await self._run_log_sync(
                self._sync_agent_output(step_result),
                step_result=step_result,
            )
        await self._run_log_sync(
            self._upload_agent_logs(),
            step_result=step_result,
        )
        return step_result, succeeded, elapsed_sec

    def _record_verifier_failure(self, name: str, step_result: StepResult, exc: Exception) -> None:
        if isinstance(exc, TimeoutError):
            exc = VerifierTimeoutError(
                f"Verifier execution timed out after {self._verifier_timeout_sec} seconds"
            )
        if step_result.exception_info is None:
            step_result.exception_info = ExceptionInfo.from_exception(exc)
        self.logger.warning("Checkpoint %s verification failed: %s", name, exc)

    async def _verify_checkpoint(
        self,
        *,
        timeout_sec: float,
        step_name: str,
        image_scope: ImageScope,
    ) -> VerifierResult:
        """Invoke the configured verifier within the trial's phase policies.

        The enclosing iteration enforces the deadline and owns the image;
        the invocation-local scope never enters the serialized job config.
        """
        plan = self._network_plan(None)
        with self.agent_environment.with_default_user(self.task.config.verifier.user):
            verifier = VerifierFactory.create_verifier_from_config(
                self.config.verifier,
                task=self.task,
                trial_paths=self.paths,
                environment=self.agent_environment,
                override_env=self.config.verifier.env or None,
                logger=self.logger,
                step_name=step_name,
                verifier_timeout_sec=timeout_sec,
                image_scope=image_scope,
            )
            async with self._phase_network_policy(
                self.agent_environment,
                baseline_policy=plan.agent_env_baseline,
                phase_policy=plan.verifier_phase,
            ):
                with self._log_context("verification", self.agent_environment, step_name):
                    return await verifier.verify()

    async def _run_budgeted_verifier_iteration(
        self,
        *,
        name: str,
        step_result: StepResult,
    ) -> tuple[float, Measurement | None]:
        """Own one evaluation image through verification, source capture, and cleanup.

        Return the full workflow's elapsed time and saved evaluation result.
        Verifier timestamps describe only the verifier invocation.
        """
        environment = cast(DockerEnvironment, self.agent_environment)
        tag = sanitize_image_tag(f"perfrace-checkpoint-{environment.session_id}-{name}")
        recorder = self._snapshot_recorder
        started = monotonic()
        # Reset/collection execute in the live container, outside its pause.
        await self._reset_shared_verifier_dirs_for_checkpoint()
        try:
            async with snapshot_image(
                environment, tag=tag, timeout_sec=self._verifier_timeout_sec
            ) as image:
                step_result.verifier = TimingInfo(started_at=self._now())
                try:
                    try:
                        async with asyncio.timeout(self._verifier_timeout_sec):
                            step_result.verifier_result = await self._verify_checkpoint(
                                timeout_sec=self._verifier_timeout_sec,
                                step_name=name,
                                image_scope=lambda _: nullcontext(image),
                            )
                    finally:
                        step_result.verifier.finished_at = self._now()
                except Exception as exc:
                    self._record_verifier_failure(name, step_result, exc)
                await recorder.capture(image, name=name)
        except Exception as exc:
            if step_result.exception_info is None:
                step_result.exception_info = ExceptionInfo.from_exception(exc)
            phase = "preparation" if step_result.verifier is None else "cleanup"
            self.logger.warning("Checkpoint %s image %s failed: %s", name, phase, exc)
            if step_result.verifier is None:
                recorder.failed(
                    self._checkpoint_dir(name) / "candidate", exc, stage="evaluation_image"
                )
        await self._collect_artifacts_phased(artifacts_dir=self.paths.artifacts_dir)
        self._archive_checkpoint_outputs(name)
        measurement = self._checkpoint_measurement(name)
        verification_sec = monotonic() - started
        self.logger.debug(
            "Checkpoint %s charged %.1fs verifier time to the shared work budget",
            name,
            verification_sec,
        )
        return verification_sec, measurement

    async def _workspace_fingerprint(self, *, name: str) -> str | None:
        """Return an optional agent-owned workspace fingerprint."""
        fingerprint_provider = getattr(self.agent, "checkpoint_fingerprint", None)
        if not callable(fingerprint_provider):
            return None
        try:
            return await fingerprint_provider(self.agent_environment)
        except Exception as exc:
            self.logger.warning(
                "Checkpoint %r workspace fingerprint failed; running verifier: %s",
                name,
                exc,
            )
            return None

    async def _reuse_checkpoint_measurement(
        self,
        *,
        name: str,
        source_name: str,
    ) -> Measurement:
        """Archive a checkpoint while reusing an identical workspace's report."""
        source = self._checkpoint_verifier_dir(source_name) / MEASUREMENT_FILENAME
        measurement = self._checkpoint_measurement(source_name)
        if measurement is None:
            raise RuntimeError(
                f"Cannot reuse missing or invalid measurement from checkpoint {source_name!r}"
            )
        destination_dir = self._checkpoint_verifier_dir(name)
        destination_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination_dir / MEASUREMENT_FILENAME)
        await self._collect_artifacts_phased(artifacts_dir=self.paths.artifacts_dir)
        self._archive_checkpoint_outputs(name)
        self.logger.info(
            "Checkpoint %r reused measurement from %r because the workspace "
            "fingerprint was unchanged",
            name,
            source_name,
        )
        return measurement

    async def _run_checkpoint_verifier(
        self,
        *,
        name: str,
        step_result: StepResult,
        fingerprint: str | None,
        last_verified_fingerprint: str | None,
        last_verified_name: str | None,
    ) -> tuple[float, Measurement | None, bool]:
        """Verify changed workspaces and reuse reports for identical ones."""
        reused = (
            fingerprint is not None
            and fingerprint == last_verified_fingerprint
            and last_verified_name is not None
        )
        if not reused:
            elapsed_sec, measurement = await self._run_budgeted_verifier_iteration(
                name=name,
                step_result=step_result,
            )
        else:
            started = monotonic()
            measurement = await self._reuse_checkpoint_measurement(
                name=name,
                source_name=last_verified_name,
            )
            # A reused score still gets the current candidate's own code and Git metadata.
            await self._snapshot_recorder.capture_current(name=name)
            elapsed_sec = monotonic() - started
        await self._settle_checkpoint_token_accounting(step_result)
        return elapsed_sec, measurement, reused

    async def _run_final_delivery(
        self,
        *,
        step_result: StepResult,
        timeout_sec: float,
    ) -> None:
        finalize = getattr(self.agent, "finalize")
        if step_result.agent_result is None:
            step_result.agent_result = AgentContext()
        if step_result.agent_execution is None:
            step_result.agent_execution = TimingInfo(started_at=self._now())
        if (
            step_result.exception_info is not None
            and step_result.exception_info.exception_type == "AgentTimeoutError"
        ):
            step_result.exception_info = None
        try:
            plan = self._network_plan()
            with self.agent_environment.with_default_user(self.task.config.agent.user):
                async with self._phase_network_policy(
                    self.agent_environment,
                    baseline_policy=plan.agent_env_baseline,
                    phase_policy=plan.agent_phase,
                ):
                    with self.agent_environment.scoped_exec_env(self.agent.extra_env):
                        with self._log_context("agent", self.agent_environment, None):
                            await asyncio.wait_for(
                                finalize(
                                    self._FINAL_DELIVERY_INSTRUCTION,
                                    self.agent_environment,
                                    step_result.agent_result,
                                ),
                                timeout=timeout_sec,
                            )
        except asyncio.TimeoutError:
            self.logger.debug(
                "Final delivery reached the shared agent deadline after %.1f seconds",
                timeout_sec,
            )
        except Exception as exc:
            if step_result.exception_info is None:
                step_result.exception_info = ExceptionInfo.from_exception(exc)
        finally:
            if step_result.agent_execution is not None:
                step_result.agent_execution.finished_at = self._now()
            self._clear_agent_reported_token_usage(step_result)
            await self._run_log_sync(
                self._sync_agent_output(step_result),
                step_result=step_result,
            )
            await self._run_log_sync(
                self._upload_agent_logs(),
                step_result=step_result,
            )

    async def _run_final_checkpoint(
        self,
        *,
        last_verified_fingerprint: str | None,
        last_verified_name: str | None,
        delivery_timeout_sec: float,
    ) -> None:
        """Run final delivery first, then score exactly the delivered workspace."""
        name = "final-delivery"
        step_result = StepResult(step_name=name)
        step_results = self.result.step_results
        if step_results is None:
            raise RuntimeError("Final checkpoint requires initialized step results")
        step_results.append(step_result)
        self._checkpoint_dir(name).mkdir(parents=True, exist_ok=True)
        await self._begin_checkpoint_token_accounting()

        if delivery_timeout_sec > 0:
            await self._run_final_delivery(
                step_result=step_result,
                timeout_sec=delivery_timeout_sec,
            )
        fingerprint = await self._workspace_fingerprint(name=name)
        _, measurement, reused = await self._run_checkpoint_verifier(
            name=name,
            step_result=step_result,
            fingerprint=fingerprint,
            last_verified_fingerprint=last_verified_fingerprint,
            last_verified_name=last_verified_name,
        )
        self._write_progress()
        record_measurement = getattr(self.agent, "record_measurement", None)
        if measurement is not None and not reused and callable(record_measurement):
            await record_measurement(measurement, self.agent_environment)

    def _write_progress(self) -> None:
        """Publish the same TrialResult schema during execution for external viewers."""
        path = self.paths.trial_dir / "progress.json"
        pending = path.with_suffix(".tmp")
        pending.write_text(self.result.model_dump_json(indent=2), encoding="utf-8")
        pending.replace(path)

    # -- main loop ---------------------------------------------------------

    @override
    async def _run(self) -> None:
        self.result.step_results = []
        prepare = getattr(self.agent, "prepare_checkpoint_trial", None)
        if callable(prepare):
            await prepare(self.agent_environment)
        instruction = self.task.instruction
        remaining_sec = self._total_agent_budget_sec
        index = 1
        last_verified_fingerprint: str | None = None
        last_verified_name: str | None = None

        while remaining_sec > self._FINAL_DELIVERY_NOTICE_SEC:
            name = self._iteration_name(index)
            budget_observer = getattr(self.agent, "set_checkpoint_budget", None)
            if callable(budget_observer):
                budget_observer(
                    total_sec=self._total_agent_budget_sec,
                    remaining_sec=remaining_sec,
                )
            step_result, succeeded, elapsed_sec = await self._run_agent_iteration(
                name=name,
                instruction=instruction,
                timeout_sec=remaining_sec,
                resume=self._checkpoint_resumes(index),
            )
            remaining_sec = max(0.0, remaining_sec - elapsed_sec)
            skip_to_final = getattr(self.agent, "checkpoint_trial_skip_to_final_checkpoint", None)
            if callable(skip_to_final) and skip_to_final() is True:
                await self._settle_checkpoint_token_accounting(step_result)
                await self._collect_artifacts_phased(artifacts_dir=self.paths.artifacts_dir)
                self._archive_checkpoint_outputs(name)
                break
            if remaining_sec <= self._FINAL_DELIVERY_NOTICE_SEC:
                # Final delivery may replace the live agent logs with its own session.
                await self._collect_artifacts_phased(artifacts_dir=self.paths.artifacts_dir)
                self._archive_checkpoint_outputs(name)
                break
            context = step_result.agent_result
            metadata = (context.metadata or {}) if context is not None else {}
            if not succeeded or metadata.get("perfrace_verification_requested") is not True:
                await self._settle_checkpoint_token_accounting(step_result)
                await self._collect_artifacts_phased(artifacts_dir=self.paths.artifacts_dir)
                self._archive_checkpoint_outputs(name)
                self._write_progress()
                instruction = (
                    unsubmitted_turn_guidance() if succeeded else interrupted_turn_guidance()
                )
                index += 1
                continue
            fingerprint = await self._workspace_fingerprint(name=name)
            (
                verifier_elapsed_sec,
                measurement,
                reused_measurement,
            ) = await self._run_checkpoint_verifier(
                name=name,
                step_result=step_result,
                fingerprint=fingerprint,
                last_verified_fingerprint=last_verified_fingerprint,
                last_verified_name=last_verified_name,
            )
            if not reused_measurement and fingerprint is not None and measurement is not None:
                last_verified_fingerprint = fingerprint
                last_verified_name = name
            remaining_sec = max(0.0, remaining_sec - verifier_elapsed_sec)
            self._write_progress()
            record_measurement = getattr(self.agent, "record_measurement", None)
            if measurement is not None and not reused_measurement and callable(record_measurement):
                await record_measurement(measurement, self.agent_environment)
            if remaining_sec <= self._FINAL_DELIVERY_NOTICE_SEC:
                break
            instruction = continuation_guidance(measurement)
            index += 1

        await self._run_final_checkpoint(
            last_verified_fingerprint=last_verified_fingerprint,
            last_verified_name=last_verified_name,
            delivery_timeout_sec=remaining_sec,
        )
        await self._stop_agent_environment()
        self.paths.cleanup_empty_mount_dirs()

    @override
    async def _recover_outputs(self) -> None:
        await self._sync_agent_output(self.result)
        await self._stop_agent_environment()
