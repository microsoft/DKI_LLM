"""Host orchestration for harness capture and replay."""

from __future__ import annotations

import asyncio
import json
import logging
import shlex
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from time import monotonic
from typing import Any
from uuid import uuid4

import yaml
from harbor.agents.factory import AgentFactory
from harbor.environments.docker.docker import DockerEnvironment
from harbor.environments.factory import EnvironmentFactory
from harbor.models.agent.context import AgentContext
from harbor.models.environment_type import EnvironmentType
from harbor.models.task.config import TaskConfig
from harbor.models.task.task import Task
from harbor.models.task.verifier_mode import resolve_task_verifier_mode
from harbor.models.trial.config import TaskConfig as TrialTaskConfig
from harbor.models.trial.config import TrialConfig
from harbor.models.trial.paths import TrialPaths
from harbor.tasks.client import TaskDownloadResult
from harbor.trial.network_policy import resolve_trial_network_plan

from boxbox.terminus_boxbox.kernel.lifecycle import (
    HARNESS_DIR,
    HARNESS_STATE_DIR,
    RUNTIME_STATE_NAME,
    prepare_harness_permissions,
)
from boxbox.terminus_boxbox.seed import materialize
from perfrace.debug.agent import DebugAgent, unwrap, wrap
from perfrace.debug.capture import restore
from perfrace.debug.config import DebugConfig
from perfrace.installed.terminus_boxbox import TerminusBoxBoxAgent
from perfrace.run.config import load_run
from perfrace.run.config.resources import HostResourcesConfig
from perfrace.run.runner import run as run_job
from perfrace.run.services.gateway import read_gateway_summary, run_gateway
from perfrace.run.services.resources import (
    bind_environment_cpu_lease,
    configure_host_cpu_allocator,
    get_host_cpu_allocator,
    unbind_environment_cpu_lease,
    write_cpu_compose_override,
)
from perfrace.run.snapshot_source import write_json
from perfrace.run.snapshots import command
from perfrace.run.trial import CheckpointTrial, _with_trial_gateway_env
from perfrace.run.verifier.shadow import _complete_cleanup, configure_shared_shadow_pool

logger = logging.getLogger(__name__)


def run(config: DebugConfig) -> int:
    """Prepare and execute capture or replay, returning a process exit code."""
    if config.mode == "capture":
        loaded = load_run(config.run_config)
        if not loaded.job.tasks and not loaded.job.datasets:
            raise ValueError("Capture run_config must select a task or dataset")
        if not loaded.job.agents:
            raise ValueError("Capture run_config must configure a candidate agent")
        if any(not agent.task_budget_sec for agent in loaded.job.agents):
            raise ValueError("Capture requires time-budgeted candidate agents")
        agents = [wrap(agent) for agent in loaded.job.agents]
        return run_job(replace(loaded, job=loaded.job.model_copy(update={"agents": agents})))

    gateway = config.api_gateway.resolved().model_copy(update={"log_dir": config.output_dir})
    with run_gateway(gateway) as services:
        return asyncio.run(_replay(config, gateway=services))


class RestoredTrial(CheckpointTrial):
    """Run checkpoint policy with the agent and environment prepared by replay.

    Replay owns restoration and environment cleanup. Trial owns subsequent
    agent phases, Judge feedback, accounting, and final delivery.
    """

    def __init__(
        self,
        config: TrialConfig,
        *,
        task: Task,
        agent: DebugAgent,
        environment: DockerEnvironment,
    ) -> None:
        self._restored_agent = agent
        self._restored_environment = environment
        if config.agent.task_budget_sec <= self._FINAL_DELIVERY_NOTICE_SEC:
            # A short replay spends its budget on execution without a delivery reserve.
            self._FINAL_DELIVERY_NOTICE_SEC = 0
        super().__init__(
            config,
            _task=task,
            _task_download_result=TaskDownloadResult(
                path=task.task_dir, download_time_sec=0, cached=True,
            ),
        )
        # Gateway routing already belongs to the restored environment; retain
        # its actual mounts instead of the defaults added during Trial assembly.
        self.config = config
        self._checkpoint_offset = max(
            (
                int(path.name.removeprefix("checkpoint-"))
                for path in (self.paths.trial_dir / "checkpoints").glob("checkpoint-*")
                if path.is_dir() and path.name.removeprefix("checkpoint-").isdigit()
            ),
            default=0,
        )

    def _init_agent(self) -> None:
        self.agent = self._restored_agent
        self.agent.context_id = self._id

    def _init_agent_environment(self) -> None:
        self.agent_environment = self._restored_environment
        self.agent_environment.context_id = self._id

    async def _prepare(self) -> None:
        # Agent setup and the source baseline were restored before execution.
        self.result.agent_info = self.agent.to_agent_info()

    def _iteration_name(self, index: int) -> str:
        return super()._iteration_name(self._checkpoint_offset + index)

    def _should_stop(self) -> bool:
        return self.agent.execution_state is self.agent.until

    async def _stop_agent_environment(self) -> None:
        """Leave bounded environment cleanup to the replay owner."""


def _place_logs(restored: dict, paths: TrialPaths) -> None:
    """Use Harbor's log locations without copying any later original-run files."""
    targets = {
        "/logs/agent": paths.agent_dir,
        "/logs/verifier": paths.verifier_dir,
        "/logs/artifacts": paths.host_artifact_path("main", "/logs/artifacts"),
    }
    if not any(m["target"] == "/logs/agent" for m in restored["mounts"]):
        raise ValueError("Capture has no agent log mount")
    for mount in restored["mounts"]:
        target = Path(mount["target"])
        if target == Path("/logs/model-calls.jsonl") or target.parent == Path("/logs/model-calls"):
            # Restore shared read access on the copy before its read-only bind mount.
            Path(mount["source"]).chmod(0o644)
        if destination := targets.get(mount["target"]):
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(mount["source"], destination)
            mount["source"] = str(destination)
    paths.mkdir()
    for name in ("checkpoints", "source-baseline"):
        if name in restored["evidence"]:
            destination = paths.trial_dir / name
            shutil.move(restored["evidence"][name], destination)
            restored["evidence"][name] = str(destination)


def _compose_files(
    restored: dict, manifest: dict, config: TrialConfig, output: Path
) -> list[Path]:
    """Relocate captured Compose inputs; the snapshot supplies main's files and process env."""
    roots = {
        Path(record["source"]): Path(restored["evidence"][name])
        for name, record in manifest["evidence"].items()
    }

    def relocated(path: Path) -> Path:
        for original, replacement in roots.items():
            if path.is_relative_to(original):
                result = (replacement / path.relative_to(original)).resolve(strict=True)
                if result.is_relative_to(replacement.resolve()):
                    return result
        raise ValueError(f"Compose input was not captured: {path}")

    original_task = Path(manifest["evidence"]["task"]["source"])
    task_compose = original_task / "environment/docker-compose.yaml"
    sources = list(config.environment.extra_docker_compose)
    if (Path(restored["evidence"]["task"]) / "environment/docker-compose.yaml").exists():
        sources.insert(0, task_compose)
    result = []
    for index, source in enumerate(sources):
        document = yaml.safe_load(relocated(source).read_text())
        if "include" in document:
            raise ValueError("Replay requires captured Compose inputs without external includes")
        services = document.get("services", {})
        if set(services) - {"main"}:
            raise ValueError("Capture contains only main; task sidecars cannot be replayed")
        main = dict(services.get("main") or {})
        if any(key in main for key in ("networks", "network_mode", "container_name", "extends")):
            raise ValueError("Replay cannot reuse explicit container identities or networking")
        # These are already represented by the committed image and mount archives.
        for key in ("build", "image", "volumes", "environment", "env_file", "configs", "secrets"):
            main.pop(key, None)
        security = []
        for option in main.get("security_opt", []):
            if option.startswith("seccomp=") and option != "seccomp=unconfined":
                path = Path(option.removeprefix("seccomp="))
                option = (
                    f"seccomp={relocated(path if path.is_absolute() else source.parent / path)}"
                )
            security.append(option)
        if security:
            main["security_opt"] = security
        path = output / f"compose-{index:04d}.json"
        write_json(path, {"services": {"main": main}})
        result.append(path)
    path = output / "snapshot.json"
    write_json(
        path,
        {
            "services": {
                "main": {
                    "image": restored["image_id"],
                    "pull_policy": "never",
                    "entrypoint": [],
                    "command": ["sleep", "infinity"],
                }
            }
        },
    )
    return [*result, path]


async def _apply_harness_source(
    source: Path, repository: Path, environment: DockerEnvironment, output: Path,
) -> str:
    """Commit replacement source in the restored repository and install it in the container."""
    incoming = materialize(source, output / "harness-input")
    # Keep the captured Git history and operational state while replacing source.
    preserved = {".git", ".gitignore", RUNTIME_STATE_NAME}
    for path in repository.iterdir():
        if path.name not in preserved:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
    for path in incoming.iterdir():
        if path.name not in preserved:
            target = repository / path.name
            if path.is_dir():
                shutil.copytree(path, target)
            else:
                shutil.copy2(path, target)
    await command("git", "-C", str(repository), "add", "-A")
    patch = await command("git", "-C", str(repository), "diff", "--cached", "--binary")
    (output / "harness-change.patch").write_text(patch)
    if patch:
        await command(
            "git", "-C", str(repository), "-c", "user.name=PerfRace debug",
            "-c", "user.email=debug@perfrace.local", "commit", "-qm", "Apply replay harness source",
        )
    commit = (await command("git", "-C", str(repository), "rev-parse", "HEAD")).strip()
    bundle = output / "harness.bundle"
    await command("git", "-C", str(repository), "bundle", "create", str(bundle), "HEAD")
    remote = f"{HARNESS_STATE_DIR}/replay-harness.bundle"
    await environment.upload_file(source_path=bundle, target_path=remote)
    installed = await environment.exec(
        f"git fetch {shlex.quote(remote)} HEAD && git reset --hard {shlex.quote(commit)}",
        cwd=HARNESS_DIR, user=environment.default_user, timeout_sec=120,
    )
    if installed.return_code != 0:
        raise RuntimeError(installed.stderr or installed.stdout or "Failed to install replay harness")
    return commit


async def _replay(replay: DebugConfig, *, gateway: dict[str, Any]) -> int:
    """Restore a review and run to its requested stopping state."""
    if replay.mode != "replay":
        raise ValueError("Replay requires mode: replay")
    budget = replay.task_budget_sec
    if budget is None:
        raise ValueError("Replay requires an explicit task_budget_sec")
    for name in (
        "host_gateway_base_url",
        "container_gateway_base_url",
        "gateway_secret",
        "gateway_log_dir",
    ):
        if not gateway.get(name):
            raise ValueError(f"Replay requires gateway service setting: {name}")
    output = (replay.output_dir / "replay").resolve()
    output.mkdir(parents=True, exist_ok=False)
    session = f"replay-{uuid4().hex}"
    session_id = f"{session}__agent"
    paths = TrialPaths(trial_dir=output / session)
    result: dict[str, Any] = {
        "source": str(replay.source),
        "until": replay.until,
        "session_id": session_id,
        "task_budget_sec": budget,
        "status": "failed",
        "state": None,
        "errors": [],
        "limitations": ["Processes and shell-local state were not restored."],
    }
    agent = environment = lease = trial = None
    context = AgentContext()
    stage = "restore"
    started = monotonic()
    try:
        restored = await restore(replay.source, output / "restored")
        manifest = json.loads((replay.source / "manifest.json").read_text())
        state = restored["state"]
        config = TrialConfig.model_validate(state["trial_config"])
        config = config.model_copy(update={"agent": unwrap(config.agent)})
        task = TaskConfig.model_validate(state["task_config"])
        if config.agent.import_path != "perfrace.installed.terminus_boxbox:TerminusBoxBoxAgent":
            raise ValueError("Review replay requires a TerminusBoxBox capture")
        if not config.agent.model_name:
            raise ValueError("Capture has no model configuration")
        if config.environment.type != EnvironmentType.DOCKER or config.environment.import_path:
            raise ValueError("Review replay requires the standard Docker environment")
        _place_logs(restored, paths)
        compose = output / "compose"
        compose.mkdir()
        overlays = _compose_files(restored, manifest, config, compose)
        config = config.model_copy(
            update={
                "trial_name": session,
                "trials_dir": paths.trial_dir.parent,
                "agent": config.agent.model_copy(update={"task_budget_sec": budget, "skills": []}),
                "environment": config.environment.model_copy(
                    update={
                        "mounts": [],
                        "extra_docker_compose": overlays,
                        "env": {},
                        "delete": False,
                    }
                ),
                "verifier": config.verifier.model_copy(
                    update={"kwargs": {**config.verifier.kwargs, **gateway}}
                ),
            }
        )
        config = _with_trial_gateway_env(config)
        # Historical calls stay at their original paths. New calls have a fresh
        # session/file and are the only calls included by its gateway summary.
        calls_mount = config.environment.mounts[-1]
        calls_mount["target"] = f"/logs/model-calls/{session_id}.jsonl"
        mounts = [*restored["mounts"], calls_mount]
        config = config.model_copy(update={
            "environment": config.environment.model_copy(update={"mounts": mounts}),
        })
        result["model_calls"] = calls_mount["source"]
        plan = resolve_trial_network_plan(
            task, config.agent, config.environment, None,
            verifier_mode=resolve_task_verifier_mode(task),
        )
        phase_policies = [plan.agent_phase]
        if plan.verifier_env_baseline is None:
            phase_policies.append(plan.verifier_phase)
        definition = output / "environment"
        definition.mkdir()
        environment = EnvironmentFactory.create_environment_from_config(
            config=config.environment,
            environment_dir=definition,
            environment_name=session,
            session_id=f"{session}__env",
            trial_paths=paths,
            task_env_config=task.environment.model_copy(
                update={"docker_image": restored["image_id"], "env": {}}
            ),
            mounts=mounts,
            network_policy=plan.agent_env_baseline,
            phase_network_policies=phase_policies,
            keep_containers=False,
        )
        stage = "environment"
        resources = replay.host_resources or HostResourcesConfig()
        configure_host_cpu_allocator(resources.enabled, lock_dir=resources.lock_dir)
        # One replay owns one trial; serialize measurements within its resources.
        configure_shared_shadow_pool(1)
        allocator = get_host_cpu_allocator()
        if allocator is not None and environment.effective_cpus is not None:
            lease = await allocator.acquire(environment.effective_cpus)
            bind_environment_cpu_lease(environment, lease)
            environment.extra_docker_compose_paths.append(
                write_cpu_compose_override(
                    output / "cpu-resources.json",
                    lease,
                    compose_paths=environment._docker_compose_paths,
                    trial_dir=output,
                )
            )
        async with asyncio.timeout(task.environment.build_timeout_sec):
            await environment.start(force_build=False)
        stage = "agent"
        async with asyncio.timeout(config.agent.override_setup_timeout_sec or 300):
            with environment.with_default_user(task.agent.user):
                await prepare_harness_permissions(environment)
                repository = output / "harness-repository"
                await environment.download_dir(source_dir=HARNESS_DIR, target_dir=repository)
                commit = state["agent"]["active_commit"]
                head = await command("git", "-C", str(repository), "rev-parse", "HEAD^{commit}")
                if head.strip() != commit:
                    raise ValueError("Restored harness HEAD differs from the saved runtime")
                if replay.harness_source is not None:
                    result["harness"] = {
                        "source": str(replay.harness_source), "captured_commit": commit,
                        "patch": str(output / "harness-change.patch"),
                        "bundle": str(output / "harness.bundle"),
                    }
                    commit = await _apply_harness_source(
                        replay.harness_source, repository, environment, output,
                    )
                    result["harness"]["starting_commit"] = commit
                    # The saved trap still identifies the original triggering runtime.
                    state["agent"] = {
                        **state["agent"], "active_commit": commit, "confirmed_commit": commit,
                    }
                source = materialize(repository, output / "harness", revision=commit)
                config = config.model_copy(update={"agent": wrap(config.agent, until=replay.until)})
                agent = AgentFactory.create_agent_from_config(config.agent, logs_dir=paths.agent_dir)
                if not isinstance(agent, DebugAgent) or not isinstance(agent.agent, TerminusBoxBoxAgent):
                    raise TypeError("Replay requires DebugAgent around TerminusBoxBoxAgent")
                agent.session_id = session_id
                agent.restore(state["agent"], source=source)
                with environment.scoped_exec_env(agent.extra_env):
                    await agent.setup(environment)
        task_dir = Path(restored["evidence"]["task"])
        restored_task = Task(task_dir, disable_verification=config.verifier.disable)
        restored_task.config = task
        config = config.model_copy(update={
            "task": TrialTaskConfig(path=task_dir, source=config.task.source),
            "extra_instruction_paths": [],
        })
        trial = RestoredTrial(
            config, task=restored_task, agent=agent, environment=environment,
        )
        result["trial_result"] = str(trial.paths.result_path)

        stage = "trial"
        execution_started = monotonic()
        try:
            trial_result = await trial.run()
            if trial_result.exception_info is not None:
                raise RuntimeError(trial_result.exception_info.exception_message)
        finally:
            result["execution_sec"] = monotonic() - execution_started
        if agent.execution_state.value != replay.until:
            raise RuntimeError(f"Replay did not reach {replay.until}")
        result["status"] = "completed"
    except BaseException as error:
        result["status"] = "cancelled" if isinstance(error, asyncio.CancelledError) else "failed"
        result["errors"].append(
            {"stage": stage, "type": type(error).__name__, "message": str(error)}
        )
        if not isinstance(error, Exception):
            raise
        logger.error("Replay failed during %s: %s", stage, error)
    finally:

        async def finish() -> None:
            if agent is not None:
                result["state"] = agent.execution_state.value
                result["trap"] = asdict(agent.trap) if agent.trap is not None else None
            if trial is not None and trial._result is not None:
                for step in reversed(trial.result.step_results or []):
                    if step.agent_result is not None:
                        result["agent_context"] = step.agent_result.model_dump(mode="json")
                        break
            result.setdefault("agent_context", context.model_dump(mode="json"))
            try:
                if environment is not None:
                    # down without --rmi/--volumes keeps the capture's image;
                    # every captured data volume is an independent bind mount.
                    await asyncio.wait_for(environment.stop(delete=False), 60)
            except Exception as error:  # noqa: BLE001 -- Persist cleanup failure and still collect usage.
                result["errors"].append(
                    {"stage": "cleanup", "type": type(error).__name__, "message": str(error)}
                )
                if result["status"] != "cancelled":
                    result["status"] = "failed"
                if lease is not None:
                    lease.quarantine()
            finally:
                if lease is not None:
                    unbind_environment_cpu_lease(environment)
                    await lease.release()
            try:
                result["usage"] = await read_gateway_summary(
                    gateway["host_gateway_base_url"], session_id
                )
            except Exception as error:  # noqa: BLE001 -- Keep execution evidence when accounting fails.
                result["errors"].append(
                    {"stage": "usage", "type": type(error).__name__, "message": str(error)}
                )
                if result["status"] != "cancelled":
                    result["status"] = "failed"
            result["elapsed_sec"] = monotonic() - started
            write_json(output / "result.json", result)

        await _complete_cleanup(finish())
    return 0 if result["status"] == "completed" else 1
