from __future__ import annotations

import asyncio
import contextvars
import json
import shutil
import subprocess
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml
from harbor.environments.base import ExecResult
from harbor.environments.docker.docker import DockerEnvironment
from harbor.models.environment_type import EnvironmentType
from harbor.models.task.config import TaskConfig as TaskDefinition
from harbor.models.task.config import TaskOS
from harbor.models.trial.config import AgentConfig, EnvironmentConfig, TaskConfig, TrialConfig
from harbor.models.trial.paths import TrialPaths
from harbor.models.verifier.result import VerifierResult

from boxbox.terminus_boxbox import terminus
from boxbox.terminus_boxbox.kernel import ReviewResult, Trap
from boxbox.terminus_boxbox.seed import materialize
from perfrace.debug import agent as debug_agent
from perfrace.debug import capture as storage
from perfrace.debug import runner
from perfrace.debug.capture import capture_configuration
from perfrace.debug.config import load_debug
from perfrace.installed.terminus_boxbox import TerminusBoxBoxAgent
from perfrace.run.profiling import add_performance_profile
from perfrace.run.services.gateway import GatewayState
from perfrace.run.services.session_identity import decode_gateway_api_key
from perfrace.run.snapshots import command
from perfrace.run.trial import CheckpointTrial
from perfrace.run.types import Measurement, MeasurementConfig
from perfrace.run.verifier import PerfRaceVerifier, shadow


def configuration(tmp_path, **updates):
    value = {
        "mode": "replay",
        "from": str(tmp_path / "capture"),
        "until": "REVIEW_DONE",
        "task_budget_sec": 60,
        "api_gateway": {"base_url": "http://upstream.invalid/v1"},
        "host_resources": {"enabled": False},
        "output_dir": str(tmp_path / "runs/test"),
        **updates,
    }
    path = tmp_path / "replay.yaml"
    path.write_text(yaml.safe_dump(value))
    return path


def test_replay_shares_restored_call_logs_without_exposing_other_files(tmp_path):
    agent = tmp_path / "restored-agent"
    agent.mkdir()
    private = agent / "private.json"
    private.write_text("private")
    private.chmod(0o600)
    mounts = [{"source": str(agent), "target": "/logs/agent"}]
    for name, target in (
        ("original", "/logs/model-calls.jsonl"),
        ("earlier-replay", "/logs/model-calls/earlier-replay.jsonl"),
    ):
        source = tmp_path / f"{name}.jsonl"
        source.write_text(name)
        source.chmod(0o600)
        mounts.append({"source": str(source), "target": target, "read_only": True})
    paths = TrialPaths(trial_dir=tmp_path / "trial")

    runner._place_logs({"mounts": mounts, "evidence": {}}, paths)

    for mount in mounts[1:]:
        source = Path(mount["source"])
        assert source.stat().st_mode & 0o777 == 0o644
        assert source.read_text() == source.stem
        assert mount["read_only"] is True
    assert (paths.agent_dir / private.name).stat().st_mode & 0o777 == 0o600


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    live = tmp_path / "original"
    task_dir = live / "task"
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "environment/Dockerfile").write_text("FROM unit-test\n")
    task = TaskDefinition(
        agent={"user": "task-user"},
        environment={"cpus": 2, "memory_mb": 512, "workdir": "/workspace"},
    )
    (task_dir / "task.toml").write_text(task.model_dump_toml())
    (task_dir / "instruction.md").write_text("saved task")
    (task_dir / "tests").mkdir()
    (task_dir / "tests/test.sh").write_text("#!/bin/sh\nexit 0\n")
    env_config = add_performance_profile(EnvironmentConfig(type=EnvironmentType.DOCKER), live)
    config = TrialConfig(
        task=TaskConfig(path=task_dir),
        trial_name="old-trial",
        trials_dir=live,
        agent=debug_agent.wrap(
            AgentConfig(
                import_path="perfrace.installed.terminus_boxbox:TerminusBoxBoxAgent",
                model_name="unit-test",
                task_budget_sec=5400,
                override_timeout_sec=3600,
                env={"LLM_BASE_URL": "http://old.invalid/v1", "LLM_API_KEY": "old-key"},
                kwargs={"reasoning_effort": "high"},
            )
        ),
        environment=env_config,
    )
    repository = materialize(Path(terminus.__file__).parent, tmp_path / "image-repository")
    for args in (
        ["init", "-q"],
        ["add", "."],
        [
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "user.name=test",
            "commit",
            "-qm",
            "saved harness",
        ],
    ):
        subprocess.run(["git", "-C", str(repository), *args], check=True)
    commit = subprocess.check_output(
        ["git", "-C", str(repository), "rev-parse", "HEAD"], text=True
    ).strip()
    logs = live / "agent"
    original = TerminusBoxBoxAgent(logs_dir=logs, model_name="unit-test", reasoning_effort="high")
    kernel = original._kernel
    kernel.bind(commit=commit)
    runtime = kernel.active_runtime
    runtime.set_task_instruction("saved task")
    runtime._pending_chat_state = {
        "schema_version": 1,
        "messages": [
            {"role": "system", "content": runtime.system_prompt()},
            {"role": "user", "content": "saved task history"},
        ],
    }
    runtime._runtime_trap = Trap(cause="boxbox")
    asyncio.run(kernel._enter(runtime._runtime_trap, object()))
    calls = live / "calls.jsonl"
    calls.write_text(
        json.dumps(
            {
                "session_id": "old-session",
                "response_id": "old-response",
                "usage": {"input_tokens": 999},
            }
        )
        + "\n"
    )
    calls.chmod(0o600)
    engine_mounts = [
        {"Type": "bind", "Source": str(logs), "Destination": "/logs/agent", "RW": True},
        {
            "Type": "bind",
            "Source": str(calls),
            "Destination": "/logs/model-calls.jsonl",
            "RW": False,
        },
    ]

    async def commands(*args):
        if args[:2] == ("docker", "inspect"):
            return json.dumps(engine_mounts)
        if args[:3] == ("docker", "image", "inspect"):
            return "sha256:" + "a" * 64
        if args[:2] == ("docker", "commit"):
            return "sha256:" + "a" * 64
        return await command(*args)

    monkeypatch.setattr(storage, "command", commands)
    monkeypatch.setattr(storage, "_set_container_paused", AsyncMock())
    source = SimpleNamespace(resolve_service_container_id=AsyncMock(return_value="original"))
    state = {
        "agent": kernel.snapshot(),
        "trial_config": capture_configuration(config.model_dump(mode="json")),
        "task_config": task.model_dump(mode="json"),
        "task_checksum": "task",
    }
    checkpoints = live / "checkpoints/checkpoint-03/verifier"
    checkpoints.mkdir(parents=True)
    (checkpoints / "measurement.json").write_text('{"historical": true}\n')
    baseline = live / "source-baseline"
    baseline.mkdir()
    (baseline / "manifest.json").write_text('{"historical": true}\n')
    assert asyncio.run(
        storage.capture(
            source,
            tmp_path / "capture",
            state=state,
            evidence={
                "task": task_dir, "run-config": live / "perfrace/config",
                "checkpoints": live / "checkpoints", "source-baseline": baseline,
            },
        )
    )
    shutil.rmtree(live)

    loaded = load_debug(configuration(tmp_path))
    output = loaded.output_dir / "replay"
    gateway = GatewayState(
        upstream_base_url="http://upstream.invalid",
        upstream_api_key=None,
        log_dir=output.parent / "gateway",
        secret="new-secret",
    )
    services = {
        "gateway_log_dir": str(gateway.log_dir),
        "gateway_secret": gateway.secret,
        "host_gateway_base_url": "http://127.0.0.1:4000",
        "container_gateway_base_url": "http://host.docker.internal:4000",
    }
    monkeypatch.setattr(runner, "run_gateway", lambda config: nullcontext(services))
    monkeypatch.setattr(
        runner,
        "read_gateway_summary",
        AsyncMock(side_effect=lambda base, session: gateway.summary(session)),
    )
    monkeypatch.setattr("perfrace.run.trial.read_gateway_summary", runner.read_gateway_summary)
    monkeypatch.setattr(CheckpointTrial, "_collect_artifacts_phased", AsyncMock())
    monkeypatch.setattr(
        CheckpointTrial, "_run_budgeted_verifier_iteration",
        AsyncMock(side_effect=AssertionError("review replay must stop before Judge")),
    )
    environment = MagicMock(
        spec=DockerEnvironment,
        start=AsyncMock(),
        stop=AsyncMock(),
        exec=AsyncMock(return_value=ExecResult(return_code=0, stdout="1201\n1402\n")),
        upload_file=AsyncMock(),
        default_user=None,
        scoped_exec_env=lambda env: nullcontext(),
        effective_cpus=2,
        os=TaskOS.LINUX,
        capabilities=SimpleNamespace(mounted=True, docker_compose=True, dynamic_network_policy=True),
    )
    environment.with_default_user = lambda user: DockerEnvironment.with_default_user(environment, user)

    async def download(*, source_dir, target_dir):
        assert source_dir == runner.HARNESS_DIR
        shutil.copytree(repository, target_dir)

    environment.download_dir = AsyncMock(side_effect=download)

    def make_environment(**kwargs):
        environment.session_id = kwargs["session_id"]
        environment.task_env_config = kwargs["task_env_config"]
        environment.extra_docker_compose_paths = list(kwargs["config"].extra_docker_compose)
        environment._docker_compose_paths = environment.extra_docker_compose_paths
        return environment

    factory = MagicMock(side_effect=make_environment)
    monkeypatch.setattr(runner.EnvironmentFactory, "create_environment_from_config", factory)
    captured = SimpleNamespace()
    actual_create = runner.AgentFactory.create_agent_from_config

    def create(config, logs_dir):
        agent = actual_create(config, logs_dir)
        if isinstance(agent, debug_agent.DebugAgent):
            captured.wrapper = agent
            agent.run = AsyncMock(wraps=agent.run)
            agent.resume = AsyncMock(wraps=agent.resume)
            return agent
        captured.config = config
        captured.agent = agent
        agent.finalize = AsyncMock(wraps=agent.finalize)
        agent.run = AsyncMock(side_effect=AssertionError("debugger must drive steps"))
        agent.resume = AsyncMock(side_effect=AssertionError("debugger must drive steps"))
        original_restore = agent.restore

        def load(snapshot, *, source):
            original_restore(snapshot, source=source)
            current = agent._kernel.active_runtime
            captured.runtime = current
            current.setup = AsyncMock()
            current.run_until_trap = AsyncMock(
                side_effect=AssertionError("must stop before task continuation")
            )
            agent._kernel._read_candidate_commit = AsyncMock(return_value=snapshot["active_commit"])

            async def review(environment, context, **kwargs):
                assert current._task_instruction == "saved task"
                assert current.export_state().data["target"]["messages"][-1]["content"] == "saved task history"
                assert "review" not in current.export_state().data
                context.n_input_tokens = 7
                context.n_output_tokens = 3
                session, model = decode_gateway_api_key(
                    agent.extra_env["LLM_API_KEY"], secret=gateway.secret
                )
                gateway.record(
                    {
                        "session_id": session,
                        "model": model,
                        "call_id": "new-call",
                        "response_id": "new-response",
                        "status": "success",
                        "usage": {"prompt_tokens": 7, "completion_tokens": 3},
                    }
                )
                return ReviewResult()

            current.review = AsyncMock(side_effect=review)

        agent.restore = load
        return agent

    monkeypatch.setattr(runner.AgentFactory, "create_agent_from_config", create)
    return SimpleNamespace(
        loaded=loaded,
        output=output,
        services=services,
        environment=environment,
        factory=factory,
        captured=captured,
        gateway=gateway,
    )


@pytest.mark.parametrize("budget", [60, 600])
def test_replay_runs_saved_review_with_new_usage_and_independent_files(experiment, budget):
    e = experiment
    e.loaded = e.loaded.model_copy(update={"task_budget_sec": budget})
    assert runner.run(e.loaded) == 0
    result = json.loads((e.output / "result.json").read_text())
    assert result["status"] == "completed"
    e.captured.wrapper.run.assert_awaited_once()
    e.captured.wrapper.resume.assert_not_awaited()
    e.captured.agent.finalize.assert_not_awaited()
    trial_path = Path(result["trial_result"])
    trial_result = json.loads(trial_path.read_text())
    assert trial_result["exception_info"] is None
    assert [step["step_name"] for step in trial_result["step_results"]] == ["checkpoint-04"]
    assert trial_result["step_results"][0]["verifier_result"] is None
    assert result["state"] == "REVIEW_DONE"
    assert result["trap"]["result"]["outcome"] == "retained"
    assert result["usage"]["requests"] == 1
    assert result["usage"]["input_tokens"] == 7
    assert result["session_id"] != "old-session"
    assert e.captured.config.model_name == "unit-test"
    assert e.captured.config.kwargs["reasoning_effort"] == "high"
    assert "until" not in e.captured.config.kwargs
    assert e.captured.agent.extra_env["LLM_BASE_URL"] == "http://host.docker.internal:4000/v1"
    assert e.captured.agent.extra_env["LLM_API_KEY"] != "old-key"
    e.captured.runtime.run_until_trap.assert_not_awaited()
    e.environment.start.assert_awaited_once_with(force_build=False)
    e.environment.stop.assert_awaited_once_with(delete=False)
    options = e.factory.call_args.kwargs
    assert options["task_env_config"].docker_image == "sha256:" + "a" * 64
    assert options["task_env_config"].cpus == 2
    assert options["session_id"] != "old-trial__env"
    mounts = {m["target"]: Path(m["source"]) for m in options["mounts"]}
    assert mounts["/logs/agent"] == trial_path.parent / "agent"
    assert "old-response" in mounts["/logs/model-calls.jsonl"].read_text()
    assert "new-response" not in mounts["/logs/model-calls.jsonl"].read_text()
    assert mounts["/logs/model-calls.jsonl"].stat().st_mode & 0o777 == 0o644
    assert next(m for m in options["mounts"] if m["target"] == "/logs/model-calls.jsonl")["read_only"]
    assert "new-response" in Path(result["model_calls"]).read_text()
    overlays = options["config"].extra_docker_compose
    security = json.loads(overlays[0].read_text())["services"]["main"]["security_opt"][0]
    assert Path(security.removeprefix("seccomp=")).is_file()
    assert str(e.output) in security
    assert "new-secret" not in (e.output / "result.json").read_text()


@pytest.mark.parametrize("failure", ["start", "setup", "timeout", "cancel", "cleanup"])
def test_replay_records_failures_and_cleans_environment(experiment, monkeypatch, failure):
    e = experiment
    entered = asyncio.Event()
    create = runner.AgentFactory.create_agent_from_config

    def failing_agent(*args, **kwargs):
        agent = create(*args, **kwargs)
        if isinstance(agent, debug_agent.DebugAgent):
            return agent
        restore = agent.restore

        def load(*args, **kwargs):
            restore(*args, **kwargs)
            current = agent._kernel.active_runtime
            if failure == "setup":
                current.setup.side_effect = OSError("terminal failed")
            if failure in {"timeout", "cancel"}:

                async def blocked(*args, **kwargs):
                    entered.set()
                    await asyncio.Future()

                current.review.side_effect = blocked

        agent.restore = load
        return agent

    monkeypatch.setattr(runner.AgentFactory, "create_agent_from_config", failing_agent)
    if failure == "start":
        e.environment.start.side_effect = RuntimeError("start failed")
    if failure == "cleanup":
        e.environment.stop.side_effect = RuntimeError("cleanup failed")
    loaded = e.loaded.model_copy(update={"task_budget_sec": 0.05})

    async def exercise():
        task = asyncio.create_task(runner._replay(loaded, gateway=e.services))
        if failure == "cancel":
            await asyncio.wait_for(entered.wait(), 10)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            assert await task == 1

    asyncio.run(exercise())
    result = json.loads((e.output / "result.json").read_text())
    assert result["status"] == ("cancelled" if failure == "cancel" else "failed")
    assert result["errors"]
    if failure in {"timeout", "cancel"}:
        assert result["state"] == "REVIEW_DONE"
        assert result["trap"]["result"]["outcome"] == "cancelled"
    expected_stage = {
        "start": "environment",
        "setup": "agent",
        "timeout": "trial",
        "cancel": "trial",
        "cleanup": "cleanup",
    }[failure]
    assert result["errors"][0]["stage"] == expected_stage
    if failure != "start":
        e.captured.runtime.run_until_trap.assert_not_awaited()
    e.environment.stop.assert_awaited_once_with(delete=False)


def test_replay_does_not_capture_even_when_source_run_used_capture(experiment, monkeypatch):
    e = experiment
    save = AsyncMock(side_effect=AssertionError("replay must not capture"))
    monkeypatch.setattr(storage, "capture", save)
    monkeypatch.setattr(debug_agent, "capture_trial", save)
    assert runner.run(e.loaded) == 0
    save.assert_not_awaited()
    e.captured.wrapper.run.assert_awaited_once()
    result = json.loads((e.output / "result.json").read_text())
    assert not list((Path(result["trial_result"]).parent / "agent/transitions").glob("*/capture"))


def test_independent_replays_keep_capture_and_usage_separate(experiment):
    e = experiment
    capture_dir = e.loaded.source
    original = {
        p.relative_to(capture_dir): p.read_bytes() for p in capture_dir.rglob("*") if p.is_file()
    }
    assert runner.run(e.loaded) == 0
    first = json.loads((e.output / "result.json").read_text())
    second_run = e.loaded.model_copy(update={"output_dir": e.output.parent.parent / "second"})
    assert runner.run(second_run) == 0
    second = json.loads((e.output.parent.parent / "second/replay/result.json").read_text())
    assert first["session_id"] != second["session_id"]
    assert first["usage"]["requests"] == second["usage"]["requests"] == 1
    assert original == {
        p.relative_to(capture_dir): p.read_bytes() for p in capture_dir.rglob("*") if p.is_file()
    }
    with pytest.raises(FileExistsError):
        runner.run(e.loaded)


@pytest.mark.parametrize("until, budget", [("REVIEW_DONE", 60), ("DONE", 5400)])
def test_replay_configuration_round_trips(tmp_path, until, budget):
    loaded = load_debug(configuration(tmp_path, until=until, task_budget_sec=budget))
    assert loaded.task_budget_sec == budget
    assert loaded.mode == "replay"
    resolved = tmp_path / "resolved.json"
    payload = loaded.model_dump(mode="json", by_alias=True, exclude_none=True)
    assert payload["task_budget_sec"] == budget
    assert payload["until"] == until
    assert payload["from"] == str(tmp_path / "capture")
    assert payload["output_dir"] == str(tmp_path / "runs/test")
    assert not {"job", "debug"} & payload.keys()
    resolved.write_text(json.dumps(payload))
    assert load_debug(resolved) == loaded


@pytest.mark.parametrize(
    "updates",
    [
        {"task_budget_sec": None},
        {"task_budget_sec": 0},
        {"task_budget_sec": True},
        {"api_gateway": None},
        {"task_budget_sec": float("nan")},
        {"task_budget_sec": float("inf")},
        {"until": "TASK_READY"},
        {"until": "DONE", "task_budget_sec": 300},
        {"from": None},
        {"until": None},
        {"output_dir": None},
        {"run_config": "run.yaml"},
        {"job": {"agents": [{"model_name": "different"}]}},
        {"job": {"environment": {"type": "docker", "force_build": True}}},
    ],
)
def test_invalid_replay_configuration_is_rejected_before_execution(tmp_path, updates):
    with pytest.raises(ValueError):
        load_debug(configuration(tmp_path, **updates))


def test_debug_dispatches_replay_with_its_own_gateway(experiment, monkeypatch):
    e = experiment
    gateway = MagicMock(return_value=nullcontext(e.services))
    monkeypatch.setattr(runner, "run_gateway", gateway)
    monkeypatch.setattr(runner, "run_job", MagicMock(side_effect=AssertionError("no job")))
    assert runner.run(e.loaded) == 0
    e.captured.wrapper.run.assert_awaited_once()
    gateway.assert_called_once()
    assert gateway.call_args.args[0].log_dir == e.loaded.output_dir


@pytest.fixture
def done_experiment(experiment, monkeypatch):
    """Exercise the real Kernel and Trial loops with scripted model and Judge I/O."""
    e = experiment
    e.loaded = e.loaded.model_copy(update={"until": "DONE", "task_budget_sec": 5400})
    e.instructions = []
    e.measurements = []
    e.delivery_timeouts = []
    create = runner.AgentFactory.create_agent_from_config
    traps = iter(["submit", "boxbox", "submit", "submit"])

    def create_agent(*args, **kwargs):
        agent = create(*args, **kwargs)
        if isinstance(agent, debug_agent.DebugAgent):
            return agent
        restore = agent.restore
        finalize = agent.finalize

        async def finish(*args, timeout_sec, **kwargs):
            e.delivery_timeouts.append(timeout_sec)
            await finalize(*args, timeout_sec=timeout_sec, **kwargs)

        def load(*args, **kwargs):
            restore(*args, **kwargs)
            current = agent._kernel.active_runtime

            current.ensure_agent_session = AsyncMock()

            async def task(instruction, environment, context):
                e.instructions.append(instruction)
                e.gateway.record({
                    "session_id": agent.session_id,
                    "model": "unit-test",
                    "call_id": f"task-{len(e.instructions)}",
                    "status": "success",
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                })
                trap = Trap(cause=next(traps))
                current._runtime_trap = trap
                return trap

            current.run_until_trap.side_effect = task

        agent.restore = load
        agent.finalize = finish
        return agent

    async def measure(self, *, name, step_result):
        measurement = Measurement(verdict="CORRECT", metric="runtime", unit="s", value=1.25)
        destination = self._checkpoint_verifier_dir(name)
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "measurement.json").write_text(measurement.model_dump_json())
        step_result.verifier_result = VerifierResult(rewards={"reward": 1.0})
        e.measurements.append(name)
        return (100 if len(e.measurements) == 1 else 200), measurement

    e.elapsed = iter([2400, 2500])
    run_iteration = CheckpointTrial._run_agent_iteration

    async def timed_iteration(self, **kwargs):
        result, succeeded, _ = await run_iteration(self, **kwargs)
        return result, succeeded, next(e.elapsed)

    monkeypatch.setattr(runner.AgentFactory, "create_agent_from_config", create_agent)
    monkeypatch.setattr(CheckpointTrial, "_run_agent_iteration", timed_iteration)
    monkeypatch.setattr(CheckpointTrial, "_run_budgeted_verifier_iteration", measure)
    return e


def test_done_replay_continues_task_reviews_and_judge_to_final_delivery(done_experiment):
    e = done_experiment
    assert runner.run(e.loaded) == 0
    result = json.loads((e.output / "result.json").read_text())
    assert result["status"] == "completed"
    assert result["state"] == "DONE"
    assert result["trap"] is None
    assert result["task_budget_sec"] == 5400
    assert e.captured.runtime.review.await_count == 2
    e.captured.wrapper.run.assert_awaited()
    e.captured.wrapper.resume.assert_awaited_once()
    assert e.captured.wrapper.attempted_snapshots == set()
    assert len(e.instructions) == 4
    assert "1.25" in e.instructions[1]  # Feedback from the first official Judge call.
    assert "Finish the current optimization run" in e.instructions[-1]
    assert e.delivery_timeouts == [200]
    assert e.measurements == ["checkpoint-04", "checkpoint-05", "final-delivery"]
    assert result["usage"]["requests"] == 6
    assert result["usage"]["input_tokens"] == 34
    trial_path = Path(result["trial_result"])
    trial_result = json.loads(trial_path.read_text())
    assert [step["step_name"] for step in trial_result["step_results"]] == e.measurements
    assert trial_result["exception_info"] is None
    assert (trial_path.parent / "checkpoints/checkpoint-03/verifier/measurement.json").read_text() == '{"historical": true}\n'
    assert (trial_path.parent / "source-baseline/manifest.json").read_text() == '{"historical": true}\n'
    assert not list((trial_path.parent / "agent/transitions").glob("*/capture"))
    e.environment.start.assert_awaited_once_with(force_build=False)
    e.environment.stop.assert_awaited_once_with(delete=False)


@pytest.mark.parametrize("unpinned", [False, True])
def test_done_replay_initializes_measurement_scheduling(done_experiment, monkeypatch, unpinned):
    """Keep real verifier dispatch and aggregation; simulate Docker and model I/O."""
    e = done_experiment
    if unpinned:
        e.environment.effective_cpus = None
        monkeypatch.setattr(shadow, "get_host_cpu_allocator", lambda: object())
    monkeypatch.setattr(
        PerfRaceVerifier, "_measurement_config",
        lambda self: MeasurementConfig(
            measurement="runtime", direction="minimize", unit="s", n_repetitions=2,
        ),
    )
    spawn = AsyncMock(side_effect=lambda *args, **kwargs: SimpleNamespace())
    cleanup = AsyncMock()
    monkeypatch.setattr(shadow, "spawn_shadow", spawn)
    monkeypatch.setattr(shadow, "teardown_shadow", cleanup)
    running = peak = calls = 0

    async def execute(*args, **kwargs):
        nonlocal running, peak, calls
        running += 1
        peak = max(peak, running)
        calls += 1
        value = 1.0 if calls % 2 else 1.5
        try:
            await asyncio.sleep(0)
            return shadow.ShadowRunResult(
                exit_code=0, oom_killed=False,
                stdout=json.dumps({"correct": True, "value": value}),
            )
        finally:
            running -= 1

    monkeypatch.setattr(shadow, "run_in_shadow", execute)

    async def measure(self, *, name, step_result):
        verifier = PerfRaceVerifier(
            task=self.task, trial_paths=self.paths, environment=self.agent_environment,
            step_name=name,
            image_scope=lambda _: nullcontext(shadow.EvaluationSnapshot("saved-image")),
        )
        step_result.verifier_result = await verifier.verify()
        measurement = step_result.verifier_result.measurement
        assert measurement.verdict == "CORRECT"
        assert measurement.value == 1.25
        e.measurements.append(name)
        return (100 if len(e.measurements) == 1 else 200), measurement

    monkeypatch.setattr(CheckpointTrial, "_run_budgeted_verifier_iteration", measure)
    # Replay must work without inheriting a pool initialized by another run.
    assert contextvars.Context().run(runner.run, e.loaded) == 0
    result = json.loads((e.output / "result.json").read_text())
    assert result["state"] == "DONE"
    assert result["status"] == "completed"
    assert e.measurements == ["checkpoint-04", "checkpoint-05", "final-delivery"]
    assert "1.25" in e.instructions[1]
    assert calls == spawn.await_count == cleanup.await_count == 6
    assert peak == 1
    e.environment.stop.assert_awaited_once_with(delete=False)


def test_done_replay_records_trial_failure_without_claiming_done(done_experiment, monkeypatch):
    e = done_experiment
    monkeypatch.setattr(
        CheckpointTrial, "_run_budgeted_verifier_iteration",
        AsyncMock(side_effect=RuntimeError("Judge unavailable")),
    )
    assert runner.run(e.loaded) == 1
    result = json.loads((e.output / "result.json").read_text())
    assert result["status"] == "failed"
    assert result["state"] == "TASK_READY"
    assert result["errors"][0]["stage"] == "trial"
    assert "Judge unavailable" in result["errors"][0]["message"]
    assert e.delivery_timeouts == []
    e.environment.stop.assert_awaited_once_with(delete=False)


@pytest.mark.parametrize("interruption", ["timeout", "cancel"])
def test_done_replay_preserves_trial_timeout_and_cancellation_policy(
    done_experiment, monkeypatch, interruption
):
    e = done_experiment
    entered = asyncio.Event()
    create = runner.AgentFactory.create_agent_from_config

    def create_agent(*args, **kwargs):
        agent = create(*args, **kwargs)
        if isinstance(agent, debug_agent.DebugAgent):
            return agent
        restore = agent.restore

        def load(*args, **kwargs):
            restore(*args, **kwargs)

            async def blocked(*args, **kwargs):
                entered.set()
                await asyncio.Future()

            agent._kernel.active_runtime.review.side_effect = blocked

        agent.restore = load
        return agent

    monkeypatch.setattr(runner.AgentFactory, "create_agent_from_config", create_agent)
    if interruption == "timeout":
        e.elapsed = iter([5400])
        run_phase = CheckpointTrial._run_agent_phase

        async def short_phase(self, **kwargs):
            await run_phase(self, **{**kwargs, "timeout_sec": 0.02})

        monkeypatch.setattr(CheckpointTrial, "_run_agent_phase", short_phase)

    async def exercise():
        task = asyncio.create_task(runner._replay(e.loaded, gateway=e.services))
        await asyncio.wait_for(entered.wait(), 5)
        if interruption == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            assert await task == 0

    asyncio.run(exercise())
    result = json.loads((e.output / "result.json").read_text())
    if interruption == "timeout":
        assert result["status"] == "completed"
        assert result["state"] == "DONE"
        assert e.delivery_timeouts == [0]
        assert e.measurements == ["final-delivery"]
        trial_result = json.loads(Path(result["trial_result"]).read_text())
        assert trial_result["step_results"][0]["exception_info"]["exception_type"] == "AgentTimeoutError"
    else:
        assert result["status"] == "cancelled"
        assert result["state"] == "REVIEW_DONE"
        assert e.delivery_timeouts == e.measurements == []
    assert e.instructions == []
    e.environment.stop.assert_awaited_once_with(delete=False)


def test_replay_installs_source_and_preserves_saved_state(experiment, tmp_path):
    e = experiment
    source = materialize(Path(terminus.__file__).parent, tmp_path / "changed-harness")
    prompt = source / "prompt-templates/review.txt"
    prompt.write_text("Review with the replacement harness.")
    (source / "README.md").unlink()
    (source / "experiment.py").write_text("VALUE = 42\n")
    e.loaded = e.loaded.model_copy(update={"harness_source": source})
    before = {p.relative_to(e.loaded.source): p.read_bytes()
              for p in e.loaded.source.rglob("*") if p.is_file()}
    captured_commit = json.loads((e.loaded.source / "state.json").read_text())["agent"]["active_commit"]
    container_repo = tmp_path / "container-harness"
    shutil.copytree(tmp_path / "image-repository", container_repo)

    async def install(cmd, **kwargs):
        if cmd.startswith("git fetch "):
            assert kwargs["user"] == e.environment.default_user == "task-user"
            bundle = e.environment.upload_file.await_args.kwargs["source_path"]
            await command("git", "-C", str(container_repo), "fetch", str(bundle), "HEAD")
            await command("git", "-C", str(container_repo), "reset", "--hard", cmd.split()[-1])
        return ExecResult(return_code=0, stdout="1201\n1402\n" if cmd == "id -u && id -g" else "")

    e.environment.exec.side_effect = install
    assert runner.run(e.loaded) == 0
    result = json.loads((e.output / "result.json").read_text())
    applied = result["harness"]
    assert applied["captured_commit"] == captured_commit
    assert applied["starting_commit"] != captured_commit
    assert "replacement harness" in e.captured.runtime._review_system_prompt
    assert result["trap"]["origin"] == captured_commit
    assert result["trap"]["result"]["outcome"] == "retained"
    assert e.captured.agent._kernel.active_commit == applied["starting_commit"]
    assert subprocess.check_output(
        ["git", "-C", str(container_repo), "rev-parse", "HEAD"], text=True,
    ).strip() == applied["starting_commit"]
    assert (container_repo / "prompt-templates/review.txt").read_bytes() == prompt.read_bytes()
    assert (container_repo / "experiment.py").read_text() == "VALUE = 42\n"
    assert not (container_repo / "README.md").exists()
    assert "replacement harness" in Path(applied["patch"]).read_text()
    assert Path(applied["bundle"]).is_file()
    assert before == {p.relative_to(e.loaded.source): p.read_bytes()
                      for p in e.loaded.source.rglob("*") if p.is_file()}
    assert result["usage"]["requests"] == 1


def test_replay_source_install_failure_stops_before_execution(experiment):
    e = experiment
    e.loaded = e.loaded.model_copy(update={"harness_source": Path(terminus.__file__).parent})
    async def fail_install(cmd, **kwargs):
        if cmd.startswith("git fetch "):
            return ExecResult(return_code=1, stderr="cannot install harness")
        return ExecResult(return_code=0, stdout="1201\n1402\n" if cmd == "id -u && id -g" else "")

    e.environment.exec.side_effect = fail_install
    assert runner.run(e.loaded) == 1
    result = json.loads((e.output / "result.json").read_text())
    assert result["status"] == "failed"
    assert result["errors"][0]["stage"] == "agent"
    assert "cannot install harness" in result["errors"][0]["message"]
    assert not hasattr(e.captured, "agent")
    e.environment.stop.assert_awaited_once_with(delete=False)


def test_replay_source_path_resolves_from_repository(tmp_path):
    loaded = load_debug(configuration(tmp_path, harness_source="boxbox/terminus_boxbox/terminus"))
    assert loaded.harness_source == Path(terminus.__file__).parent
    path = tmp_path / "resolved.json"
    path.write_text(loaded.model_dump_json(by_alias=True, exclude_none=True))
    assert load_debug(path) == loaded
