from __future__ import annotations

import asyncio
import errno
import json
import shutil
from contextlib import asynccontextmanager, contextmanager, nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from harbor.agents.installed.base import NonZeroAgentExitCodeError
from harbor.environments.docker.docker import DockerEnvironment
from harbor.models.agent.context import AgentContext
from harbor.models.trial.config import AgentConfig, TaskConfig, TrialConfig, VerifierConfig
from harbor.models.trial.paths import TrialPaths
from harbor.models.trial.result import StepResult
from harbor.models.verifier.result import VerifierResult
from harbor.trial.hooks import TrialEvent

from perfrace.run.services.session_identity import decode_gateway_api_key
from perfrace.run.snapshots import SnapshotRecorder
from perfrace.run.trial import (
    CheckpointTrial,
    _GatewayUsage,
    _with_trial_gateway_env,
)
from perfrace.run.types import Measurement
from perfrace.run.verifier.shadow import ShadowRunResult


def _submitted_context() -> AgentContext:
    return AgentContext(metadata={"perfrace_verification_requested": True})


async def _submit_phase(*, target, **kwargs) -> None:
    target.agent_result = _submitted_context()


@pytest.fixture
def _evaluation_image(monkeypatch) -> SimpleNamespace:
    """Keep checkpoint lifecycle tests independent of a Docker daemon."""
    image = SimpleNamespace(
        commit=AsyncMock(), remove=AsyncMock(), pause=MagicMock(), unpause=MagicMock()
    )

    @asynccontextmanager
    async def pause(environment):
        try:
            image.pause()
            yield
        finally:
            image.unpause()

    monkeypatch.setattr("perfrace.run.verifier.shadow.paused_main_container", pause)
    monkeypatch.setattr("perfrace.run.verifier.shadow.commit_snapshot", image.commit)
    monkeypatch.setattr("perfrace.run.verifier.shadow.remove_snapshot", image.remove)
    return image


@pytest.fixture
def _checkpoint_base(tmp_path: Path, monkeypatch) -> None:
    def init_trial(self, config, **kwargs):
        self.config = config
        self._agent_timeout_sec = 600
        self.agent = SimpleNamespace(
            SUPPORTS_RESUME=True, finalize=AsyncMock(), name=lambda: "test",
        )
        self.task = SimpleNamespace(task_dir=tmp_path / "task", checksum="task")
        self.paths = TrialPaths(trial_dir=tmp_path / "trial")
        self.logger = MagicMock()
        self.agent_environment = MagicMock(spec=DockerEnvironment)
        self.agent_environment.task_env_config = SimpleNamespace(workdir="/workspace")

    monkeypatch.setattr("harbor.trial.trial.Trial.__init__", init_trial)


def _trial(
    tmp_path: Path,
    *,
    n_checkpoints: int,
) -> CheckpointTrial:
    """Build a CheckpointTrial bypassing __init__ (no real Docker/task
    setup needed), mirroring the object.__new__() + manual-attribute style
    Harbor's own test_multi_step_run_step.py uses for MultiStepTrial."""
    trial = object.__new__(CheckpointTrial)
    trial.logger = MagicMock()
    trial.paths = TrialPaths(trial_dir=tmp_path)
    trial._result = SimpleNamespace(step_results=None)
    trial._write_progress = MagicMock()
    trial.config = SimpleNamespace(agent=SimpleNamespace(task_budget_sec=n_checkpoints * 600))
    trial.agent = SimpleNamespace()
    trial.agent_environment = SimpleNamespace(session_id="environment")
    trial.task = SimpleNamespace(
        instruction="the real task instruction",
        config=SimpleNamespace(
            agent=SimpleNamespace(user=None),
            verifier=SimpleNamespace(user=None),
        ),
    )
    trial._agent_timeout_sec = 3600
    trial._agent_phase_paused_sec = 0.0
    trial._agent_phase_timeout = None
    trial._agent_phase_paused = False
    trial._total_agent_budget_sec = 3600 * n_checkpoints
    trial._FINAL_DELIVERY_NOTICE_SEC = 0
    trial._verifier_timeout_sec = 1200
    trial._host_gateway_base_url = None
    trial._gateway_session_id = "candidate-trial__agent"
    trial._pending_gateway_usage = None
    trial._snapshot_recorder = MagicMock(spec=SnapshotRecorder)
    trial._run_agent_phase = AsyncMock(side_effect=_submit_phase)
    trial._reset_agent_logs_for_checkpoint = AsyncMock()
    trial._reset_shared_verifier_dirs_for_checkpoint = AsyncMock()
    trial._sync_agent_output = AsyncMock()
    trial._upload_agent_logs = AsyncMock()
    trial._collect_artifacts_phased = AsyncMock()
    trial._stop_agent_environment = AsyncMock()
    trial._run_final_checkpoint = AsyncMock()
    trial._archive_checkpoint_outputs = MagicMock()
    run_agent_iteration = trial._run_agent_iteration

    async def consume_one_budget_unit(**kwargs):
        step_result, succeeded, _ = await run_agent_iteration(**kwargs)
        return step_result, succeeded, 3600

    trial._run_agent_iteration = AsyncMock(side_effect=consume_one_budget_unit)
    return trial


@pytest.mark.parametrize("failure", [False, True])
def test_stop_after_agent_phase_preserves_result_without_judge_or_delivery(tmp_path, failure):
    trial = _trial(tmp_path, n_checkpoints=1)
    trial._should_stop = lambda: bool(trial.result.step_results)
    trial._run_budgeted_verifier_iteration = AsyncMock()
    if failure:
        trial._run_agent_phase.side_effect = RuntimeError("agent interrupted")

    asyncio.run(trial._run())

    trial._run_agent_phase.assert_awaited_once()
    trial._run_budgeted_verifier_iteration.assert_not_awaited()
    trial._run_final_checkpoint.assert_not_awaited()
    trial._archive_checkpoint_outputs.assert_called_once_with("checkpoint-01")
    trial._write_progress.assert_called_once()
    trial._stop_agent_environment.assert_awaited_once()
    if failure:
        assert trial.result.exception_info.exception_message == "agent interrupted"
    else:
        assert trial.result.exception_info is None


@pytest.mark.parametrize("fail_verification", [False, True])
@pytest.mark.parametrize("fail_cleanup", [False, True])
def test_checkpoint_charges_entire_evaluation_workflow(
    tmp_path: Path, monkeypatch, fail_verification: bool, fail_cleanup: bool
) -> None:
    import perfrace.run.trial as module
    from perfrace.run.verifier import shadow

    clock = [0.0]
    events = []
    owner = []
    monkeypatch.setattr(module, "monotonic", lambda: clock[0])

    @asynccontextmanager
    async def pause(environment):
        events.append("pause")
        try:
            yield
        finally:
            events.append("unpause")

    async def commit(environment, tag):
        assert step.verifier is None
        events.append("commit")
        clock[0] += 2

    async def verify(**kwargs):
        events.append("verify")
        async with kwargs["image_scope"](trial.agent_environment) as image:
            owner.append(image)
        assert kwargs["timeout_sec"] == 100
        clock[0] += 5
        if fail_verification:
            raise RuntimeError("verifier failed")
        return VerifierResult(rewards=None)

    async def reset():
        assert "pause" not in events
        clock[0] += 4

    async def collect_artifacts(**kwargs):
        assert "unpause" in events
        events.append("collect")
        clock[0] += 3

    def archive_outputs(name):
        clock[0] += 6

    def measurement(name):
        if not fail_verification:
            return Measurement(verdict="CORRECT", value=1, metric="latency", unit="s")

    async def capture(snapshot, *, name):
        events.append("capture")
        assert snapshot is owner[0]
        clock[0] += 13

    async def remove(tag):
        events.append("remove")
        assert tag == owner[0].tag
        clock[0] += 1
        if fail_cleanup:
            raise OSError("image cleanup failed")

    monkeypatch.setattr(shadow, "paused_main_container", pause)
    monkeypatch.setattr(shadow, "commit_snapshot", commit)
    monkeypatch.setattr(shadow, "remove_snapshot", remove)
    trial = _trial(tmp_path, n_checkpoints=1)
    trial._now = lambda: datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=clock[0])
    trial._snapshot_recorder = SimpleNamespace(capture=capture)
    trial.agent_environment = SimpleNamespace(session_id="trial")
    trial._verifier_timeout_sec = 100
    trial._verify_checkpoint = verify
    trial._reset_shared_verifier_dirs_for_checkpoint = reset
    trial._collect_artifacts_phased = collect_artifacts
    trial._archive_checkpoint_outputs = MagicMock(side_effect=archive_outputs)
    trial._checkpoint_measurement = measurement
    step = StepResult(step_name="one")
    charged, measurement = asyncio.run(
        trial._run_budgeted_verifier_iteration(name="one", step_result=step)
    )
    assert charged == 4 + 2 + 5 + 13 + 1 + 3 + 6
    assert clock[0] == charged
    assert (measurement is None) == fail_verification
    assert (step.exception_info is not None) == (fail_verification or fail_cleanup)
    if fail_verification:
        assert step.exception_info.exception_type == "RuntimeError"
    elif fail_cleanup:
        assert step.exception_info.exception_type == "OSError"
    assert step.verifier.finished_at is not None
    assert (step.verifier.finished_at - step.verifier.started_at).total_seconds() == 5
    assert events == ["pause", "commit", "verify", "capture", "remove", "unpause", "collect"]
    trial._archive_checkpoint_outputs.assert_called_once_with("one")


@pytest.mark.parametrize("fail_verification", [False, True])
def test_checkpoint_factory_and_verifier_share_image_without_mutating_config(
    tmp_path, monkeypatch, _evaluation_image, fail_verification
) -> None:
    import perfrace.run.verifier.verifier as verifier_module

    trial = _trial(tmp_path, n_checkpoints=1)
    trial.paths.mkdir()
    task_dir = tmp_path / "task"
    tests_dir = task_dir / "tests"
    tests_dir.mkdir(parents=True)
    (task_dir / "task.toml").write_text(
        '[perfrace.measurement]\nmeasurement = "wall-clock"\n'
        'direction = "minimize"\nunit = "seconds"\n'
    )
    trial.task = SimpleNamespace(
        name="demo",
        short_name="demo",
        task_dir=task_dir,
        paths=SimpleNamespace(tests_dir=tests_dir, test_path=tests_dir / "test.sh"),
        config=SimpleNamespace(verifier=SimpleNamespace(user="runner", env={})),
    )
    trial.config.verifier = VerifierConfig(
        import_path="perfrace.run.verifier:PerfRaceVerifier", env={"TEST_SETTING": "value"}
    )
    serialized_config = trial.config.verifier.model_dump_json()
    environment = MagicMock(spec=DockerEnvironment)
    environment.session_id = "trial__env"
    trial.agent_environment = environment
    active = set()

    @asynccontextmanager
    async def phase_policy(env, *, baseline_policy, phase_policy):
        assert env is environment
        assert baseline_policy == "agent-policy"
        assert phase_policy == "verifier-policy"
        active.add("policy")
        try:
            yield
        finally:
            active.remove("policy")

    @contextmanager
    def user_scope(user):
        assert user == "runner"
        active.add("user")
        try:
            yield
        finally:
            active.remove("user")

    @contextmanager
    def log_scope(phase, env, step_name):
        assert (phase, env, step_name) == ("verification", environment, "one")
        active.add("log")
        try:
            yield
        finally:
            active.remove("log")

    environment.with_default_user.side_effect = user_scope
    trial._network_plan = lambda _: SimpleNamespace(
        agent_env_baseline="agent-policy", verifier_phase="verifier-policy"
    )
    trial._phase_network_policy = phase_policy
    trial._log_context = log_scope
    evaluated = []

    async def measure(source, image, command, **kwargs):
        assert active == {"user", "policy", "log"}
        assert source is environment
        assert kwargs["env_factory"]("test-session") == {"TEST_SETTING": "value"}
        _evaluation_image.commit.assert_awaited_once_with(environment, image.tag)
        _evaluation_image.remove.assert_not_awaited()
        evaluated.append(image)
        if fail_verification:
            raise RuntimeError("test execution failed")
        return [
            ShadowRunResult(exit_code=0, oom_killed=False, stdout='{"correct":true,"value":1}')
        ]

    monkeypatch.setattr(verifier_module, "run_measurement", measure)

    async def capture(image, *, name):
        assert name == "one"
        assert image is evaluated[0]
        assert not active
        _evaluation_image.remove.assert_not_awaited()
        _evaluation_image.unpause.assert_not_called()
        measurement = json.loads((trial.paths.verifier_dir / "measurement.json").read_text())
        assert measurement["verdict"] == ("VERIFIER_ERROR" if fail_verification else "CORRECT")

    trial._snapshot_recorder.capture.side_effect = capture
    step = StepResult(step_name="one")
    asyncio.run(trial._run_budgeted_verifier_iteration(name="one", step_result=step))

    trial._snapshot_recorder.capture.assert_awaited_once()
    assert trial.config.verifier.model_dump_json() == serialized_config
    assert (step.exception_info is not None) == fail_verification
    assert (step.verifier_result is None) == fail_verification
    assert not active
    _evaluation_image.remove.assert_awaited_once_with(evaluated[0].tag)
    _evaluation_image.unpause.assert_called_once()


def test_capture_can_outlive_verifier_deadline(tmp_path, _evaluation_image) -> None:
    trial = _trial(tmp_path, n_checkpoints=1)
    trial._verifier_timeout_sec = 0.02
    result = VerifierResult(rewards=None)
    trial._verify_checkpoint = AsyncMock(return_value=result)

    async def slow_capture(*args, **kwargs):
        await asyncio.sleep(0.04)

    trial._snapshot_recorder.capture.side_effect = slow_capture
    step = StepResult(step_name="one")
    asyncio.run(trial._run_budgeted_verifier_iteration(name="one", step_result=step))

    assert step.verifier_result is result
    assert step.exception_info is None
    trial._snapshot_recorder.failed.assert_not_called()
    _evaluation_image.remove.assert_awaited_once()


@pytest.mark.parametrize("stage", ["commit", "verify", "capture"])
def test_checkpoint_cancellation_unpauses_and_cleans_up(
    tmp_path: Path, _evaluation_image, stage: str
) -> None:
    trial = _trial(tmp_path, n_checkpoints=1)
    trial._verify_checkpoint = AsyncMock(return_value=VerifierResult(rewards=None))
    capture = SimpleNamespace(capture=AsyncMock(), failed=MagicMock())
    trial._snapshot_recorder = capture
    operations = {
        "commit": _evaluation_image.commit,
        "verify": trial._verify_checkpoint,
        "capture": capture.capture,
    }
    operations[stage].side_effect = asyncio.CancelledError()
    step = StepResult(step_name="one")

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(trial._run_budgeted_verifier_iteration(name="one", step_result=step))

    _evaluation_image.unpause.assert_called_once()
    assert _evaluation_image.remove.await_count == (0 if stage == "commit" else 1)
    assert capture.capture.await_count == (1 if stage == "capture" else 0)
    capture.failed.assert_not_called()
    if stage == "commit":
        assert step.verifier is None
    else:
        assert step.verifier.finished_at is not None
    trial._collect_artifacts_phased.assert_not_awaited()


def test_checkpoint_cancellation_ends_trial_without_starting_another_round(
    tmp_path: Path, _evaluation_image
) -> None:
    trial = _trial(tmp_path, n_checkpoints=3)
    trial.config.install_only = False
    trial.config.trial_name = "cancelled-trial"
    trial.result.exception_info = None
    trial._init_result = MagicMock()
    trial._prepare = AsyncMock()
    trial._emit = AsyncMock()
    trial._finalize = AsyncMock()
    trial._scrub_jobs_dir = MagicMock()
    trial._close_logger_handler = MagicMock()
    trial._verify_checkpoint = AsyncMock(side_effect=asyncio.CancelledError())

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(trial.run())

    assert trial.result.exception_info.exception_type == "CancelledError"
    assert "CancelledError" in trial.paths.exception_message_path.read_text()
    assert [call.args[0] for call in trial._emit.await_args_list] == [
        TrialEvent.START,
        TrialEvent.CANCEL,
    ]
    assert len(trial.result.step_results) == 1
    assert trial.result.step_results[0].exception_info is None
    trial._run_agent_phase.assert_awaited_once()
    trial._run_final_checkpoint.assert_not_awaited()
    trial._snapshot_recorder.capture.assert_not_awaited()
    trial._snapshot_recorder.failed.assert_not_called()
    trial._sync_agent_output.assert_awaited_with(trial.result)
    trial._stop_agent_environment.assert_awaited_once()
    trial._finalize.assert_awaited_once()
    _evaluation_image.remove.assert_awaited_once()
    _evaluation_image.unpause.assert_called_once()


@pytest.mark.parametrize("stage", ["commit", "verify", "remove"])
@pytest.mark.parametrize("failure", [RuntimeError, TimeoutError])
def test_checkpoint_failure_preserves_error_origin_and_archives_available_outputs(
    tmp_path: Path, monkeypatch, _evaluation_image, stage: str, failure: type[Exception]
) -> None:
    import perfrace.run.trial as module

    clock = [0.0]
    monkeypatch.setattr(module, "monotonic", lambda: clock[0])
    trial = _trial(tmp_path, n_checkpoints=1)
    trial._verify_checkpoint = AsyncMock(return_value=VerifierResult(rewards=None))
    capture = SimpleNamespace(capture=AsyncMock(), failed=MagicMock())
    trial._snapshot_recorder = capture
    operation = (
        trial._verify_checkpoint if stage == "verify" else getattr(_evaluation_image, stage)
    )
    async def fail(*args, **kwargs):
        clock[0] += 7
        raise failure("failed")

    operation.side_effect = fail
    step = StepResult(step_name="one")

    charged, measurement = asyncio.run(
        trial._run_budgeted_verifier_iteration(name="one", step_result=step)
    )

    assert measurement is None
    assert charged == 7
    expected_error = (
        "VerifierTimeoutError"
        if stage == "verify" and failure is TimeoutError
        else failure.__name__
    )
    assert step.exception_info.exception_type == expected_error
    if stage == "commit":
        assert step.verifier is None
    else:
        assert step.verifier.finished_at is not None
    _evaluation_image.unpause.assert_called_once()
    assert _evaluation_image.remove.await_count == (0 if stage == "commit" else 1)
    assert capture.capture.await_count == (0 if stage == "commit" else 1)
    if stage == "commit":
        trial._verify_checkpoint.assert_not_awaited()
        assert capture.failed.call_args.kwargs["stage"] == "evaluation_image"
    trial._archive_checkpoint_outputs.assert_called_once_with("one")


@pytest.mark.parametrize("stage", ["commit", "verify"])
def test_checkpoint_deadlines_distinguish_image_preparation_from_verification(
    tmp_path: Path, _evaluation_image, stage: str
) -> None:
    trial = _trial(tmp_path, n_checkpoints=1)
    trial._verifier_timeout_sec = 0.01
    trial._verify_checkpoint = AsyncMock(return_value=VerifierResult(rewards=None))
    capture = SimpleNamespace(capture=AsyncMock(), failed=MagicMock())
    trial._snapshot_recorder = capture

    async def blocked(*args, **kwargs):
        await asyncio.Event().wait()

    operation = _evaluation_image.commit if stage == "commit" else trial._verify_checkpoint
    operation.side_effect = blocked
    step = StepResult(step_name="one")

    charged, _ = asyncio.run(trial._run_budgeted_verifier_iteration(name="one", step_result=step))

    expected_error = "TimeoutError" if stage == "commit" else "VerifierTimeoutError"
    assert step.exception_info.exception_type == expected_error
    assert (step.verifier is None) == (stage == "commit")
    assert charged > 0
    assert capture.capture.await_count == (0 if stage == "commit" else 1)
    assert _evaluation_image.remove.await_count == (0 if stage == "commit" else 1)
    if stage == "commit":
        assert capture.failed.call_args.kwargs["stage"] == "evaluation_image"
    else:
        capture.failed.assert_not_called()
    _evaluation_image.unpause.assert_called_once()
    trial._archive_checkpoint_outputs.assert_called_once_with("one")


@pytest.mark.parametrize("cleanup_failed", [False, True])
def test_source_export_failure_preserves_score_and_retains_image_only_when_needed(
    tmp_path: Path, _evaluation_image, cleanup_failed: bool
) -> None:
    trial = _trial(tmp_path, n_checkpoints=1)
    capture = SnapshotRecorder(
        task_dir=tmp_path / "task",
        environment=SimpleNamespace(task_env_config=SimpleNamespace(workdir="/workspace")),
        trial_dir=tmp_path,
        task_checksum="task",
        logger=trial.logger,
    )

    async def failed_export(snapshot, *args, **kwargs):
        snapshot.cleanup_failed = cleanup_failed
        raise OSError("source export failed")

    capture._export = failed_export
    trial._snapshot_recorder = capture
    result = VerifierResult(rewards=None)
    trial._verify_checkpoint = AsyncMock(return_value=result)
    measurement = Measurement(verdict="CORRECT", value=1, metric="latency", unit="s")
    trial._checkpoint_measurement = MagicMock(return_value=measurement)
    step = StepResult(step_name="one")

    _, archived = asyncio.run(trial._run_budgeted_verifier_iteration(name="one", step_result=step))

    assert archived is measurement
    assert step.verifier_result is result
    assert step.exception_info is None
    assert (tmp_path / "checkpoints/one/candidate/manifest.json").exists()
    _evaluation_image.unpause.assert_called_once()
    assert _evaluation_image.remove.await_count == (0 if cleanup_failed else 1)
    trial._archive_checkpoint_outputs.assert_called_once_with("one")


@pytest.mark.parametrize("stage", ["pause", "unpause"])
def test_checkpoint_pause_failure_records_error_and_archives(
    tmp_path: Path, _evaluation_image, stage: str
) -> None:
    trial = _trial(tmp_path, n_checkpoints=1)
    trial._verify_checkpoint = AsyncMock(return_value=VerifierResult(rewards=None))
    capture = SimpleNamespace(capture=AsyncMock(), failed=MagicMock())
    trial._snapshot_recorder = capture
    getattr(_evaluation_image, stage).side_effect = RuntimeError("pause state failed")
    step = StepResult(step_name="one")

    asyncio.run(trial._run_budgeted_verifier_iteration(name="one", step_result=step))

    assert step.exception_info.exception_type == "RuntimeError"
    if stage == "pause":
        assert step.verifier is None
    else:
        assert step.verifier.finished_at is not None
    _evaluation_image.unpause.assert_called_once()
    assert _evaluation_image.remove.await_count == (0 if stage == "pause" else 1)
    assert capture.capture.await_count == (0 if stage == "pause" else 1)
    if stage == "pause":
        assert capture.failed.call_args.kwargs["stage"] == "evaluation_image"
    trial._archive_checkpoint_outputs.assert_called_once_with("one")


def test_checkpoint_agent_uses_trial_gateway_identity(tmp_path: Path) -> None:
    config = TrialConfig(
        task=TaskConfig(path=tmp_path),
        trial_name="candidate-trial",
        agent=AgentConfig(
            import_path="example:Agent",
            model_name="gpt-5.6-luna",
            task_budget_sec=600,
            env={
                "LLM_BASE_URL": "http://host.docker.internal:4001/v1",
                "LLM_API_KEY": "shared-key",
                "CUSTOM": "preserved",
            },
        ),
        verifier=VerifierConfig(
            kwargs={
                "container_gateway_base_url": "http://host.docker.internal:44071",
                "gateway_secret": "test-secret",
            }
        ),
    )

    routed = _with_trial_gateway_env(config)

    assert routed.agent.env["LLM_BASE_URL"] == "http://host.docker.internal:44071/v1"
    assert routed.agent.env["LLM_MODEL"] == "gpt-5.6-luna"
    assert "PERFRACE_GATEWAY_SUMMARY_URL" not in routed.agent.env
    assert routed.agent.env["CUSTOM"] == "preserved"
    assert decode_gateway_api_key(
        routed.agent.env["LLM_API_KEY"],
        secret="test-secret",
    ) == ("candidate-trial__agent", "gpt-5.6-luna")
    assert config.agent.env["LLM_API_KEY"] == "shared-key"


def test_checkpoint_shares_only_its_live_gateway_log(tmp_path: Path) -> None:
    from perfrace.run.services.gateway import GatewayState

    state = GatewayState(
        upstream_base_url="http://unused.invalid/v1", upstream_api_key=None,
        log_dir=tmp_path / "gateway", secret="test-secret",
    )
    config = TrialConfig(
        task=TaskConfig(path=tmp_path), trial_name="candidate-trial",
        agent=AgentConfig(
            import_path="perfrace.installed.terminus_boxbox:TerminusBoxBoxAgent",
            model_name="gpt-5.5", task_budget_sec=600, kwargs={"reasoning_effort": "high"},
        ),
        verifier=VerifierConfig(kwargs={
            "container_gateway_base_url": "http://host.docker.internal:44071",
            "gateway_secret": state.secret, "gateway_log_dir": str(state.log_dir),
        }),
    )
    existing_mount = {"type": "bind", "source": str(tmp_path), "target": "/fixture"}
    config.environment.mounts = [existing_mount]
    routed = _with_trial_gateway_env(config)
    mount = routed.environment.mounts[-1]
    path = Path(mount["source"])
    assert path.is_file() and path.read_bytes() == b""
    assert path.stat().st_mode & 0o777 == 0o644
    assert mount == {
        "type": "bind", "source": str(path), "target": "/logs/model-calls.jsonl",
        "read_only": True, "bind": {"create_host_path": False},
    }
    assert routed.environment.mounts[0] == existing_mount
    assert config.environment.mounts == [existing_mount]
    assert routed.agent.kwargs == config.agent.kwargs == {"reasoning_effort": "high"}

    for session in ("candidate-trial__agent", "other-trial__agent"):
        state.record({
            "call_id": session, "session_id": session, "model": "gpt-5.5",
            "usage": {}, "status": "success",
        })
    assert [json.loads(line)["session_id"] for line in path.read_text().splitlines()] == [
        "candidate-trial__agent",
    ]
    assert Path(state.summary("candidate-trial__agent")["log_path"]) == path
    before = path.read_bytes()
    path.chmod(0o600)
    _with_trial_gateway_env(config)
    assert path.read_bytes() == before
    assert path.stat().st_mode & 0o777 == 0o644



def test_checkpoint_proxy_usage_overrides_agent_report(
    tmp_path: Path,
) -> None:
    trial = _trial(tmp_path, n_checkpoints=1)
    trial._host_gateway_base_url = "http://127.0.0.1:44071"
    trial._read_agent_gateway_usage = AsyncMock(
        side_effect=[
            _GatewayUsage(0, 0, 0, 0, None),
            _GatewayUsage(250, 220, 25, 4, 1.25),
        ]
    )
    step_result = StepResult(
        step_name="checkpoint-01",
        agent_result=AgentContext(
            n_input_tokens=999,
            n_cache_tokens=999,
            n_output_tokens=999,
            cost_usd=999.0,
            metadata={"agent": "preserved"},
        ),
    )

    async def run() -> None:
        await trial._begin_checkpoint_token_accounting()
        await trial._settle_checkpoint_token_accounting(step_result)

    asyncio.run(run())

    assert step_result.agent_result.n_input_tokens == 250
    assert step_result.agent_result.n_cache_tokens == 220
    assert step_result.agent_result.n_output_tokens == 25
    assert step_result.agent_result.cost_usd == pytest.approx(1.25)
    assert step_result.agent_result.metadata == {
        "agent": "preserved",
        "token_accounting": {"source": "token-proxy", "requests": 4},
    }
    assert trial._pending_gateway_usage is None


def test_checkpoint_proxy_usage_spans_unverified_turn_until_next_verifier(
    tmp_path: Path,
) -> None:
    trial = _trial(tmp_path, n_checkpoints=1)
    trial._host_gateway_base_url = "http://127.0.0.1:44071"
    trial._read_agent_gateway_usage = AsyncMock(
        side_effect=[
            _GatewayUsage(10, 5, 2, 1, 0.1),
            _GatewayUsage(110, 75, 12, 4, 0.8),
        ]
    )
    final_step = StepResult(step_name="final-delivery")

    async def run() -> None:
        await trial._begin_checkpoint_token_accounting()
        await trial._begin_checkpoint_token_accounting()
        await trial._settle_checkpoint_token_accounting(final_step)

    asyncio.run(run())

    assert trial._read_agent_gateway_usage.await_count == 2
    assert final_step.agent_result.n_input_tokens == 100
    assert final_step.agent_result.n_cache_tokens == 70
    assert final_step.agent_result.n_output_tokens == 10
    assert final_step.agent_result.cost_usd == pytest.approx(0.7)


def test_checkpoint_without_proxy_preserves_agent_report(tmp_path: Path) -> None:
    trial = _trial(tmp_path, n_checkpoints=1)
    context = AgentContext(
        n_input_tokens=100,
        n_cache_tokens=80,
        n_output_tokens=10,
        cost_usd=0.5,
    )
    step_result = StepResult(step_name="checkpoint-01", agent_result=context)

    asyncio.run(trial._settle_checkpoint_token_accounting(step_result))

    assert step_result.agent_result == context


def test_checkpoint_proxy_clears_unverified_agent_report(tmp_path: Path) -> None:
    trial = _trial(tmp_path, n_checkpoints=1)
    trial._host_gateway_base_url = "http://127.0.0.1:44071"
    step_result = StepResult(
        step_name="checkpoint-01",
        agent_result=AgentContext(
            n_input_tokens=100,
            n_cache_tokens=80,
            n_output_tokens=10,
            cost_usd=0.5,
            metadata={"agent": "preserved"},
        ),
    )

    trial._clear_agent_reported_token_usage(step_result)

    assert step_result.agent_result.n_input_tokens is None
    assert step_result.agent_result.n_cache_tokens is None
    assert step_result.agent_result.n_output_tokens is None
    assert step_result.agent_result.cost_usd is None
    assert step_result.agent_result.metadata == {"agent": "preserved"}


def test_run_uses_budget_across_submissions_with_resume(tmp_path: Path, _evaluation_image) -> None:
    trial = _trial(tmp_path, n_checkpoints=3)
    trial.agent.prepare_checkpoint_trial = AsyncMock()

    agent_phase_calls: list[dict[str, object]] = []

    async def fake_run_agent_phase(*, target, instruction, timeout_sec, user, resume):
        agent_phase_calls.append({"instruction": instruction, "resume": resume})
        target.agent_result = _submitted_context()

    trial._run_agent_phase = AsyncMock(side_effect=fake_run_agent_phase)

    verifier_calls: list[str] = []

    async def fake_verify_checkpoint(*, timeout_sec, step_name, image_scope):
        verifier_calls.append(step_name)
        return VerifierResult(rewards=None)

    trial._verify_checkpoint = AsyncMock(side_effect=fake_verify_checkpoint)

    asyncio.run(trial._run())

    assert [call["resume"] for call in agent_phase_calls] == [False, True, True]
    assert agent_phase_calls[0]["instruction"] == trial.task.instruction
    assert verifier_calls == ["checkpoint-01", "checkpoint-02"]
    assert [sr.step_name for sr in trial.result.step_results] == [
        "checkpoint-01",
        "checkpoint-02",
        "checkpoint-03",
    ]
    assert all(sr.verifier_result is not None for sr in trial.result.step_results[:2])
    assert trial.result.step_results[2].verifier_result is None
    trial._run_final_checkpoint.assert_awaited_once()
    trial.agent.prepare_checkpoint_trial.assert_awaited_once_with(trial.agent_environment)
    trial._stop_agent_environment.assert_awaited_once()


def test_text_returns_resume_without_evaluation_and_account_for_usage(tmp_path: Path) -> None:
    trial = _trial(tmp_path, n_checkpoints=4)
    trial.agent_environment = "same environment"
    trial.agent.record_measurement = AsyncMock()
    trial._host_gateway_base_url = "http://127.0.0.1:44071"
    trial._read_agent_gateway_usage = AsyncMock(
        side_effect=[
            _GatewayUsage(n, 0, n // 10, n // 100, None)
            for n in (0, 100, 100, 200, 200, 300, 300)
        ]
    )
    measurement = Measurement(verdict="CORRECT", metric="wall-clock", unit="seconds", value=1.5)
    trial._run_budgeted_verifier_iteration = AsyncMock(return_value=(0.0, measurement))
    outcomes = iter((False, True, False, False))

    async def run_phase(*, target, **kwargs):
        target.agent_result = AgentContext(
            metadata={"perfrace_verification_requested": next(outcomes)}
        )

    trial._run_agent_phase = AsyncMock(side_effect=run_phase)

    asyncio.run(trial._run())

    calls = trial._run_agent_phase.await_args_list
    assert [call.kwargs["resume"] for call in calls] == [False, True, True, True]
    trial._run_budgeted_verifier_iteration.assert_awaited_once()
    assert trial._run_budgeted_verifier_iteration.await_args.kwargs["name"] == "checkpoint-02"
    trial.agent.record_measurement.assert_awaited_once_with(measurement, "same environment")
    for step in trial.result.step_results[:3]:
        assert step.agent_result.n_input_tokens == 100
        assert step.agent_result.n_output_tokens == 10
    assert [call.args[0] for call in trial._archive_checkpoint_outputs.call_args_list] == [
        "checkpoint-01",
        "checkpoint-03",
        "checkpoint-04",
    ]
    assert trial._write_progress.call_count == 3
    trial._run_final_checkpoint.assert_awaited_once()


def test_returns_preserve_continuation(tmp_path: Path) -> None:
    from perfrace.run.feedback import instruction_after_text_return

    trial = _trial(tmp_path, n_checkpoints=4)
    submissions = iter((False, False, True, True))

    async def run_phase(*, target, **kwargs):
        submission = next(submissions)
        metadata = {"perfrace_verification_requested": submission}
        target.agent_result = AgentContext(metadata=metadata)

    trial._run_agent_phase = AsyncMock(side_effect=run_phase)
    measurement = Measurement(verdict="CORRECT", metric="wall-clock", unit="seconds", value=1.5)
    trial._run_budgeted_verifier_iteration = AsyncMock(return_value=(0.0, measurement))

    asyncio.run(trial._run())

    calls = trial._run_agent_phase.await_args_list
    assert [call.kwargs["instruction"] for call in calls[:3]] == [
        trial.task.instruction, instruction_after_text_return(), instruction_after_text_return(),
    ]
    assert "CORRECT" in calls[3].kwargs["instruction"]
    assert [call.kwargs["timeout_sec"] for call in calls] == [14400, 10800, 7200, 3600]
    trial._run_budgeted_verifier_iteration.assert_awaited_once()
    assert trial._run_budgeted_verifier_iteration.await_args.kwargs["name"] == "checkpoint-03"


def test_each_submission_and_final_delivery_run_verification(tmp_path: Path) -> None:
    trial = _trial(tmp_path, n_checkpoints=3)
    _prepare_finalization(trial)
    trial._run_final_checkpoint = CheckpointTrial._run_final_checkpoint.__get__(trial)
    trial.agent.record_measurement = AsyncMock()
    measurements = [
        Measurement(verdict="CORRECT", metric="wall-clock", unit="seconds", value=value)
        for value in (1.5, 1.4, 1.6)
    ]
    trial._run_budgeted_verifier_iteration = AsyncMock(
        side_effect=[(0.0, measurement) for measurement in measurements]
    )

    asyncio.run(trial._run())

    assert [
        call.kwargs["name"] for call in trial._run_budgeted_verifier_iteration.await_args_list
    ] == ["checkpoint-01", "checkpoint-02", "final-delivery"]
    assert [
        call.args[0] for call in trial.agent.record_measurement.await_args_list
    ] == measurements


def test_checkpoint_trial_shares_one_work_budget(tmp_path: Path) -> None:
    trial = _trial(tmp_path, n_checkpoints=3)
    trial._total_agent_budget_sec = 30
    observed_timeouts: list[float | None] = []

    async def fake_agent_iteration(**kwargs):
        observed_timeouts.append(kwargs["timeout_sec"])
        step_result = StepResult(step_name=kwargs["name"], agent_result=_submitted_context())
        trial.result.step_results.append(step_result)
        return step_result, True, 7.0

    trial._run_agent_iteration = AsyncMock(side_effect=fake_agent_iteration)
    trial._run_budgeted_verifier_iteration = AsyncMock(return_value=(0.0, None))

    asyncio.run(trial._run())

    assert observed_timeouts == [30, 23, 16, 9, 2]
    assert trial._run_budgeted_verifier_iteration.await_count == 4
    trial._run_final_checkpoint.assert_awaited_once()



def test_checkpoint_trial_charges_verifier_time_to_shared_budget(tmp_path: Path) -> None:
    trial = _trial(tmp_path, n_checkpoints=3)
    trial._total_agent_budget_sec = 30
    observed_timeouts: list[float | None] = []

    async def fake_agent_iteration(**kwargs):
        observed_timeouts.append(kwargs["timeout_sec"])
        step_result = StepResult(step_name=kwargs["name"], agent_result=_submitted_context())
        trial.result.step_results.append(step_result)
        return step_result, True, 7.0

    trial._run_agent_iteration = AsyncMock(side_effect=fake_agent_iteration)
    trial._run_budgeted_verifier_iteration = AsyncMock(return_value=(11.0, None))

    asyncio.run(trial._run())

    assert observed_timeouts == [30, 12]
    assert trial._run_budgeted_verifier_iteration.await_count == 2
    trial._run_final_checkpoint.assert_awaited_once()


def test_checkpoint_trial_verifies_workspace_when_total_budget_expires(
    tmp_path: Path,
) -> None:
    trial = _trial(tmp_path, n_checkpoints=5)
    trial._total_agent_budget_sec = 50

    async def exhaust_budget(**kwargs):
        step_result = StepResult(step_name=kwargs["name"])
        trial.result.step_results.append(step_result)
        return step_result, False, 50.0

    trial._run_agent_iteration = AsyncMock(side_effect=exhaust_budget)
    trial._run_budgeted_verifier_iteration = AsyncMock(return_value=(0.0, None))

    asyncio.run(trial._run())

    trial._run_agent_iteration.assert_awaited_once()
    trial._run_final_checkpoint.assert_awaited_once()
    assert trial._run_final_checkpoint.await_args.kwargs["delivery_timeout_sec"] == 0
    trial._run_budgeted_verifier_iteration.assert_not_awaited()
    assert trial._run_agent_iteration.await_args.kwargs["timeout_sec"] == 50


def test_checkpoint_turn_can_cross_delivery_notice_without_interruption(
    tmp_path: Path,
) -> None:
    trial = _trial(tmp_path, n_checkpoints=1)
    trial._total_agent_budget_sec = 30
    trial._FINAL_DELIVERY_NOTICE_SEC = 10

    async def cross_notice(**kwargs):
        step_result = StepResult(step_name=kwargs["name"])
        trial.result.step_results.append(step_result)
        return step_result, True, 25.0

    trial._run_agent_iteration = AsyncMock(side_effect=cross_notice)
    trial._run_budgeted_verifier_iteration = AsyncMock(return_value=(0.0, None))

    asyncio.run(trial._run())

    assert trial._run_agent_iteration.await_args.kwargs["timeout_sec"] == 30
    trial._run_budgeted_verifier_iteration.assert_not_awaited()
    assert trial._run_final_checkpoint.await_args.kwargs["delivery_timeout_sec"] == 5


def _prepare_finalization(trial: CheckpointTrial) -> None:
    trial.agent.extra_env = {}
    trial.agent.finalize = AsyncMock()
    trial.agent_environment.with_default_user = MagicMock(return_value=nullcontext())
    trial.agent_environment.scoped_exec_env = MagicMock(return_value=nullcontext())
    trial._network_plan = MagicMock(
        return_value=SimpleNamespace(agent_env_baseline="baseline", agent_phase="agent")
    )

    @asynccontextmanager
    async def phase_network_policy(*args, **kwargs):
        yield

    trial._phase_network_policy = phase_network_policy
    trial._log_context = MagicMock(return_value=nullcontext())


@pytest.mark.parametrize("fail", [False, True])
def test_agent_budget_excludes_pauses_on_success_and_failure(tmp_path, monkeypatch, fail):
    trial = _trial(tmp_path, n_checkpoints=1)
    _prepare_finalization(trial)
    trial._emit = AsyncMock()
    trial.result.step_results = []
    del trial._run_agent_phase

    async def exercise():
        loop = asyncio.get_running_loop()
        clock = [loop.time()]

        async def work(**kwargs):
            clock[0] += 2
            with trial.pause_agent_time():
                clock[0] += 100
            clock[0] += 3
            if fail:
                raise OSError("agent failed")

        trial.agent.run = AsyncMock(side_effect=work)
        with monkeypatch.context() as patch:
            patch.setattr(loop, "time", lambda: clock[0])
            return await CheckpointTrial._run_agent_iteration(
                trial, name="checkpoint-01", instruction="task", timeout_sec=10, resume=False,
            )

    result, succeeded, elapsed_sec = asyncio.run(exercise())
    assert succeeded is not fail
    assert elapsed_sec == 5
    assert trial._agent_phase_paused_sec == 100
    assert result.agent_execution.finished_at is not None
    if fail:
        assert result.exception_info.exception_type == "OSError"


@pytest.mark.parametrize("timeout_sec", [0, 1])
def test_final_delivery_runs_with_agent_phase_context(tmp_path: Path, timeout_sec: float) -> None:
    trial = _trial(tmp_path, n_checkpoints=1)
    _prepare_finalization(trial)
    trial.result.step_results = []
    trial._host_gateway_base_url = "http://127.0.0.1:44071"
    input_tokens = 250 if timeout_sec > 0 else 0
    trial._read_agent_gateway_usage = AsyncMock(side_effect=[
        _GatewayUsage(0, 0, 0, 0, None),
        _GatewayUsage(input_tokens, 0, 0, int(timeout_sec > 0), None),
    ])
    trial._run_budgeted_verifier_iteration = AsyncMock(return_value=(0, None))

    asyncio.run(
        CheckpointTrial._run_final_checkpoint(
            trial,
            delivery_timeout_sec=timeout_sec,
        )
    )

    step_result, = trial.result.step_results
    trial.agent.finalize.assert_awaited_once_with(
        trial._FINAL_DELIVERY_INSTRUCTION,
        trial.agent_environment,
        step_result.agent_result,
        timeout_sec=timeout_sec,
    )
    assert step_result.exception_info is None
    assert step_result.agent_result is not None
    assert step_result.agent_result.n_input_tokens == input_tokens
    assert step_result.agent_execution is not None
    assert step_result.agent_execution.started_at is not None
    assert step_result.agent_execution.finished_at is not None
    trial._sync_agent_output.assert_awaited_once()
    trial._upload_agent_logs.assert_awaited_once()


@pytest.mark.parametrize("timeout_sec", [0, 120])
def test_final_checkpoint_delivers_before_scoring_workspace(tmp_path: Path, timeout_sec: float) -> None:
    trial = _trial(tmp_path, n_checkpoints=1)
    _prepare_finalization(trial)
    trial.result.step_results = []
    trial.agent.record_measurement = AsyncMock()
    measurement = Measurement(
        verdict="CORRECT",
        metric="wall-clock",
        unit="seconds",
        value=1.5,
    )
    events: list[str] = []

    async def final_delivery(instruction, environment, context, *, timeout_sec):
        events.append("delivery")

    async def checkpoint_verifier(**kwargs):
        events.append("verifier")
        return 1.0, measurement

    trial.agent.finalize.side_effect = final_delivery
    trial._run_budgeted_verifier_iteration = AsyncMock(side_effect=checkpoint_verifier)

    asyncio.run(
        CheckpointTrial._run_final_checkpoint(
            trial,
            delivery_timeout_sec=timeout_sec,
        )
    )

    assert events == ["delivery", "verifier"]
    assert trial.agent.finalize.await_args.kwargs["timeout_sec"] == timeout_sec
    assert [step.step_name for step in trial.result.step_results] == ["final-delivery"]
    assert trial._run_budgeted_verifier_iteration.await_args.kwargs["name"] == "final-delivery"
    trial.agent.record_measurement.assert_awaited_once_with(measurement, trial.agent_environment)


@pytest.mark.parametrize("failure", ["agent", "timeout", "cancel", "judge"])
def test_final_checkpoint_preserves_failure_boundaries(tmp_path: Path, failure: str) -> None:
    trial = _trial(tmp_path, n_checkpoints=1)
    _prepare_finalization(trial)
    trial.result.step_results = []
    trial._run_budgeted_verifier_iteration = AsyncMock(return_value=(0, None))
    error = {
        "agent": RuntimeError("delivery failed"),
        "timeout": TimeoutError(),
        "cancel": asyncio.CancelledError(),
        "judge": RuntimeError("measurement failed"),
    }[failure]
    if failure == "judge":
        trial._run_budgeted_verifier_iteration.side_effect = error
    else:
        trial.agent.finalize.side_effect = error

    operation = CheckpointTrial._run_final_checkpoint(
        trial,
        delivery_timeout_sec=1,
    )
    if failure in {"cancel", "judge"}:
        with pytest.raises(type(error)) as caught:
            asyncio.run(operation)
        assert caught.value is error
    else:
        asyncio.run(operation)

    step_result, = trial.result.step_results
    if failure == "agent":
        assert step_result.exception_info.exception_message == "delivery failed"
    else:
        assert step_result.exception_info is None
    assert step_result.agent_execution.finished_at is not None
    trial._sync_agent_output.assert_awaited_once()
    trial._upload_agent_logs.assert_awaited_once()
    if failure == "cancel":
        trial._run_budgeted_verifier_iteration.assert_not_awaited()
    else:
        trial._run_budgeted_verifier_iteration.assert_awaited_once()


def test_run_passes_each_checkpoints_report_to_the_next_resume(
    tmp_path: Path,
    _evaluation_image,
) -> None:
    trial = _trial(tmp_path, n_checkpoints=2)
    trial.agent.record_measurement = AsyncMock()
    trial._run_agent_phase = AsyncMock(side_effect=_submit_phase)
    trial._verify_checkpoint = AsyncMock(return_value=VerifierResult(rewards=None))

    def fake_archive(name):
        verifier_dir = trial._checkpoint_verifier_dir(name)
        verifier_dir.mkdir(parents=True, exist_ok=True)
        value = 1.0 if name == "checkpoint-01" else 2.0
        (verifier_dir / "measurement.json").write_text(
            Measurement(
                verdict="CORRECT", metric="wall-clock", unit="seconds", value=value
            ).model_dump_json()
        )

    trial._archive_checkpoint_outputs = MagicMock(side_effect=fake_archive)

    asyncio.run(trial._run())

    calls = trial._run_agent_phase.await_args_list
    assert calls[0].kwargs["instruction"] == trial.task.instruction
    recorded = trial.agent.record_measurement.await_args_list
    assert [call.args[0].value for call in recorded] == [1.0]
    assert all(call.args[1] is trial.agent_environment for call in recorded)
    measurement = recorded[0].args[0]
    feedback = calls[1].kwargs["instruction"]
    assert measurement.verdict in feedback
    assert str(measurement.value) in feedback
    assert measurement.unit in feedback


def test_final_delivery_cannot_overwrite_work_trajectory(
    tmp_path: Path, monkeypatch, _evaluation_image
) -> None:
    from harbor.trial.artifact_handler import ArtifactHandler

    trial = _trial(tmp_path, n_checkpoints=1)
    _prepare_finalization(trial)
    trial.paths.mkdir()
    trial._FINAL_DELIVERY_NOTICE_SEC = 120
    trial._artifact_handler = ArtifactHandler(artifacts=[], logger=MagicMock())
    main_mount = tmp_path / "mount"
    main_mount.mkdir()
    monkeypatch.setattr(
        CheckpointTrial, "_main_artifacts_mount_dir", property(lambda self: main_mount)
    )
    trial._archive_checkpoint_outputs = CheckpointTrial._archive_checkpoint_outputs.__get__(trial)
    trial._run_final_checkpoint = CheckpointTrial._run_final_checkpoint.__get__(trial)
    trajectory = trial.paths.agent_dir / "trajectory.json"
    work_log = '{"steps":[{"tool_calls":[{"function_name":"execute_commands"}]}]}'
    handoff_log = '{"steps":[{"message":"Finished."}]}'

    async def work(*, target, **kwargs):
        trajectory.write_text(work_log)
        target.agent_result = AgentContext()

    async def leave_only_delivery_time(**kwargs):
        step, succeeded, _ = await CheckpointTrial._run_agent_iteration(trial, **kwargs)
        return step, succeeded, trial._total_agent_budget_sec - 60

    async def finalize(*args, **kwargs):
        trajectory.write_text(handoff_log)

    trial._run_agent_phase = AsyncMock(side_effect=work)
    trial._run_agent_iteration = AsyncMock(side_effect=leave_only_delivery_time)
    trial.agent.finalize.side_effect = finalize
    trial._verify_checkpoint = AsyncMock(return_value=VerifierResult(rewards=None))

    asyncio.run(trial._run())

    assert (
        trial._checkpoint_agent_dir("checkpoint-01") / "trajectory.json"
    ).read_text() == work_log
    assert (
        trial._checkpoint_agent_dir("final-delivery") / "trajectory.json"
    ).read_text() == handoff_log


def test_run_creates_checkpoint_directories(tmp_path: Path) -> None:
    trial = _trial(tmp_path, n_checkpoints=2)
    trial._run_agent_phase = AsyncMock()
    trial._verify_checkpoint = AsyncMock(return_value=VerifierResult(rewards=None))

    asyncio.run(trial._run())

    assert (tmp_path / "checkpoints" / "checkpoint-01").is_dir()
    assert (tmp_path / "checkpoints" / "checkpoint-02").is_dir()


def test_run_recovers_agent_failure_without_implicit_verification(tmp_path: Path) -> None:
    trial = _trial(tmp_path, n_checkpoints=2)

    async def failing_agent_phase(*, target, instruction, timeout_sec, user, resume):
        target.agent_result = _submitted_context()
        raise NonZeroAgentExitCodeError("agent exited 1")

    trial._run_agent_phase = AsyncMock(side_effect=failing_agent_phase)
    trial._verify_checkpoint = AsyncMock(return_value=VerifierResult(rewards=None))

    asyncio.run(trial._run())

    assert len(trial.result.step_results) == 2
    assert trial.result.step_results[0].exception_info is not None
    assert trial.result.step_results[0].verifier_result is None
    trial._verify_checkpoint.assert_not_awaited()
    assert trial._run_agent_phase.await_args.kwargs["resume"] is True
    trial._run_final_checkpoint.assert_awaited_once()


def test_run_continues_remaining_checkpoints_when_verifier_never_produces_a_result(
    tmp_path: Path,
    _evaluation_image,
) -> None:
    """Failed requested verifications do not prevent remaining research turns."""
    trial = _trial(tmp_path, n_checkpoints=3)

    call_count = 0

    async def failing_verifier(*, timeout_sec, step_name, image_scope):
        nonlocal call_count
        call_count += 1
        raise asyncio.TimeoutError("verifier timed out")

    trial._run_agent_phase = AsyncMock(side_effect=_submit_phase)
    trial._verify_checkpoint = AsyncMock(side_effect=failing_verifier)

    asyncio.run(trial._run())

    assert call_count == 2
    assert len(trial.result.step_results) == 3
    trial._stop_agent_environment.assert_awaited_once()


def test_run_continues_remaining_checkpoints_after_a_generic_agent_phase_exception(
    tmp_path: Path,
) -> None:
    """An installed agent's own internal call (e.g. CopilotCli's
    session-state sync) can raise something other than
    AgentTimeoutError/NonZeroAgentExitCodeError -- this must still fail
    only the one checkpoint, not the whole trial."""
    trial = _trial(tmp_path, n_checkpoints=3)

    async def failing_agent_phase(*, target, instruction, timeout_sec, user, resume):
        raise RuntimeError("Command timed out after 10 seconds")

    trial._run_agent_phase = AsyncMock(side_effect=failing_agent_phase)
    trial._verify_checkpoint = AsyncMock(return_value=VerifierResult(rewards=None))

    asyncio.run(trial._run())

    assert len(trial.result.step_results) == 3
    assert all(step.exception_info is not None for step in trial.result.step_results)


def test_run_continues_remaining_checkpoints_when_log_sync_hangs(
    tmp_path: Path,
    _evaluation_image,
) -> None:
    """A stuck docker exec inside _sync_agent_output()/_upload_agent_logs()
    has no timeout of its own and can hang indefinitely -- _run_log_sync()
    must bound it so this checkpoint fails (recorded on step_result)
    instead of blocking every remaining checkpoint forever."""
    trial = _trial(tmp_path, n_checkpoints=2)
    trial._LOG_SYNC_TIMEOUT_SEC = 0.05

    async def hangs_forever(*_args, **_kwargs) -> None:
        await asyncio.sleep(10)

    trial._sync_agent_output = hangs_forever
    trial._verify_checkpoint = AsyncMock(return_value=VerifierResult(rewards=None))

    asyncio.run(trial._run())

    assert len(trial.result.step_results) == 2
    assert all(step.exception_info is not None for step in trial.result.step_results)


def test_init_rejects_zero_or_missing_checkpoints() -> None:
    for bad_value in (None, 0):
        config = SimpleNamespace(agent=SimpleNamespace(task_budget_sec=bad_value))
        try:
            CheckpointTrial(config, _task=None, _task_download_result=None)
        except ValueError as exc:
            assert "task_budget_sec" in str(exc)
        else:
            raise AssertionError("expected ValueError")


@pytest.mark.parametrize("failure", [None, "prepare", "finalize"])
def test_checkpoint_lifecycle_keeps_execution_layer_cpu_lease(tmp_path, monkeypatch, failure):
    from perfrace.run.services.resources import (
        CpuCore,
        HostCpuAllocator,
        bind_environment_cpu_lease,
        get_environment_cpu_lease,
        unbind_environment_cpu_lease,
    )

    allocator = HostCpuAllocator((CpuCore((0, 1), 0, 0, 0),))
    environment = SimpleNamespace()
    trial = object.__new__(CheckpointTrial)
    trial.agent_environment = environment
    monkeypatch.setattr(
        "harbor.trial.trial.Trial._prepare",
        AsyncMock(side_effect=RuntimeError("prepare failed") if failure == "prepare" else None),
    )
    monkeypatch.setattr(
        "harbor.trial.trial.Trial._finalize",
        AsyncMock(side_effect=RuntimeError("finalize failed") if failure == "finalize" else None),
    )

    async def run():
        async with await allocator.acquire(2) as lease:
            bind_environment_cpu_lease(environment, lease)
            try:
                if failure == "prepare":
                    with pytest.raises(RuntimeError, match="prepare failed"):
                        await trial._prepare()
                else:
                    await trial._prepare()
                if failure == "finalize":
                    with pytest.raises(RuntimeError, match="finalize failed"):
                        await trial._finalize()
                else:
                    await trial._finalize()
                assert get_environment_cpu_lease(environment) is lease
                with pytest.raises(TimeoutError):
                    await asyncio.wait_for(allocator.acquire(2), 0.01)
            finally:
                unbind_environment_cpu_lease(environment)
        async with await asyncio.wait_for(allocator.acquire(2), 1):
            pass

    asyncio.run(run())


def test_init_rejects_missing_agent_timeout(monkeypatch) -> None:
    def init_trial(self, config, **kwargs) -> None:
        self._agent_timeout_sec = None
        self.agent = SimpleNamespace(SUPPORTS_RESUME=True)

    monkeypatch.setattr("harbor.trial.trial.Trial.__init__", init_trial)
    trial = object.__new__(CheckpointTrial)
    config = SimpleNamespace(agent=SimpleNamespace(task_budget_sec=1800, kwargs={}))

    try:
        CheckpointTrial.__init__(trial, config, _task=None, _task_download_result=None)
    except ValueError as exc:
        assert "finite positive agent timeout" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_init_rejects_budget_not_longer_than_delivery_notice(monkeypatch) -> None:
    def init_trial(self, config, **kwargs) -> None:
        self._agent_timeout_sec = 100
        self.agent = SimpleNamespace(SUPPORTS_RESUME=True, finalize=AsyncMock())

    monkeypatch.setattr("harbor.trial.trial.Trial.__init__", init_trial)
    trial = object.__new__(CheckpointTrial)
    config = SimpleNamespace(agent=SimpleNamespace(task_budget_sec=300))

    try:
        CheckpointTrial.__init__(trial, config, _task=None, _task_download_result=None)
    except ValueError as exc:
        assert "task_budget_sec" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_init_converts_checkpoints_to_total_agent_budget(_checkpoint_base) -> None:
    trial = object.__new__(CheckpointTrial)
    config = SimpleNamespace(agent=SimpleNamespace(task_budget_sec=1800, kwargs={}))

    CheckpointTrial.__init__(trial, config, _task=None, _task_download_result=None)

    assert trial._total_agent_budget_sec == 1800


def test_checkpoint_initializes_baseline_before_agent_setup(
    tmp_path: Path, monkeypatch, _checkpoint_base
) -> None:
    config = SimpleNamespace(
        agent=SimpleNamespace(task_budget_sec=1800, kwargs={}),
        verifier=SimpleNamespace(kwargs={}),
    )
    trial = CheckpointTrial(config, _task_download_result=None)
    assert trial._snapshot_recorder.workspace == "/workspace"
    assert trial._snapshot_recorder.task_dir == tmp_path / "task"

    events = []
    trial._snapshot_recorder.initialize = AsyncMock(side_effect=lambda: events.append("baseline"))
    monkeypatch.setattr(
        "harbor.trial.trial.Trial._setup_agent",
        AsyncMock(side_effect=lambda: events.append("agent_setup")),
    )
    asyncio.run(trial._setup_agent())
    assert events == ["baseline", "agent_setup"]


@pytest.mark.parametrize("fails", [False, True])
def test_init_binds_agent_after_host_facilities_are_ready(
    tmp_path, monkeypatch, _checkpoint_base, fails
) -> None:
    from harbor.trial.trial import Trial

    original_init = Trial.__init__
    bound = []

    def bind(trial):
        assert trial._total_agent_budget_sec == 1800
        assert trial._snapshot_recorder.task_dir == tmp_path / "task"
        assert trial.agent_environment.task_env_config.workdir == "/workspace"
        bound.append(trial)
        if fails:
            raise ValueError("binding failed")

    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.agent.bind_trial = bind

    monkeypatch.setattr(Trial, "__init__", initialize)
    config = SimpleNamespace(agent=SimpleNamespace(task_budget_sec=1800, kwargs={}))
    trial = object.__new__(CheckpointTrial)
    if fails:
        with pytest.raises(ValueError, match="binding failed"):
            CheckpointTrial.__init__(trial, config, _task_download_result=None)
    else:
        CheckpointTrial.__init__(trial, config, _task_download_result=None)
    assert bound == [trial]


def test_init_rejects_agent_that_cannot_resume(monkeypatch) -> None:
    def init_trial(self, config, **kwargs) -> None:
        self._agent_timeout_sec = 600

    monkeypatch.setattr("harbor.trial.trial.Trial.__init__", init_trial)
    trial = object.__new__(CheckpointTrial)
    trial.agent = SimpleNamespace(SUPPORTS_RESUME=False, name=lambda: "some-agent")
    config = SimpleNamespace(agent=SimpleNamespace(task_budget_sec=1800, kwargs={}))

    try:
        CheckpointTrial.__init__(trial, config, _task=None, _task_download_result=None)
    except ValueError as exc:
        assert "does not support resume" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_init_rejects_agent_without_final_delivery(monkeypatch) -> None:
    def init_trial(self, config, **kwargs) -> None:
        self._agent_timeout_sec = 600
        self.agent = SimpleNamespace(SUPPORTS_RESUME=True, name=lambda: "some-agent")

    monkeypatch.setattr("harbor.trial.trial.Trial.__init__", init_trial)
    trial = object.__new__(CheckpointTrial)
    config = SimpleNamespace(agent=SimpleNamespace(task_budget_sec=600))

    try:
        CheckpointTrial.__init__(trial, config, _task=None, _task_download_result=None)
    except ValueError as exc:
        assert "does not support final delivery" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_archive_without_trajectory_keeps_native_logs_at_trial_level(
    tmp_path: Path, monkeypatch
) -> None:
    trial = object.__new__(CheckpointTrial)
    trial.paths = TrialPaths(trial_dir=tmp_path)
    trial.paths.mkdir()
    (trial.paths.verifier_dir / "measurement.json").write_text("{}")
    (trial.paths.agent_dir / "copilot-cli.jsonl").write_text("log")

    from harbor.trial.artifact_handler import ArtifactHandler

    trial._artifact_handler = ArtifactHandler(artifacts=[], logger=MagicMock())
    main_mount = tmp_path / "mount"
    main_mount.mkdir()
    monkeypatch.setattr(
        CheckpointTrial, "_main_artifacts_mount_dir", property(lambda self: main_mount)
    )

    trial._archive_checkpoint_outputs("final-delivery")

    assert (trial._checkpoint_verifier_dir("final-delivery") / "measurement.json").is_file()
    assert (trial.paths.agent_dir / "copilot-cli.jsonl").read_text() == "log"
    assert not trial._checkpoint_agent_dir("final-delivery").exists()


def test_checkpoint_snapshots_preserve_trajectories_without_duplicating_native_files(
    tmp_path: Path, monkeypatch
) -> None:
    trial = object.__new__(CheckpointTrial)
    trial.paths = TrialPaths(trial_dir=tmp_path)
    trial.paths.mkdir()
    native_files = {
        "terminal.pane": "output\n" * 10_000,
        "copilot-cli.jsonl": '{"event":"output"}\n',
        "session-state.json": '{"session":"resume-me"}',
        "recording.cast": "terminal recording",
        "native-cache/state": "session cache",
    }
    for relative, content in native_files.items():
        path = trial.paths.agent_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    native_inodes = {
        relative: (trial.paths.agent_dir / relative).stat().st_ino for relative in native_files
    }
    trajectories = ["trajectory.json", "trajectory.cont-1.json", "review/trajectory.json"]

    from harbor.trial.artifact_handler import ArtifactHandler

    trial._artifact_handler = ArtifactHandler(artifacts=[], logger=MagicMock())
    main_mount = tmp_path / "mount"
    main_mount.mkdir()
    monkeypatch.setattr(
        CheckpointTrial, "_main_artifacts_mount_dir", property(lambda self: main_mount)
    )

    names = ["checkpoint-01", "checkpoint-02", "final-delivery"]
    for name in names:
        for relative in trajectories:
            path = trial.paths.agent_dir / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f'{{"checkpoint":"{name}"}}')
        trial._archive_checkpoint_outputs(name)

    for name in names:
        snapshot = trial._checkpoint_agent_dir(name)
        assert {
            str(path.relative_to(snapshot)) for path in snapshot.rglob("*") if path.is_file()
        } == set(trajectories)
        for relative in trajectories:
            assert (snapshot / relative).read_text() == f'{{"checkpoint":"{name}"}}'
    for relative, content in native_files.items():
        path = trial.paths.agent_dir / relative
        assert path.read_text() == content
        assert path.stat().st_ino == native_inodes[relative]
    assert (trial.paths.agent_dir / "trajectory.json").read_text() == (
        '{"checkpoint":"final-delivery"}'
    )


@pytest.mark.parametrize("error_number", [errno.EACCES, errno.ENOSPC])
def test_failed_trajectory_snapshot_preserves_session_and_other_outputs(
    tmp_path: Path, monkeypatch, error_number
) -> None:
    trial = object.__new__(CheckpointTrial)
    trial.logger = MagicMock()
    trial.paths = TrialPaths(trial_dir=tmp_path)
    trial.paths.mkdir()
    (trial.paths.verifier_dir / "measurement.json").write_text("{}")
    (trial.paths.agent_dir / "copilot-cli.jsonl").write_text("log")
    (trial.paths.agent_dir / "trajectory.cont-1.json").write_text('{"steps":[]}')
    (trial.paths.agent_dir / "trajectory.json").write_text('{"steps":[]}')
    (trial.paths.artifacts_dir / "output.txt").write_text("candidate output")

    from harbor.trial.artifact_handler import ArtifactHandler

    trial._artifact_handler = ArtifactHandler(artifacts=[], logger=MagicMock())
    main_mount = tmp_path / "mount"
    main_mount.mkdir()
    monkeypatch.setattr(
        CheckpointTrial, "_main_artifacts_mount_dir", property(lambda self: main_mount)
    )
    copy2 = shutil.copy2

    def fail_one_snapshot(source, destination):
        if source.name == "trajectory.cont-1.json":
            raise OSError(error_number, "snapshot write failed")
        return copy2(source, destination)

    monkeypatch.setattr(shutil, "copy2", fail_one_snapshot)
    trial._archive_checkpoint_outputs("checkpoint-01")

    trial.logger.warning.assert_called_once()
    assert (trial.paths.agent_dir / "copilot-cli.jsonl").read_text() == "log"
    assert (trial.paths.agent_dir / "trajectory.cont-1.json").read_text() == '{"steps":[]}'
    assert (trial._checkpoint_agent_dir("checkpoint-01") / "trajectory.json").is_file()
    assert (tmp_path / "checkpoints" / "checkpoint-01" / "verifier" / "measurement.json").is_file()
    assert (trial._checkpoint_artifacts_dir("checkpoint-01") / "output.txt").is_file()

    monkeypatch.setattr(shutil, "copy2", copy2)
    trial._archive_checkpoint_outputs("checkpoint-02")
    assert (
        trial._checkpoint_agent_dir("checkpoint-02") / "trajectory.cont-1.json"
    ).read_text() == '{"steps":[]}'
    trial.logger.warning.assert_called_once()


def test_trial_create_dispatches_to_checkpoint_trial_when_checkpoints_set(
    monkeypatch,
) -> None:
    """The vendor/harbor Trial.create() dispatch branch: checkpoints
    routes to perfrace.run.trial.CheckpointTrial, independent of
    task.has_steps -- confirming a plain, [[steps]]-free task instance can
    still be evaluated as a multi-checkpoint trial."""
    from harbor.trial.trial import Trial

    import perfrace.run.trial as pb_trial_module

    created: list[tuple[object, object, object]] = []

    class FakeCheckpointTrial:
        def __init__(self, config, *, _task, _task_download_result):
            created.append((config, _task, _task_download_result))

    monkeypatch.setattr(pb_trial_module, "CheckpointTrial", FakeCheckpointTrial)

    fake_task = SimpleNamespace(has_steps=False)
    fake_download_result = object()

    async def fake_load_task(config):
        return (fake_task, fake_download_result)

    monkeypatch.setattr(Trial, "_load_task", staticmethod(fake_load_task))

    config = SimpleNamespace(
        agent=SimpleNamespace(
            task_budget_sec=6000,
            skills=[],
            name="nop",
            import_path=None,
        )
    )

    result = asyncio.run(Trial.create(config))

    assert isinstance(result, FakeCheckpointTrial)
    assert created == [(config, fake_task, fake_download_result)]


def test_trial_create_ignores_has_steps_when_checkpoints_unset(monkeypatch) -> None:
    """Sanity check: without checkpoints, Trial.create() falls back
    to Harbor's normal has_steps dispatch (SingleStepTrial here), i.e. the
    new branch does not accidentally shadow existing behavior."""
    from harbor.trial.trial import Trial

    fake_task = SimpleNamespace(has_steps=False)
    fake_download_result = object()

    async def fake_load_task(config):
        return (fake_task, fake_download_result)

    monkeypatch.setattr(Trial, "_load_task", staticmethod(fake_load_task))

    created: list[object] = []

    class FakeSingleStepTrial:
        def __init__(self, config, *, _task, _task_download_result):
            created.append(config)

    monkeypatch.setattr("harbor.trial.single_step.SingleStepTrial", FakeSingleStepTrial)

    config = SimpleNamespace(agent=SimpleNamespace(task_budget_sec=None, skills=[]))

    result = asyncio.run(Trial.create(config))

    assert isinstance(result, FakeSingleStepTrial)
    assert created == [config]


def _write_checkpoint_measurement(
    trial: CheckpointTrial, name: str, measurement: Measurement
) -> None:
    verifier_dir = trial._checkpoint_verifier_dir(name)
    verifier_dir.mkdir(parents=True, exist_ok=True)
    (verifier_dir / "measurement.json").write_text(measurement.model_dump_json())


def test_checkpoint_measurement_reads_the_archived_report(tmp_path: Path) -> None:
    trial = object.__new__(CheckpointTrial)
    trial.paths = TrialPaths(trial_dir=tmp_path)
    _write_checkpoint_measurement(
        trial,
        "checkpoint-01",
        Measurement(verdict="CORRECT", metric="wall-clock", unit="seconds", value=1.5),
    )

    measurement = trial._checkpoint_measurement("checkpoint-01")

    assert measurement is not None
    assert measurement.verdict == "CORRECT"
    assert measurement.value == 1.5


def test_checkpoint_measurement_returns_none_when_report_is_missing(tmp_path: Path) -> None:
    trial = object.__new__(CheckpointTrial)
    trial.paths = TrialPaths(trial_dir=tmp_path)

    assert trial._checkpoint_measurement("checkpoint-01") is None


def test_checkpoint_measurement_returns_none_when_report_is_unparseable(tmp_path: Path) -> None:
    trial = object.__new__(CheckpointTrial)
    trial.paths = TrialPaths(trial_dir=tmp_path)
    verifier_dir = trial._checkpoint_verifier_dir("checkpoint-01")
    verifier_dir.mkdir(parents=True)
    (verifier_dir / "measurement.json").write_text("not json")

    assert trial._checkpoint_measurement("checkpoint-01") is None



def test_checkpoint_measurement_never_reads_raw_test_stdout(tmp_path: Path) -> None:
    """Regression test: a checkpoint's own test-stdout.txt is arbitrary,
    instance-owned output that can print hidden correctness workloads'
    names and even their expected answers.
    _checkpoint_measurement() only ever reads measurement.json, so a
    leaking test-stdout.txt sitting right next to it is never surfaced."""
    trial = object.__new__(CheckpointTrial)
    trial.paths = TrialPaths(trial_dir=tmp_path)
    verifier_dir = trial._checkpoint_verifier_dir("checkpoint-01")
    verifier_dir.mkdir(parents=True)
    (verifier_dir / "test-stdout.txt").write_text(
        "FAIL: day09-part-1 -- got '', expected '4744899849'\n"
    )
    _write_checkpoint_measurement(
        trial,
        "checkpoint-01",
        Measurement(verdict="WRONG_ANSWER", metric="wall-clock", unit="seconds", value=None),
    )

    measurement = trial._checkpoint_measurement("checkpoint-01")

    assert measurement is not None
    assert "day09" not in measurement.model_dump_json()
    assert "4744899849" not in measurement.model_dump_json()


def test_agent_can_skip_bookkeeping_verifier_and_continue_to_final_delivery(
    tmp_path: Path,
) -> None:
    trial = _trial(tmp_path, n_checkpoints=2)
    trial.agent_environment = "environment"
    trial.agent.checkpoint_trial_skip_to_final_checkpoint = MagicMock(return_value=True)
    trial.agent.set_checkpoint_budget = MagicMock()
    trial._settle_checkpoint_token_accounting = AsyncMock()
    trial._run_budgeted_verifier_iteration = AsyncMock()

    asyncio.run(trial._run())

    trial.agent.checkpoint_trial_skip_to_final_checkpoint.assert_called_once_with()
    trial.agent.set_checkpoint_budget.assert_called_once_with(
        total_sec=7200,
        remaining_sec=7200,
    )
    trial._settle_checkpoint_token_accounting.assert_awaited_once()
    trial._collect_artifacts_phased.assert_awaited_once()
    trial._archive_checkpoint_outputs.assert_called_once_with(
        "checkpoint-01",
    )
    trial._run_budgeted_verifier_iteration.assert_not_awaited()
    trial._run_final_checkpoint.assert_awaited_once()
    trial._stop_agent_environment.assert_awaited_once()
