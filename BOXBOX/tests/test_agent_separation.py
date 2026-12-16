"""Agent integration, source isolation, and native continuation contracts."""

import asyncio
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from harbor.models.agent.context import AgentContext

from boxbox.terminus_boxbox import terminus
from boxbox.terminus_boxbox.kernel.interfaces import ReviewResult, Trap
from boxbox.terminus_boxbox.seed import fingerprint, materialize
from boxbox.terminus_boxbox.terminus.boxbox import TerminusBoxBox
from boxbox.terminus_boxbox.terminus.tmux_session import TmuxSession
from perfrace.installed.terminus_boxbox import TerminusBoxBoxAgent
from perfrace.installed.terminus_frozen import TerminusFrozenAgent


def tool_names(runtime):
    return {tool["function"]["name"] for tool in runtime._get_tool_definitions()}


def call(name):
    return [{"function": {"name": name, "arguments": "{}"}}]


@pytest.fixture
def harness_environment(monkeypatch):
    """Exercise harness setup with container operations replaced at the I/O boundary."""
    async def execute(command, **kwargs):
        stdout = ""
        if command == "id -u && id -g":
            stdout = "1000\n1000\n"
        elif "git rev-parse HEAD" in command:
            stdout = "a" * 40
        return SimpleNamespace(return_code=0, stdout=stdout, stderr="")

    monkeypatch.setattr("boxbox.terminus_boxbox.kernel.validation.setup", AsyncMock())
    return SimpleNamespace(
        default_user="agent",
        task_env_config=SimpleNamespace(workdir="/workspace"),
        exec=AsyncMock(side_effect=execute),
        upload_dir=AsyncMock(),
        upload_file=AsyncMock(),
    )


def test_runtime_and_seed_import_without_perfrace(tmp_path):
    script = """
import importlib.abc
import sys
from pathlib import Path
class BlockPerfRace(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'perfrace' or fullname.startswith('perfrace.'):
            raise AssertionError('BOXBOX imports PerfRace: ' + fullname)
sys.meta_path.insert(0, BlockPerfRace())
from boxbox.terminus_boxbox.terminus.boxbox import TerminusBoxBox
from boxbox.terminus_boxbox.seed import materialize
root = Path(sys.argv[1])
source = root / 'source'
source.mkdir()
(source / 'example.py').write_text('VALUE = 42')
copied = materialize(source, root / 'copy')
runtime = TerminusBoxBox(logs_dir=root / 'logs', model_name='openai/test')
assert (copied / 'example.py').read_text() == 'VALUE = 42'
"""
    subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        check=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )


@pytest.mark.parametrize("completion", ["finish", "submit"])
def test_completion_is_supplied_by_integration(tmp_path, completion):
    if completion == "finish":
        runtime = TerminusBoxBox(logs_dir=tmp_path, model_name="openai/test")
    else:
        runtime = TerminusBoxBoxAgent(logs_dir=tmp_path, model_name="openai/test")._kernel.active_runtime
    runtime.configure_target_phase(boxbox_enabled=True)
    assert {completion, "boxbox"} <= tool_names(runtime)
    assert "read_trajectory" not in tool_names(runtime)
    assert runtime._parse_tool_calls(call(completion))[1] == "submit"
    assert runtime._trajectory_action_name("submit") == completion
    other = "submit" if completion == "finish" else "finish"
    assert runtime._parse_tool_calls(call(other))[1] is None

    # Review completion is independent of the benchmark's submission action.
    runtime.configure_review_phase(policy="Diagnose and revise.")
    assert "finish" in tool_names(runtime)
    assert "read_trajectory" in tool_names(runtime)
    assert "review_context" not in tool_names(runtime)
    assert "review_context" not in runtime.system_prompt()
    assert "submit" not in tool_names(runtime)
    assert "boxbox" not in tool_names(runtime)
    assert runtime._parse_tool_calls(call("finish"))[1] == "submit"
    assert runtime._parse_tool_calls(call("submit"))[1] is None
    runtime.configure_target_phase(boxbox_enabled=False)
    assert completion in tool_names(runtime)
    assert "boxbox" not in tool_names(runtime)
    assert "read_trajectory" not in tool_names(runtime)
    assert "Unknown function" in runtime._parse_tool_calls(call("read_trajectory"))[2]


def test_harness_files_are_independent_copies(tmp_path):
    source = Path(terminus.__file__).parent
    before = fingerprint(source)
    a = materialize(source, tmp_path / "a")
    b = materialize(source, tmp_path / "b")
    assert fingerprint(a) == fingerprint(b) == before
    (a / "prompt-templates/task.txt").write_text("changed in one run")
    assert fingerprint(a) != fingerprint(b)
    assert fingerprint(source) == before
    with pytest.raises(FileExistsError):
        materialize(source, tmp_path / "a")


def modules_loaded_from(source):
    return {
        name: module
        for name, module in list(sys.modules.items())
        if isinstance(path := getattr(module, "__file__", None), str)
        and Path(path).is_relative_to(source)
    }


@pytest.fixture
def clean_harness_module_cache(tmp_path):
    yield
    for name in modules_loaded_from(tmp_path):
        sys.modules.pop(name, None)


def test_same_commit_runtimes_read_their_own_harness(
    tmp_path, clean_harness_module_cache, harness_environment
):
    source = Path(terminus.__file__).parent
    copies = [materialize(source, tmp_path / name) for name in ("first", "second")]
    policy_path = Path("prompt-templates/review.txt")
    for copy in copies:
        (copy / policy_path).write_text("Shared initial review policy.")
    environment = harness_environment
    runtimes = []
    for index, copy in enumerate(copies):
        agent = TerminusBoxBoxAgent(
            logs_dir=tmp_path / f"logs-{index}", model_name="openai/test"
        )
        asyncio.run(agent._kernel.setup(environment, workdir="/workspace", source=copy))
        runtimes.append(agent._kernel.active_runtime)

    def review_prompt(runtime):
        reviewer = type(runtime)(logs_dir=tmp_path / "review", model_name="openai/test")
        reviewer.configure_review_phase(policy=runtime.boxbox_policy())
        return reviewer.system_prompt()

    (copies[0] / policy_path).write_text("Only the first run changes.")
    assert review_prompt(runtimes[0]) == "Only the first run changes."
    assert review_prompt(runtimes[1]) == "Shared initial review policy."
    (copies[1] / policy_path).write_text("Only the second run changes.")
    assert review_prompt(runtimes[1]) == "Only the second run changes."
    assert review_prompt(runtimes[0]) == "Only the first run changes."


@pytest.mark.parametrize("failing_module", ["__init__.py", "boxbox.py"])
def test_failed_import_cleans_only_its_own_modules(
    tmp_path, clean_harness_module_cache, failing_module
):
    agent = TerminusBoxBoxAgent(logs_dir=tmp_path / "logs", model_name="openai/test")
    source = materialize(Path(terminus.__file__).parent, tmp_path / "retained")
    commit = "e" * 40
    retained = agent._kernel._load_candidate(source, commit)
    retained_policy = retained.boxbox_policy()
    retained_modules = modules_loaded_from(source)
    assert retained_modules

    failed = materialize(source, tmp_path / "failed")
    (failed / "child").mkdir()
    (failed / "child/leaf.py").write_text("VALUE = 1\n")
    (failed / "child/__init__.py").write_text("from .leaf import VALUE\n")
    (failed / failing_module).write_text(
        "from . import child\nraise RuntimeError('candidate import failed')\n"
    )
    with pytest.raises(RuntimeError, match="candidate import failed"):
        agent._kernel._load_candidate(failed, commit)

    assert not modules_loaded_from(failed)
    for name, module in retained_modules.items():
        assert sys.modules.get(name) is module
    assert retained.boxbox_policy() == retained_policy


def test_setup_and_successor_review_use_prepared_harness(tmp_path, harness_environment):
    agent = TerminusBoxBoxAgent(logs_dir=tmp_path / "logs", model_name="openai/test")
    # These are caller-supplied inputs, not snapshots of the default wording.
    overlay = tmp_path / "input-files"
    (overlay / "prompt-templates").mkdir(parents=True)
    task_prompt = overlay / "prompt-templates/task.txt"
    task_prompt.write_text("User task policy: preserve the input records.")
    review_prompt = overlay / "prompt-templates/review.txt"
    review_prompt.write_text("User review policy: examine repeated failed commands.")
    source = materialize(
        Path(terminus.__file__).parent,
        tmp_path / "source",
        overlay=overlay,
    )
    environment = harness_environment
    asyncio.run(agent._kernel.setup(environment, workdir="/workspace", source=source))
    runtime = agent._kernel.active_runtime
    assert task_prompt.read_text() in runtime.system_prompt()
    assert runtime.boxbox_policy() == ""
    reviewer = agent._kernel._create_reviewer(runtime, tmp_path / "review")
    reviewer.configure_review_phase(policy=runtime.boxbox_policy())
    assert reviewer.system_prompt() == review_prompt.read_text()

    # Successors read edited policy files, not an override re-applied from the host.
    (source / "prompt-templates/review.txt").write_text("new review instructions")
    with (source / "agent.py").open("a") as stream:
        stream.write(
            "\ndef evolved_handoff(self, handoff):\n"
            "    return 'candidate-specific handoff'\n"
            "Terminus._handoff_response = evolved_handoff\n"
        )
    with (source / "review.py").open("a") as stream:
        stream.write(
            "\nasync def run(runtime, environment, context, **kwargs):\n"
            "    context.metadata = {'review_implementation': 'candidate',\n"
            "        'handoff': runtime._handoff_response('submit')}\n"
            "    return ReviewResult()\n"
        )
    runtime.set_task_instruction("optimize this task")
    runtime._pending_chat_state = {
        "messages": [{"role": "system", "content": runtime.system_prompt()}],
    }
    session = TmuxSession(
        session_name="test-task",
        environment=environment,
        logging_path=tmp_path / "task.pane",
        local_asciinema_recording_path=None,
        remote_asciinema_recording_path=None,
    )
    runtime._session = session
    runtime.review = AsyncMock(return_value=ReviewResult())
    agent._kernel._read_candidate_commit = AsyncMock(return_value="b" * 40)
    agent._kernel._download_candidate = AsyncMock(return_value=source)

    asyncio.run(agent._kernel._enter(Trap(cause="boxbox"), environment))
    asyncio.run(agent._kernel.step("", environment, AgentContext()))
    candidate = agent._kernel.active_runtime
    assert candidate is not runtime
    assert candidate._session is session
    assert agent._kernel.active_commit == "b" * 40
    assert candidate._handoff_response("submit") == "candidate-specific handoff"
    assert runtime._handoff_response("submit") != "candidate-specific handoff"
    assert candidate.task_instruction == "optimize this task"
    assert candidate.boxbox_policy() == ""
    successor_reviewer = agent._kernel._create_reviewer(candidate, tmp_path / "review2")
    successor_reviewer.configure_review_phase(policy=candidate.boxbox_policy())
    assert successor_reviewer.system_prompt() == "new review instructions"
    assert review_prompt.read_text() not in successor_reviewer.system_prompt()
    context = AgentContext()
    asyncio.run(
        candidate.review(
            environment,
            context,
            sequence=2,
            reviewer=successor_reviewer,
            fault_report=None,
        )
    )
    assert context.metadata == {
        "review_implementation": "candidate",
        "handoff": "candidate-specific handoff",
    }
    candidate.configure_target_phase(boxbox_enabled=True)
    assert "submit" in tool_names(candidate)


@pytest.mark.parametrize("source_kind", ["initial", "directory", "commit"])
def test_adapter_copies_selected_harness_without_replacing_files(
    tmp_path, harness_environment, source_kind
):
    kwargs = {}
    original = Path(terminus.__file__).parent
    expected = (original / "prompt-templates/task.txt").read_text()
    if source_kind != "initial":
        original = materialize(original, tmp_path / "supplied")
        (original / "prompt-templates/task.txt").write_text("Evolved task instruction.")
        expected = "Evolved task instruction."
        kwargs["harness_source"] = original
        if source_kind == "commit":
            for args in [
                ["init", "-q"],
                ["config", "user.name", "Test"],
                ["config", "user.email", "test@example.invalid"],
                ["add", "-A"],
                ["commit", "-qm", "selected harness"],
            ]:
                subprocess.run(["git", "-C", str(original), *args], check=True)
            kwargs["harness_revision"] = "HEAD"
            (original / "prompt-templates/task.txt").write_text("Uncommitted instruction.")
    before = fingerprint(original)
    agent = TerminusBoxBoxAgent(
        logs_dir=tmp_path / "logs", model_name="openai/test", **kwargs
    )
    environment = harness_environment
    asyncio.run(agent.setup(environment))
    copied = environment.upload_dir.await_args.kwargs["source_dir"]
    assert (copied / "prompt-templates/task.txt").read_text() == expected
    assert expected in agent._kernel.active_runtime.system_prompt()
    assert fingerprint(original) == before
    assert not (copied / ".git").exists()


def test_revision_requires_explicit_source(tmp_path):
    with pytest.raises(ValueError):
        TerminusBoxBoxAgent(
            logs_dir=tmp_path, model_name="openai/test", harness_revision="HEAD"
        )


@pytest.mark.parametrize("phase", ["task", "final-delivery", "review"])
def test_text_returns_yield_without_another_model_call(tmp_path, phase):
    from boxbox.terminus_boxbox.terminus.agent import ToolCallResponse

    runtime = TerminusBoxBox(logs_dir=tmp_path, model_name="openai/test")
    if phase == "review":
        runtime.configure_review_phase(policy="Examine the observed behavior.")
    else:
        runtime.configure_target_phase(boxbox_enabled=phase == "task")
    runtime._enable_summarize = False
    runtime._session = SimpleNamespace(
        is_session_alive=AsyncMock(return_value=True),
        get_incremental_output=AsyncMock(return_value="same shell"),
        export_state=AsyncMock(return_value={}),
    )
    runtime._call_llm_with_tools = AsyncMock(side_effect=[
        ToolCallResponse(content="The candidate is ready.", tool_calls=[]),
    ])
    context = AgentContext()

    trap = asyncio.run(runtime.run_until_trap("Inspect the candidate.", object(), context))

    assert trap is None
    assert context.metadata["completion_tool"] is None
    runtime._call_llm_with_tools.assert_awaited_once()
    step = runtime._trajectory_steps[-1]
    assert step.message == "The candidate is ready."
    assert not step.observation.results


def test_final_delivery_accepts_submission_without_another_review(tmp_path):
    installed = TerminusBoxBoxAgent(logs_dir=tmp_path / "installed", model_name="openai/test")
    installed._kernel.bind(commit="a" * 40)
    runtime = installed._kernel.active_runtime
    runtime._pending_chat_state = {
        "messages": [{"role": "system", "content": runtime.system_prompt()}],
    }
    runtime.ensure_agent_session = AsyncMock()
    runtime.review = AsyncMock(side_effect=AssertionError("Unexpected review at final delivery"))

    async def deliver(instruction, environment, context):
        assert "Keep the verified candidate" in instruction
        assert "submit" in tool_names(runtime)
        assert "boxbox" not in tool_names(runtime)
        return Trap(cause=runtime._parse_tool_calls(call("submit"))[1])

    runtime.run_until_trap = AsyncMock(side_effect=deliver)
    from harbor.models.agent.context import AgentContext

    asyncio.run(installed.finalize("Keep the verified candidate", object(), AgentContext(), timeout_sec=1))
    runtime.run_until_trap.assert_awaited_once()


def test_host_model_endpoint_preserves_container_endpoint(tmp_path):
    endpoint = "http://host.docker.internal:18081/v1"
    agent = TerminusBoxBoxAgent(
        logs_dir=tmp_path,
        model_name="openai/test",
        extra_env={"LLM_BASE_URL": endpoint, "LLM_API_KEY": "test-key"},
    )
    runtime = agent._kernel.active_runtime
    assert runtime._llm._api_base == "http://127.0.0.1:18081/v1"
    assert runtime._extra_env["LLM_BASE_URL"] == endpoint


def test_submission_and_resume_keep_native_runtime(tmp_path):
    from harbor.models.agent.context import AgentContext

    agent = TerminusBoxBoxAgent(logs_dir=tmp_path, model_name="openai/test")
    agent._kernel.bind(commit="a" * 40)
    runtime = agent._kernel.active_runtime
    runtime._pending_chat_state = {
        "messages": [{"role": "system", "content": runtime.system_prompt()}],
    }
    runtime.ensure_agent_session = AsyncMock()
    environment = object()
    seen = []

    async def execute(instruction, env, context):
        assert env is environment
        assert agent._kernel.active_runtime is runtime
        seen.append(instruction)
        context.n_input_tokens = 7
        return Trap(cause="submit")

    runtime.run_until_trap = AsyncMock(side_effect=execute)
    context = AgentContext()

    async def scenario():
        await agent.run("optimize the current project", environment, context)
        await agent.resume("Judge feedback: candidate is correct", environment, context)

    asyncio.run(scenario())
    assert len(seen) == 2
    assert "Judge feedback: candidate is correct" in seen[1]
    assert runtime.task_instruction == "optimize the current project"
    assert context.n_input_tokens == 14


def test_cancellation_keeps_partial_usage_and_allows_final_delivery(tmp_path):
    from harbor.models.agent.context import AgentContext

    agent = TerminusBoxBoxAgent(logs_dir=tmp_path, model_name="openai/test")
    agent._kernel.bind(commit="a" * 40)
    runtime = agent._kernel.active_runtime
    runtime._pending_chat_state = {
        "messages": [{"role": "system", "content": runtime.system_prompt()}],
    }
    runtime.ensure_agent_session = AsyncMock()
    context = AgentContext()

    async def interrupted(instruction, environment, segment):
        segment.n_input_tokens = 19
        raise asyncio.CancelledError()

    runtime.run_until_trap = AsyncMock(side_effect=interrupted)

    async def scenario():
        with pytest.raises(asyncio.CancelledError):
            await agent.run("optimize", object(), context)
        assert context.n_input_tokens == 19
        assert agent._kernel.active_runtime is runtime
        runtime.run_until_trap = AsyncMock(return_value=Trap(cause="submit"))
        await agent.finalize("Deliver the current candidate", object(), context, timeout_sec=1)
        runtime.run_until_trap.assert_awaited_once()
        assert "boxbox" not in tool_names(runtime)

    asyncio.run(scenario())


@pytest.mark.parametrize("after_reload", [False, True])
def test_runtime_preserves_provider_usage_without_pricing(tmp_path, after_reload):
    agent = TerminusBoxBoxAgent(logs_dir=tmp_path, model_name="openai/test")
    runtime = agent._kernel.active_runtime
    if after_reload:
        source = materialize(Path(terminus.__file__).parent, tmp_path / "successor")
        runtime = agent._kernel._load_candidate(source, "c" * 40)
    usage = runtime._extract_usage_info(SimpleNamespace(
        usage={
            "prompt_tokens": 100,
            "completion_tokens": 10,
            "prompt_tokens_details": {"cached_tokens": 20},
        },
        _hidden_params={"response_cost": 0.125},
    ))
    assert usage.prompt_tokens == 100
    assert usage.completion_tokens == 10
    assert usage.cache_tokens == 20
    assert usage.cost_usd == 0.125  # Provider-supplied metadata, not locally priced.


def test_frozen_setup_does_not_import_or_prepare_any_boxbox_mechanism(tmp_path):
    """Frozen setup must work with BOXBOX imports and setup actions prohibited."""
    script = """
import asyncio
import importlib.abc
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
class BlockBoxBox(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith((
            'perfrace.installed.terminus_boxbox',
            'boxbox.terminus_boxbox.kernel',
            'boxbox.terminus_boxbox.terminus.boxbox',
            'boxbox.terminus_boxbox.terminus.review',
        )):
            raise AssertionError('Frozen imported BOXBOX: ' + fullname)
sys.meta_path.insert(0, BlockBoxBox())
from boxbox.terminus_boxbox.terminus import Terminus
from perfrace.installed.terminus_frozen import TerminusFrozenAgent
Terminus.setup = AsyncMock()
root = Path(sys.argv[1])
environment = SimpleNamespace(
    exec=AsyncMock(side_effect=AssertionError('Unexpected permission/Git setup')),
    upload_dir=AsyncMock(side_effect=AssertionError('Unexpected editable harness deployment')),
)
agent = TerminusFrozenAgent(logs_dir=root, model_name='openai/test')
asyncio.run(agent.setup(environment))
Terminus.setup.assert_awaited_once_with(environment)
assert 'Judge' in agent.runtime.system_prompt()
"""
    subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        check=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )


def test_terminus_imports_and_runs_without_perfrace_or_boxbox(tmp_path):
    script = """
import asyncio
import importlib.abc
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
class BlockIntegrations(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith((
            'perfrace',
            'boxbox.terminus_boxbox.kernel',
            'boxbox.terminus_boxbox.terminus.boxbox',
            'boxbox.terminus_boxbox.terminus.review',
        )):
            raise AssertionError('Terminus imported an integration: ' + fullname)
sys.meta_path.insert(0, BlockIntegrations())
from boxbox.terminus_boxbox.terminus import Terminus
from boxbox.terminus_boxbox.terminus.agent import ToolCallResponse
from harbor.models.agent.context import AgentContext
agent = Terminus(logs_dir=Path(sys.argv[1]), model_name='openai/test', completion_name=None)
agent._enable_summarize = False
agent._session = SimpleNamespace(
    get_incremental_output=AsyncMock(return_value='shell'),
    is_session_alive=AsyncMock(return_value=True),
)
agent._call_llm_with_tools = AsyncMock(return_value=ToolCallResponse(content='done', tool_calls=[]))
context = AgentContext()
assert asyncio.run(agent.run('task', object(), context)) is None
assert context.metadata['completion_tool'] is None
"""
    subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        check=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )


@pytest.mark.parametrize(
    "options", [{"harness_source": "/other/harness"}, {"harness_revision": "HEAD"}]
)
def test_frozen_rejects_source_selection_instead_of_running_a_different_harness(
    tmp_path, options
):
    with pytest.raises(ValueError, match="uses the installed harness"):
        TerminusFrozenAgent(logs_dir=tmp_path, model_name="openai/test", **options)


def test_frozen_zero_budget_does_not_start_runtime(tmp_path):
    agent = TerminusFrozenAgent(logs_dir=tmp_path, model_name="openai/test")
    context = AgentContext(metadata={"perfrace_verification_requested": True})

    asyncio.run(agent.finalize("deliver", object(), context, timeout_sec=0))

    assert agent._runtime is None
    assert context.metadata["perfrace_verification_requested"] is False


@pytest.mark.parametrize("stage", ["ensure_agent_session", "run"])
def test_frozen_final_delivery_bounds_session_and_model_work(tmp_path, stage):
    agent = TerminusFrozenAgent(logs_dir=tmp_path, model_name="openai/test")
    cancelled = []

    async def block(*args):
        try:
            await asyncio.Future()
        finally:
            cancelled.append(True)

    agent._runtime = SimpleNamespace(
        configure_completion=lambda name: None,
        ensure_agent_session=AsyncMock(),
        run=AsyncMock(),
    )
    getattr(agent.runtime, stage).side_effect = block

    with pytest.raises(TimeoutError):
        asyncio.run(agent.finalize("deliver", object(), AgentContext(), timeout_sec=0.01))

    assert cancelled == [True]
    if stage == "ensure_agent_session":
        agent.runtime.run.assert_not_awaited()


def test_frozen_final_delivery_accepts_text_without_submission(tmp_path, monkeypatch):
    installed = TerminusFrozenAgent(logs_dir=tmp_path / "installed", model_name="openai/test")
    monkeypatch.setattr("boxbox.terminus_boxbox.terminus.Terminus.setup", AsyncMock())
    asyncio.run(installed.setup(object()))
    runtime = installed.runtime
    runtime.ensure_agent_session = AsyncMock()
    runtime.review = AsyncMock(side_effect=AssertionError("Unexpected review at final delivery"))

    async def deliver(instruction, environment, context):
        assert "Keep the verified candidate" in instruction
        assert "submit" not in tool_names(runtime)
        assert "finish" not in tool_names(runtime)
        assert "boxbox" not in tool_names(runtime)

    execute = "run"
    phase = AsyncMock(side_effect=deliver)
    setattr(runtime, execute, phase)
    from harbor.models.agent.context import AgentContext

    asyncio.run(installed.finalize("Keep the verified candidate", object(), AgentContext(), timeout_sec=1))
    phase.assert_awaited_once()


@pytest.mark.parametrize("completion,final", [("unknown-action", False), ("submit", True)])
def test_frozen_rejects_unavailable_completion_without_leaking_a_submission(
    tmp_path, monkeypatch, completion, final
):
    from harbor.models.agent.context import AgentContext

    agent = TerminusFrozenAgent(logs_dir=tmp_path, model_name="openai/test")
    monkeypatch.setattr("boxbox.terminus_boxbox.terminus.Terminus.setup", AsyncMock())
    asyncio.run(agent.setup(object()))
    agent.runtime.ensure_agent_session = AsyncMock()

    async def execute_runtime(instruction, environment, context):
        context.metadata = {**(context.metadata or {}), "completion_tool": completion}

    agent.runtime.run = AsyncMock(side_effect=execute_runtime)
    context = AgentContext(metadata={"perfrace_verification_requested": True})
    execute = agent.finalize if final else agent.run
    kwargs = {"timeout_sec": 1} if final else {}
    with pytest.raises(RuntimeError, match="unavailable completion tool"):
        asyncio.run(execute("task", object(), context, **kwargs))
    assert (context.metadata or {}).get("perfrace_verification_requested") is not True


def test_frozen_native_run_intercepts_text_and_preserves_submission_and_cancellation(
    tmp_path, monkeypatch
):
    from harbor.models.agent.context import AgentContext

    from boxbox.terminus_boxbox.terminus.agent import ToolCallResponse

    monkeypatch.setattr("boxbox.terminus_boxbox.terminus.Terminus.setup", AsyncMock())
    agent = TerminusFrozenAgent(logs_dir=tmp_path, model_name="openai/test")
    asyncio.run(agent.setup(object()))
    runtime = agent.runtime
    runtime._enable_summarize = False
    session = SimpleNamespace(
        is_session_alive=AsyncMock(return_value=True),
        get_incremental_output=AsyncMock(return_value="same shell"),
        send_keys=AsyncMock(),
    )
    runtime._session = session
    outcomes = iter(["first", None, "second", asyncio.CancelledError(), "final"])

    async def respond(messages):
        outcome = next(outcomes)
        if isinstance(outcome, BaseException):
            raise outcome
        if outcome == "final":
            assert tool_names(runtime) == {"execute_commands", "image_read"}
        if outcome in {"first", "second"}:
            return ToolCallResponse(
                content="",
                tool_calls=[{"id": outcome, "function": {"name": "submit", "arguments": "{}"}}],
            )
        return ToolCallResponse(content="Current candidate is ready.", tool_calls=[])

    runtime._call_llm_with_tools = AsyncMock(side_effect=respond)
    context = AgentContext()

    async def scenario():
        await agent.run("Optimize this task", object(), context)
        assert context.metadata["perfrace_verification_requested"] is True
        assert context.metadata["completion_tool"] == "submit"
        assert context.metadata["n_episodes"] == 1
        await agent.resume("Judge feedback", object(), context)
        assert context.metadata["perfrace_verification_requested"] is True
        assert context.metadata["completion_tool"] == "submit"
        assert context.metadata["n_episodes"] == 2
        with pytest.raises(asyncio.CancelledError):
            await agent.resume("Inspect the candidate", object(), context)
        assert (context.metadata or {}).get("perfrace_verification_requested") is not True
        assert context.metadata["completion_tool"] is None
        await agent.finalize("Deliver the best candidate", object(), context, timeout_sec=1)
        assert (context.metadata or {}).get("perfrace_verification_requested") is not True
        assert context.metadata["completion_tool"] is None

    asyncio.run(scenario())
    assert runtime._session is session
    assert runtime.task_instruction == "Optimize this task"
    messages = runtime._pending_chat_state["messages"]
    assert any("Judge feedback" in message.get("content", "") for message in messages)
    assert runtime._call_llm_with_tools.await_count == 5
    session.send_keys.assert_awaited_once_with("C-c", block=False, min_timeout_sec=0.0)


def test_frozen_host_model_endpoint_preserves_container_endpoint(tmp_path, monkeypatch):
    endpoint = "http://host.docker.internal:18081/v1"
    agent = TerminusFrozenAgent(
        logs_dir=tmp_path,
        model_name="openai/test",
        extra_env={"LLM_BASE_URL": endpoint, "LLM_API_KEY": "test-key"},
    )
    monkeypatch.setattr("boxbox.terminus_boxbox.terminus.Terminus.setup", AsyncMock())
    asyncio.run(agent.setup(object()))
    runtime = agent.runtime
    assert runtime._llm._api_base == "http://127.0.0.1:18081/v1"
    assert runtime._extra_env["LLM_BASE_URL"] == endpoint


def test_frozen_propagates_submit_without_leaking_intent_across_resumes(
    tmp_path: Path, monkeypatch
) -> None:
    agent = TerminusFrozenAgent(logs_dir=tmp_path, model_name="openai/test")
    monkeypatch.setattr("boxbox.terminus_boxbox.terminus.Terminus.setup", AsyncMock())
    asyncio.run(agent.setup(object()))
    runtime = agent.runtime
    runtime.ensure_agent_session = AsyncMock()
    execute = "run"
    submitted = "submit"
    outcomes = iter([submitted, None, submitted, asyncio.CancelledError()])

    async def execute_runtime(instruction, environment, context):
        outcome = next(outcomes)
        if isinstance(outcome, BaseException):
            raise outcome
        context.metadata = {**(context.metadata or {}), "completion_tool": outcome}
        return None

    setattr(runtime, execute, AsyncMock(side_effect=execute_runtime))
    environment = object()
    context = AgentContext(metadata={"other": "preserved"})
    asyncio.run(agent.run("task", environment, context))
    assert context.metadata["perfrace_verification_requested"] is True
    asyncio.run(agent.resume("verification feedback", environment, context))
    assert (context.metadata or {}).get("perfrace_verification_requested") is not True
    asyncio.run(agent.resume("trial continuation", environment, context))
    assert context.metadata["perfrace_verification_requested"] is True
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(agent.resume("another turn", environment, context))
    assert (context.metadata or {}).get("perfrace_verification_requested") is not True
    assert context.metadata["other"] == "preserved"
    assert agent.runtime is runtime
