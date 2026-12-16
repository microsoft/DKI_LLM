"""Evolvable TerminusBoxBox review and candidate preparation."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import TYPE_CHECKING

from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from harbor.models.trial.paths import EnvironmentPaths

from boxbox.terminus_boxbox.kernel.interfaces import (
    FaultReport,
    ReviewResult,
    Trap,
)
from boxbox.terminus_boxbox.kernel.lifecycle import (
    FAULT_LOG,
    HARNESS_DIR,
    RUNTIME_STATE_DIR,
    prepare_runtime_state_dir,
)
from boxbox.terminus_boxbox.kernel.validation import VALIDATION_PYTHON

from .tmux_session import TmuxSession

if TYPE_CHECKING:
    from .boxbox import ReviewContextCapture, ReviewContextWindow, TerminusBoxBox

FEEDBACK_FILE = f"{RUNTIME_STATE_DIR}/review-feedback.txt"
TASK_CONTEXT_PREFIX = "Original target task:\n"


def read_trajectory(path: Path, through_sequence: int, *, start: int, end: int) -> str:
    """Return unchanged JSONL records within this review's task evidence boundary."""
    if type(start) is not int or type(end) is not int or not 1 <= start <= end:
        raise ValueError("start and end must be integers with 1 <= start <= end")
    if end > through_sequence:
        raise ValueError(f"This review has task records only through sequence {through_sequence}")
    lines = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            sequence = json.loads(line)["sequence"]
            if sequence > end:
                break
            if sequence >= start:
                lines.append(line)
    if len(lines) != end - start + 1:
        raise ValueError(f"Task trajectory is missing records in range {start} through {end}")
    return "".join(lines)


def _format_context_window(window: ReviewContextWindow) -> str:
    """Format authoritative mechanical bounds for the incremental context."""
    if not window.record_count:
        return "- records: 0\n- phases present: none"
    phases = ", ".join(str(phase.phase) for phase in window.phases)
    phase_details = "\n".join(
        (
            f"  - phase {phase.phase}: {phase.step_count} steps, "
            f"{'complete' if phase.complete else 'incomplete'}"
        )
        for phase in window.phases
    )
    return (
        f"- sequences: {window.first_sequence} through {window.last_sequence}\n"
        f"- records: {window.record_count}\n"
        f"- phases present: {phases}\n"
        f"{phase_details}"
    )


def build_prompt(
    environment: BaseEnvironment,
    *,
    sequence: int,
    fault_report: FaultReport | None,
    feedback_enabled: bool,
    epoch_window: ReviewContextWindow,
    delta_window: ReviewContextWindow,
) -> str:
    """Build this review's instruction from runtime-owned resources."""
    if fault_report is None:
        problem = ""
    else:
        interval = (
            f"after {fault_report.last_reviewed_at} and through {fault_report.latest_event_at}"
            if fault_report.last_reviewed_at is not None
            else f"through {fault_report.latest_event_at}"
        )
        problem = f"""
## Current fault report
Read events in {FAULT_LOG} with timestamps {interval}. Determine how they affect
this review.
"""
    if feedback_enabled:
        feedback_state = "enabled"
    else:
        feedback_state = "unavailable for this transition"
    return f"""\
## Review transition {sequence}

## Session state
- target workspace: {environment.task_env_config.workdir}
- Task trajectory: {EnvironmentPaths.agent_dir}/review-trajectory.jsonl
- Task trap states: {EnvironmentPaths.agent_dir}/traps/*.json (entry state, before trap handling)
- Current review trajectory: {EnvironmentPaths.agent_dir}/transitions/{sequence:04d}/review/trajectory.json
- Current review raw terminal stream: {EnvironmentPaths.agent_dir}/runtime-review-{sequence:04d}.pane
- Model-call records, when recording is configured: /logs/model-calls.jsonl
  and /logs/model-calls/*.jsonl for new replay sessions
- harness repository: {HARNESS_DIR}
- harness validation Python: {VALIDATION_PYTHON} (also `$HARNESS_PYTHON`)
- Review feedback: {feedback_state}
{problem}

## Accepted-harness context window
{_format_context_window(epoch_window)}

## New context delta
{_format_context_window(delta_window)}

Use `read_trajectory(start, end)` to read complete raw task records by inclusive
sequence range, directly into the conversation. The ranges above locate
new task records and records since the current harness was accepted. Choose
records relevant to your investigation, and consult earlier history as needed.
Other raw files remain accessible with terminal tools or Python. Preserve useful
references by file and sequence number.

Use this execution's evidence to improve the harness. Inspect the current runtime
`HEAD` and status before editing. The target workspace is read-only.
"""


async def prepare_artifacts(
    runtime: TerminusBoxBox,
    reviewer: TerminusBoxBox,
    environment: BaseEnvironment,
    *,
    feedback_enabled: bool,
) -> ReviewContextCapture:
    """Capture task evidence boundaries and prepare the review feedback file."""
    reviewer.logs_dir.mkdir(parents=True, exist_ok=True)
    # Review reads named artifacts written by another UID. Restored parent
    # directories must permit traversal without granting listing or write access.
    directory = runtime.logs_dir
    for part in reviewer.logs_dir.relative_to(directory).parts:
        directory /= part
        directory.chmod(directory.stat().st_mode | 0o111)
    capture = runtime.capture_review_context()
    trajectory = runtime.logs_dir / "review-trajectory.jsonl"
    reviewer._task_trajectory = (trajectory, capture.through_sequence)
    if trajectory.exists():
        # The review terminal runs under a different UID from the log writer.
        trajectory.chmod(0o644)
    await prepare_runtime_state_dir(environment)
    if feedback_enabled:
        reset_feedback = await environment.exec(
            (f": > {shlex.quote(FEEDBACK_FILE)} && chmod 644 {shlex.quote(FEEDBACK_FILE)}"),
            cwd=HARNESS_DIR,
            timeout_sec=30,
            user=environment.default_user,
        )
        if reset_feedback.return_code != 0:
            raise RuntimeError(
                reset_feedback.stdout or reset_feedback.stderr or "failed to reset Agent feedback"
            )
    return capture


async def prepare_reviewer(
    runtime: TerminusBoxBox,
    reviewer: TerminusBoxBox,
    environment: BaseEnvironment,
    *,
    sequence: int,
) -> None:
    """Start a fresh review conversation and terminal as the task user."""
    reviewer.logs_dir.mkdir(parents=True, exist_ok=True)
    reviewer.configure_review_phase(
        policy=runtime.boxbox_policy(),
    )
    task_message = {
        "role": "user",
        "content": f"{TASK_CONTEXT_PREFIX}{runtime.task_instruction}",
    }
    reviewer.set_chat_state_for_next_run(
        {
            "schema_version": 1,
            "messages": [
                {"role": "system", "content": reviewer.system_prompt()},
                task_message,
            ],
        }
    )
    reviewer._session = TmuxSession(
        session_name=f"runtime-review-{sequence:04d}",
        environment=environment,
        logging_path=EnvironmentPaths.agent_dir / f"runtime-review-{sequence:04d}.pane",
        local_asciinema_recording_path=None,
        remote_asciinema_recording_path=None,
        pane_width=reviewer._tmux_pane_width,
        pane_height=reviewer._tmux_pane_height,
        extra_env={
            **reviewer._extra_env,
            "HARNESS_PYTHON": VALIDATION_PYTHON,
            "HARNESS_MODEL_CONFIG": json.dumps({
                "model_name": reviewer._model_name,
                "temperature": reviewer._temperature,
                "reasoning_effort": reviewer._reasoning_effort,
                "model_info": reviewer._llm._model_info,
                "use_responses_api": reviewer._llm._use_responses_api,
                "llm_kwargs": {
                    key: value for key, value in (reviewer._llm_kwargs or {}).items()
                    if key != "api_key"
                },
            }),
        },
        user=environment.default_user,
    )
    await reviewer._session.start()


async def run(
    runtime: TerminusBoxBox,
    environment: BaseEnvironment,
    context: AgentContext,
    *,
    sequence: int,
    reviewer: TerminusBoxBox,
    fault_report: FaultReport | None,
    feedback_enabled: bool,
) -> ReviewResult:
    """Run an independent review conversation under the transition timeout."""
    capture = await prepare_artifacts(
        runtime,
        reviewer,
        environment,
        feedback_enabled=feedback_enabled,
    )
    await prepare_reviewer(runtime, reviewer, environment, sequence=sequence)
    prompt = build_prompt(
        environment,
        sequence=sequence,
        fault_report=fault_report,
        feedback_enabled=feedback_enabled,
        epoch_window=capture.epoch,
        delta_window=capture.delta,
    )
    reviewer.set_task_instruction(prompt)
    original_validate = reviewer._validate_tool_batch
    audit_requested = False

    def validate_completion(calls):
        nonlocal audit_requested
        rejection = original_validate(calls)
        if rejection:
            return rejection
        if not audit_requested and any(
            call.get("function", {}).get("name") == reviewer._completion_tool_name
            for call in calls
        ):
            audit_requested = True
            return (
                "Before finishing, audit your comparable baseline or reproduction check. "
                "Identify the recorded interaction, its task-required result, and the "
                "experiment run against both the starting revision and the candidate. "
                "Check each experiment's launcher source record to confirm the selected revision. "
                "For an action or observation change, reproduce the original failure using the "
                "baseline's recorded actions and relevant saved state through its real execution path; "
                "a simulated failure or a successful command in a fresh session does not establish "
                "that reproduction. Compare the candidate on the same task requirement and relevant "
                "starting conditions, using each version's available tools and execution strategy. "
                "An unknown-function error from asking the baseline to call a candidate-only tool "
                "does not demonstrate a task failure. For "
                "a policy change, compare decisions from the same recorded task context. "
                "If that comparison is missing, run it now before claiming a repair. "
                "Keep the task inputs and success criterion fixed. For a claimed repair, show the "
                "independently established expected result, the baseline's concrete mismatch, and "
                "the candidate's result under the same check. If the baseline passes, this case has "
                "not reproduced the failure. Verify the information or effect actually delivered; "
                "filenames, exit codes, and tool-reported success flags do not establish it. "
                "If both versions pass, measure any claimed cost or latency benefit separately. "
                "Preserve the experiment, expected result, and both revisions' actual results "
                "in your handoff, then finish again."
            )
        return None

    reviewer._validate_tool_batch = validate_completion
    try:
        trap = await reviewer.run_until_trap(prompt, environment, context)
        if trap is not None and (not isinstance(trap, Trap) or trap.cause != "submit"):
            raise RuntimeError(f"Review ended with an unsupported trap: {trap!r}")
        feedback_ready = False
        if feedback_enabled:
            feedback_check = await environment.exec(
                (
                    f"if [ ! -s {shlex.quote(FEEDBACK_FILE)} ] || "
                    f"! grep -q '[^[:space:]]' {shlex.quote(FEEDBACK_FILE)}; then "
                    "printf 'empty\\n'; "
                    f'elif [ "$(wc -c < {shlex.quote(FEEDBACK_FILE)})" -le 65536 ]; then '
                    "printf 'present\\n'; "
                    "else printf 'oversize\\n'; fi"
                ),
                cwd=HARNESS_DIR,
                timeout_sec=30,
                user=environment.default_user,
            )
            if feedback_check.return_code != 0:
                raise RuntimeError(
                    feedback_check.stdout
                    or feedback_check.stderr
                    or "failed to inspect Agent feedback"
                )
            feedback_status = feedback_check.stdout.strip()
            if feedback_status == "present":
                feedback_ready = True
                await environment.download_file(
                    source_path=FEEDBACK_FILE,
                    target_path=reviewer.logs_dir / "review-feedback.txt",
                )
            elif feedback_status != "empty":
                raise RuntimeError("Review feedback exceeds 65536 bytes")
        runtime.mark_review_context_presented(
            capture.through_sequence,
            capture.through_offset,
        )
        if feedback_ready:
            runtime.mark_review_feedback_ready()
        return ReviewResult(
            context_through_sequence=capture.through_sequence,
            context_through_offset=capture.through_offset,
        )
    finally:
        reviewer._validate_tool_batch = original_validate
        if reviewer._session is not None:
            await reviewer._session.stop()
