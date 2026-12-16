"""Agent-independent continuation prompts and verifier feedback."""

from __future__ import annotations

from perfrace.run.types import Measurement, VerifierVerdict

JUDGE_VERDICT_INSTRUCTIONS: dict[VerifierVerdict, str] = {
    "CORRECT": (
        "Last checkpoint: CORRECT, {value} {unit}. Continue from the current "
        "workspace and use this result as evidence for what to do next."
    ),
    "WRONG_ANSWER": (
        "Last checkpoint: WRONG_ANSWER -- your last change broke correctness. "
        "Fix that first, before any new optimization. Check every workload you "
        "can run locally, not just the one you time yourself: your score "
        "depends on staying correct on workloads you cannot see directly, so a "
        "change that only looks correct on the timed workload is not enough."
    ),
    "OOM": (
        "Last checkpoint: OOM -- your last change used enough memory to get "
        "killed by the kernel OOM killer. Investigate memory usage before "
        "attempting any further optimization."
    ),
    "RUNTIME_ERROR": (
        "Last checkpoint: RUNTIME_ERROR -- the test script exited without "
        "producing a measurement (a crash or a build failure). Confirm the "
        "project still builds and runs at all before doing anything else."
    ),
    "TIMEOUT": (
        "Last checkpoint: TIMEOUT -- the verifier did not finish within its "
        "time budget. Correctness remains unconfirmed."
    ),
    "VERIFIER_ERROR": (
        "Last checkpoint: VERIFIER_ERROR -- the verifier itself failed "
        "unexpectedly (not a normal pass/fail outcome). Confirm the project "
        "is in a sane, buildable, correct state before continuing."
    ),
}

MISSING_JUDGE_REPORT_INSTRUCTION = (
    "No verifier report is available from your last checkpoint. Confirm the "
    "project still builds and produces correct output before doing anything else."
)

TEXT_RETURN_INSTRUCTION = (
    "The original optimization task is still active. Continue from the current "
    "workspace and session."
)

MEASUREMENT_CONFIRMATION = """\
Original optimization task:
{original_task}

Current terminal state:
{terminal_output}

You requested official evaluation of the current candidate.

[!] Submission checklist
Complete every item with evidence from the current trajectory:
- Candidate delta [TODO/DONE]: Identify the substantive candidate change made
  since task start or the most recent submit.
- Correctness [TODO/DONE]: Record the local end-to-end correctness command and
  successful result for the exact current candidate.
- Performance [TODO/DONE]: Record comparable workload measurements for the
  current candidate and the initial baseline or most recent official result.
- Signal [TODO/DONE]: Confirm that the measured speedup exceeds observed noise
  or variability.

When every item is DONE, call {completion_tool} again. Continue target research
or call self_rewrite while completing the checklist."""


def instruction_after_judge_result(measurement: Measurement | None) -> str:
    """Return agent-independent feedback for the latest verifier outcome."""
    if measurement is None:
        return MISSING_JUDGE_REPORT_INSTRUCTION
    return JUDGE_VERDICT_INSTRUCTIONS[measurement.verdict].format(
        value=measurement.value,
        unit=measurement.unit,
    )


def instruction_after_text_return() -> str:
    """Continue the active task after an ordinary text return."""
    return TEXT_RETURN_INSTRUCTION


def instruction_after_execution_interruption() -> str:
    """Recover target work without inventing an evaluation of a partial workspace."""
    return (
        "The previous execution segment was interrupted. No official evaluation "
        "was run for that segment. Inspect the preserved workspace and terminal "
        "state before repeating work; interrupted commands may have partially completed.\n\n"
        f"{TEXT_RETURN_INSTRUCTION}"
    )
