"""Fixed-per-trial TerminusBoxBox transition mechanism."""

from __future__ import annotations

import asyncio
import copy
import importlib
import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import traceback
import uuid
from dataclasses import asdict
from datetime import UTC, datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from . import validation
from .interfaces import (
    FaultReport,
    KernelState,
    ReviewResult,
    Runtime,
    RuntimeState,
    Trap,
)

# Keep the live repository and recovery state outside task scratch space.
HARNESS_STATE_DIR = "/opt/boxbox"
HARNESS_DIR = f"{HARNESS_STATE_DIR}/harness"
RUNTIME_STATE_NAME = ".runtime"
RUNTIME_STATE_DIR = f"{HARNESS_DIR}/{RUNTIME_STATE_NAME}"
FAULT_LOG = f"{RUNTIME_STATE_DIR}/faults.jsonl"
TRANSITION_TIMEOUT = 3000
RESUME_NUDGE = (
    "Use the available evidence to choose the next concrete research step and "
    "make substantive progress. Do not repeat completed checks or summarize "
    "the same conclusions merely to stay active.\n\n"
    "Official verification elapsed time is deducted from the same remaining "
    "work budget as optimization."
)
INSTRUCTION_AFTER_REVIEW_RETAINED = (
    "The independent harness review is complete. Continue the original task "
    "with the current harness."
)
INSTRUCTION_AFTER_REVIEW_ACTIVATED = (
    "The independent harness review is complete. Continue the original task "
    "with the activated harness."
)
INSTRUCTION_AFTER_REVIEW_FAILURE = (
    "The harness review transition failed. Continue the original task with "
    "the restored harness."
)
INSTRUCTION_AFTER_RUNTIME_FAULT = (
    "The previous runtime phase ended with a fault. Inspect the preserved "
    "target state before repeating any interrupted work."
)
INSTRUCTION_AFTER_RUNTIME_ROLLBACK = (
    "The provisional runtime faulted and was rolled back to the confirmed "
    "runtime with a fresh terminal shell. Workspace and Git state remain, "
    "but shell-local state and interrupted command completion are ambiguous. "
    "Inspect the workspace, canonical trajectory, and fault evidence before continuing."
)


async def prepare_harness_permissions(environment: BaseEnvironment) -> None:
    """Give the task and review user ownership of the editable harness."""
    identity = await environment.exec(
        "id -u && id -g", user=environment.default_user, timeout_sec=30,
    )
    ids = (identity.stdout or "").split()
    if identity.return_code != 0 or len(ids) != 2 or not all(i.isdecimal() for i in ids):
        raise RuntimeError("Cannot resolve the task user's UID and GID")
    ownership = await environment.exec(
        f"chown -R {ids[0]}:{ids[1]} {shlex.quote(HARNESS_DIR)}",
        user="root", timeout_sec=60,
    )
    if ownership.return_code != 0:
        raise RuntimeError(
            ownership.stdout or ownership.stderr or "failed to configure harness permissions"
        )


async def prepare_runtime_state_dir(environment: BaseEnvironment) -> None:
    """Create runtime state with the shared harness owner's permissions."""
    state = await environment.exec(
        (
            f"mkdir -p {shlex.quote(RUNTIME_STATE_DIR)} && "
            f"chown --reference={shlex.quote(HARNESS_DIR)} {shlex.quote(RUNTIME_STATE_DIR)}"
        ),
        cwd=HARNESS_DIR,
        timeout_sec=30,
        user="root",
    )
    if state.return_code != 0:
        raise RuntimeError(
            state.stdout or state.stderr or "failed to prepare shared runtime state"
        )


class Kernel:
    """Validate, activate, retain, or roll back commit-addressed runtimes."""

    def __init__(
        self,
        *,
        runtime_class: type[Runtime],
        logs: Path,
        constructor: dict[str, Any],
    ) -> None:
        self._logs = logs
        self._constructor = dict(constructor)
        self._active = self._create_runtime(runtime_class)
        self._active_commit: str | None = None
        self._confirmed = self._active
        self._confirmed_commit: str | None = None
        self._sequence = 0
        self._transitioning = False
        self._last_reviewed_fault_at: str | None = None
        self._state = KernelState.TASK_READY
        self._trap: Trap | None = None

    @property
    def state(self) -> KernelState:
        """Return the execution boundary reached by the last operation."""
        return self._state

    @property
    def trap(self) -> Trap | None:
        """Return the task trap awaiting handling or return to the runtime."""
        return self._trap

    def finish(self) -> None:
        """Close agent execution; final Judge measurement belongs to the host."""
        self._trap = None
        self._state = KernelState.DONE

    @property
    def active_runtime(self) -> Runtime:
        """Return the runtime selected by the latest completed transition."""
        return self._active

    @property
    def active_commit(self) -> str:
        """Return the selected runtime commit."""
        if self._active_commit is None:
            raise RuntimeError("Kernel has not been bound to an initial commit")
        return self._active_commit

    @property
    def confirmed_runtime(self) -> Runtime:
        """Return the last runtime that reached a later voluntary review."""
        return self._confirmed

    @property
    def confirmed_commit(self) -> str:
        """Return the last confirmed runtime commit."""
        if self._confirmed_commit is None:
            raise RuntimeError("Kernel has not been bound to an initial commit")
        return self._confirmed_commit

    @property
    def has_provisional_runtime(self) -> bool:
        """Return whether the active runtime is awaiting confirmation."""
        return self._active is not self._confirmed

    @property
    def sequence(self) -> int:
        """Return the number of completed or entered review transitions."""
        return self._sequence

    def bind(self, *, commit: str) -> None:
        """Bind the fixed Kernel to the trial's initial runtime commit."""
        self._validate_sha(commit, "Initial runtime commit")
        if self._active_commit is not None:
            raise RuntimeError("Kernel is already bound")
        self._active_commit = commit
        self._confirmed_commit = commit

    def snapshot(self) -> dict[str, Any]:
        """Save an unhandled REVIEW_READY entry; environment and logs are host-owned."""
        if (
            self.state is not KernelState.REVIEW_READY
            or self._transitioning
            or self._trap is None
            or self._trap.result is not None
        ):
            raise RuntimeError("Snapshot requires an unhandled REVIEW_READY entry")
        # _enter confirms or rolls back provisional code before exposing REVIEW_READY.
        if self.has_provisional_runtime:
            raise RuntimeError("REVIEW_READY entry still has a provisional runtime")
        return json.loads(json.dumps({
            "schema_version": 1,
            "state": self.state.value,
            "sequence": self.sequence,
            "trap": asdict(self._trap),
            "active_commit": self.active_commit,
            "confirmed_commit": self.confirmed_commit,
            "last_reviewed_fault_at": self._last_reviewed_fault_at,
            "runtime": self.active_runtime.snapshot(),
        }, allow_nan=False))

    def restore(self, snapshot: dict[str, Any], *, source: Path) -> None:
        """Load a saved REVIEW_READY entry from its materialized harness source.

        The host restores files and evidence before calling this method. It
        supplies current constructor settings, including log paths and model
        credentials. No setup, trap entry, terminal, or model call runs here.
        """
        if self._active_commit is not None or self.state is not KernelState.TASK_READY:
            raise RuntimeError("Restore requires a fresh Kernel")
        data = copy.deepcopy(snapshot)
        if type(data.get("schema_version")) is not int or data["schema_version"] != 1:
            raise ValueError("Unsupported Kernel snapshot version")
        if data["state"] != KernelState.REVIEW_READY.value:
            raise ValueError("Kernel snapshot must be at REVIEW_READY")
        sequence = data["sequence"]
        if type(sequence) is not int or sequence < 1:
            raise ValueError("Kernel snapshot review sequence must be positive")
        commit = data["active_commit"]
        self._validate_sha(commit, "Snapshot active commit")
        if data["confirmed_commit"] != commit:
            raise ValueError("REVIEW_READY snapshot must have a confirmed runtime")
        trap = Trap(**data["trap"])
        if trap.cause not in ("boxbox", "fault") or trap.result is not None:
            raise ValueError("Kernel snapshot must contain an unhandled review trap")
        self._validate_sha(trap.origin, "Snapshot trap origin")
        if trap.cause == "fault":
            if not isinstance(trap.fault, str) or not trap.fault:
                raise ValueError("Fault trap must reference its fault event")
        elif trap.fault is not None:
            raise ValueError("Boxbox trap cannot reference a triggering fault")
        last_reviewed = data["last_reviewed_fault_at"]
        if last_reviewed is not None and not isinstance(last_reviewed, str):
            raise ValueError("Invalid last reviewed fault timestamp")
        if not isinstance(data["runtime"], dict):
            raise TypeError("Runtime snapshot must be a dictionary")
        runtime = self._load_candidate(source, commit)
        self._validate_candidate(runtime)
        runtime.restore(data["runtime"])
        # Publish only after loading and importing succeed, so failed restores
        # leave this Kernel unbound and available for a corrected attempt.
        self._active = self._confirmed = runtime
        self._active_commit = self._confirmed_commit = commit
        self._sequence = sequence
        self._last_reviewed_fault_at = last_reviewed
        self._trap = trap
        self._state = KernelState.REVIEW_READY

    def _confirm_active_runtime(self) -> None:
        """Promote the active provisional runtime at a voluntary review boundary."""
        self._confirmed = self._active
        self._confirmed_commit = self.active_commit

    @staticmethod
    def _merge_context(context: AgentContext, addition: AgentContext) -> None:
        """Accumulate one Kernel-managed runtime or review segment."""
        context.n_input_tokens = (context.n_input_tokens or 0) + (addition.n_input_tokens or 0)
        context.n_output_tokens = (context.n_output_tokens or 0) + (addition.n_output_tokens or 0)
        context.n_cache_tokens = (context.n_cache_tokens or 0) + (addition.n_cache_tokens or 0)
        if addition.cost_usd is not None:
            context.cost_usd = (context.cost_usd or 0.0) + addition.cost_usd
        context.rollout_details = [
            *(context.rollout_details or []),
            *(addition.rollout_details or []),
        ]
        if addition.metadata:
            metadata = dict(context.metadata or {})
            segments = list(metadata.get("internal_segments", []))
            segments.append(addition.metadata)
            metadata.update(addition.metadata)
            metadata["internal_segments"] = segments
            context.metadata = metadata

    async def setup(
        self,
        environment: BaseEnvironment,
        *,
        workdir: str,
        source: Path,
    ) -> None:
        """Deploy editable harness source, then load its initial runtime."""
        created = await environment.exec(
            f"install -d -m 755 {shlex.quote(HARNESS_STATE_DIR)} {shlex.quote(HARNESS_DIR)}",
            cwd=workdir,
            timeout_sec=30,
            user="root",
        )
        if created.return_code != 0:
            raise RuntimeError(
                created.stdout or created.stderr or "failed to create harness repository"
            )
        await environment.upload_dir(
            source_dir=source,
            target_dir=HARNESS_DIR,
        )
        initialized = await environment.exec(
            (
                "git init -q && "
                "git symbolic-ref HEAD refs/heads/main && "
                "git config user.email 'runtime@terminus-boxbox.local' && "
                "git config user.name 'runtime' && "
                f"printf '{RUNTIME_STATE_NAME}/\\n__pycache__/\\n*.pyc\\n' > .gitignore && "
                "git add -A && "
                "git commit -q -m 'runtime: initial TerminusBoxBox' && "
                "git tag baseline && "
                "git rev-parse HEAD"
            ),
            cwd=HARNESS_DIR,
            timeout_sec=120,
            user="root",
        )
        lines = (initialized.stdout or "").strip().splitlines()
        if initialized.return_code != 0 or len(lines) != 1:
            raise RuntimeError(
                initialized.stdout
                or initialized.stderr
                or "failed to initialize TerminusBoxBox runtime Git"
            )
        await prepare_harness_permissions(environment)
        await validation.setup(environment, logs=self._logs)
        self.bind(commit=lines[0])
        # Load the prepared copy, so both execution and newly forked reviewers
        # use the configured, editable prompts rather than installed defaults.
        initial = self._load_candidate(source, self.active_commit)
        self._validate_candidate(initial)
        self._active = self._confirmed = initial

    async def step(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
        *,
        review: bool = True,
        initial_task: bool = False,
    ) -> Trap | None:
        """Execute the current state, returning review boundaries to the adapter.

        Stepping from REVIEW_READY executes review and fills the trap's result.
        Returning to TASK_READY consumes that record and delivers its result once.
        SUBMIT receives Judge feedback from the caller; review feedback is
        rendered from the transition summary.
        Setting review=False overrides trap return with final-delivery input.
        """
        match self.state:
            case KernelState.DONE:
                raise RuntimeError("Cannot step a completed Kernel")
            case KernelState.REVIEW_READY:
                await self._run_review(environment, context)
                return self._trap
            case KernelState.REVIEW_DONE:
                self._state = KernelState.TASK_READY
                initial_task = False
            case KernelState.TASK_READY:
                pass
        instruction = self._return(instruction, review=review)
        return await self._run_task(
            instruction, environment, context, review=review, initial_task=initial_task,
        )

    def _return(self, instruction: str, *, review: bool) -> str:
        """Deliver a handled trap's result once, then release its record."""
        trap = self._trap
        if trap is None:
            return instruction
        if review:
            if trap.cause == "submit":
                trap.result = {"feedback": instruction}
                instruction = trap.result["feedback"]
            else:
                result = trap.result
                if result is None:
                    raise RuntimeError("Cannot return from an unhandled trap")
                if result["error"] is not None:
                    instruction = INSTRUCTION_AFTER_REVIEW_FAILURE
                elif result["outcome"] == "provisional":
                    instruction = INSTRUCTION_AFTER_REVIEW_ACTIVATED
                else:
                    instruction = INSTRUCTION_AFTER_REVIEW_RETAINED
                if trap.cause == "fault":
                    recovery = (
                        INSTRUCTION_AFTER_RUNTIME_ROLLBACK
                        if trap.origin != result["lineage"]["previous_commit"]
                        else INSTRUCTION_AFTER_RUNTIME_FAULT
                    )
                    instruction = f"{instruction}\n\n{recovery}"
        self._trap = None
        return instruction

    async def _run_task(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
        *,
        review: bool,
        initial_task: bool,
    ) -> Trap | None:
        runtime = self.active_runtime
        segment = AgentContext()
        segment_id = uuid.uuid4().hex
        self._record_runtime_segment(segment_id, "start", phase="task" if review else "no_review")
        trap: Trap | None = None
        runtime_fault: Exception | None = None
        try:
            await runtime.ensure_agent_session()
            runtime.configure_target_phase(
                boxbox_enabled=review,
            )
            prompt = instruction
            if not initial_task:
                if review:
                    prompt = f"{prompt}\n\n{RESUME_NUDGE}"
                prompt = runtime.prepare_resume(prompt)
            trap = await runtime.run_until_trap(
                prompt,
                environment,
                segment,
            )
            if trap is not None and (
                not isinstance(trap, Trap) or trap.cause not in ("submit", "boxbox")
            ):
                raise RuntimeError(f"Unsupported runtime trap: {trap!r}")
        except Exception as error:
            if not review:
                raise
            runtime_fault = error
        finally:
            self._merge_context(context, segment)
            error = runtime_fault or sys.exception()
            self._record_runtime_segment(
                segment_id,
                "end",
                phase="task" if review else "no_review",
                trap=(
                    trap.cause
                    if isinstance(trap, Trap) and trap.cause in ("submit", "boxbox")
                    else None
                ),
                error_type=type(error).__name__ if error is not None else None,
                input_tokens=segment.n_input_tokens or 0,
                output_tokens=segment.n_output_tokens or 0,
                cache_tokens=segment.n_cache_tokens or 0,
            )
        if runtime_fault is not None:
            return await self._enter(Trap(cause="fault"), environment, fault=runtime_fault)
        if trap is None:
            return None
        if trap.cause == "boxbox" and not review:
            raise RuntimeError("Runtime requested self-review while review is disabled")
        return await self._enter(trap, environment)

    async def _enter(
        self,
        trap: Trap,
        environment: BaseEnvironment,
        *,
        fault: Exception | None = None,
    ) -> Trap:
        """Capture task provenance, then dispatch its request or runtime fault."""
        if self.state is not KernelState.TASK_READY or self._trap is not None:
            raise RuntimeError(f"Cannot enter a trap from {self.state.value}")
        trap.origin = self._active_commit
        # Capture the faulting implementation and resources before recovery can
        # replace them. Submission and voluntary review use the same boundary.
        await self._save_trap_state(trap)
        self._trap = trap
        if trap.cause == "submit":
            return trap
        if self.has_provisional_runtime:
            if trap.cause == "fault":
                await self._rollback_provisional_runtime(environment)
            else:
                self._confirm_active_runtime()
        self._sequence += 1
        transition_dir = self._logs / "transitions" / f"{self.sequence:04d}"
        transition_dir.mkdir(parents=True, exist_ok=True)
        if fault is not None:
            try:
                trap.fault = await self._append_fault(
                    environment,
                    transition_dir,
                    source="runtime",
                    stage="runtime_execution",
                    candidate_commit=None,
                    error=fault,
                    include_traceback=True,
                    active_commit=trap.origin,
                )
            except Exception as error:
                raise RuntimeError("Failed to append runtime fault") from error
        self._state = KernelState.REVIEW_READY
        return trap

    async def _save_trap_state(self, trap: Trap) -> None:
        """Persist runtime-defined evidence at entry, including capture failures."""
        record = {
            "schema_version": 1,
            "timestamp": datetime.now(UTC).isoformat(),
            "cause": trap.cause,
            "origin": trap.origin,
            "runtime": None,
            "error": None,
        }
        try:
            # A broken component must not indefinitely delay trap handling.
            async with asyncio.timeout(30):
                state = await self.active_runtime.capture_state()
            if not isinstance(state, RuntimeState):
                raise TypeError("Runtime capture must return RuntimeState")
            record["runtime"] = json.loads(json.dumps(state.data, allow_nan=False))
        except Exception as error:  # noqa: BLE001 -- Capture failure must preserve trap handling.
            record["error"] = {"type": type(error).__name__, "message": str(error)}

        relative = Path("traps") / f"{uuid.uuid4().hex}.json"
        path = self._logs / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        self._logs.chmod(self._logs.stat().st_mode | 0o111)
        path.parent.chmod(0o755)
        temporary = path.with_suffix(".tmp")
        try:
            temporary.write_text(json.dumps(record, ensure_ascii=True) + "\n", encoding="utf-8")
            temporary.chmod(0o644)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        trap.state = relative.as_posix()

    def _record_runtime_segment(self, segment_id: str, event: str, **fields: Any) -> None:
        """Associate target execution intervals with the selected harness source."""
        self._logs.mkdir(parents=True, exist_ok=True)
        record = {
            "schema_version": 1,
            "segment_id": segment_id,
            "event": event,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "active_commit": self._active_commit,
            "confirmed_commit": self._confirmed_commit,
            "review_sequence": self._sequence,
            **fields,
        }
        with (self._logs / "runtime-segments.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")

    async def _run_review(
        self,
        environment: BaseEnvironment,
        parent_context: AgentContext,
    ) -> None:
        """Execute the prepared review and stop before task continuation."""
        trap = self._trap
        assert trap is not None
        if trap.result is not None:
            raise RuntimeError("Cannot repeat a completed trap handler")
        if self._transitioning:
            raise RuntimeError("A TerminusBoxBox transition is already in flight")
        self._transitioning = True
        runtime = self.active_runtime
        sequence = self.sequence
        transition_dir = self._logs / "transitions" / f"{sequence:04d}"
        context = AgentContext()
        previous_commit = self.active_commit
        candidate_commit: str | None = None
        candidate: Runtime | None = None
        exported: RuntimeState | None = None
        review_result: ReviewResult | None = None
        outcome = "retained"
        fault_event_ids = [trap.fault] if trap.fault is not None else []
        trigger = "runtime_fault" if trap.cause == "fault" else "boxbox"
        stage = "review"
        rollback_error: Exception | None = None
        cancellation: asyncio.CancelledError | None = None
        failure: str | None = None
        try:
            fault_report = self._new_fault_report()
            review_result = await asyncio.wait_for(
                runtime.review(
                    environment,
                    context,
                    sequence=sequence,
                    reviewer=self._create_reviewer(runtime, transition_dir),
                    fault_report=fault_report,
                ),
                timeout=TRANSITION_TIMEOUT,
            )
            if not isinstance(review_result, ReviewResult):
                raise TypeError("Runtime review must return ReviewResult")
            if fault_report is not None:
                self._last_reviewed_fault_at = fault_report.latest_event_at
            stage = "candidate_inspection"
            candidate_commit = await self._read_candidate_commit(environment)
            if candidate_commit == previous_commit:
                stage = "state_export"
                exported = runtime.export_state()
                runtime.configure_target_phase(boxbox_enabled=True)
            else:
                stage = "load"
                source = await self._download_candidate(
                    environment,
                    candidate_commit,
                    transition_dir,
                )
                candidate = self._load_candidate(source, candidate_commit)

                stage = "contract_validation"
                self._validate_candidate(candidate)

                stage = "state_export"
                exported = runtime.export_state()

                stage = "state_import"
                candidate_state = copy.deepcopy(exported)
                candidate.import_state(candidate_state)

                stage = "activation"
                self._activate_runtime(
                    runtime,
                    candidate,
                    context_through_sequence=review_result.context_through_sequence,
                    context_through_offset=review_result.context_through_offset,
                )
                self._active = candidate
                self._active_commit = candidate_commit
                outcome = "provisional"
        except (Exception, asyncio.CancelledError) as error:  # noqa: BLE001 -- Runtime recovery boundary.
            failure_stage = stage
            outcome = "rolled-back" if stage in {"state_import", "activation"} else "retained"
            if isinstance(error, asyncio.CancelledError):
                cancellation = error
                outcome = "cancelled"
            try:
                await self._restore_runtime_repo(environment, self.active_commit)
                if exported is not None:
                    runtime.import_state(exported)
                runtime.configure_target_phase(boxbox_enabled=True)
            except Exception as caught:
                rollback_error = caught
                outcome = "rollback-failed"
            try:
                failure = await self._append_fault(
                    environment,
                    transition_dir,
                    source="kernel",
                    stage=failure_stage,
                    candidate_commit=candidate_commit,
                    error=error,
                    include_traceback=False,
                )
                fault_event_ids.append(failure)
            except Exception as persistence_error:
                raise RuntimeError("Failed to append Kernel fault") from persistence_error
            if rollback_error is not None:
                fault_event_ids.append(
                    await self._append_fault(
                        environment,
                        transition_dir,
                        source="kernel",
                        stage="rollback",
                        candidate_commit=candidate_commit,
                        error=rollback_error,
                        include_traceback=False,
                    )
                )
        finally:
            self._transitioning = False
            self._merge_context(parent_context, context)
            trap.result = self._write_transition(
                transition_dir,
                sequence=sequence,
                previous_commit=previous_commit,
                candidate_commit=candidate_commit,
                selected_commit=self.active_commit,
                context=context,
                outcome=outcome,
                error=failure,
                trigger=trigger,
                fault_event_ids=fault_event_ids,
                context_through_sequence=(
                    review_result.context_through_sequence if review_result is not None else None
                ),
                context_through_offset=(
                    review_result.context_through_offset if review_result is not None else None
                ),
                accepted_context_boundary=outcome == "provisional",
            )
        if rollback_error is not None:
            raise RuntimeError("TerminusBoxBox transition and rollback both failed") from rollback_error
        self._state = KernelState.REVIEW_DONE
        if cancellation is not None:
            raise cancellation

    @staticmethod
    def _restore_session(
        previous: Runtime,
        candidate: Runtime,
        session: Any,
    ) -> None:
        """Return a transferred session to the previous runtime through the contract."""
        released = candidate.release_session()
        if released is not session:
            raise RuntimeError("Candidate released a different target session")
        previous.attach_session(session)

    async def _rollback_provisional_runtime(
        self,
        environment: BaseEnvironment,
    ) -> tuple[Runtime, str]:
        """Restore the confirmed runtime after the provisional runtime faults."""
        if not self.has_provisional_runtime:
            raise RuntimeError("No provisional runtime is available to roll back")
        failed_runtime = self._active
        failed_commit = self.active_commit
        confirmed = self.confirmed_runtime
        confirmed_commit = self.confirmed_commit

        await self._restore_runtime_repo(environment, confirmed_commit)
        session = failed_runtime.release_session()
        fresh_session = await confirmed.restart_session(session)
        if fresh_session is not session:
            raise RuntimeError("Confirmed runtime restarted a different target session")
        attached_session = confirmed.attach_session(fresh_session)
        if attached_session is not session:
            raise RuntimeError("Confirmed runtime attached a different target session")

        self._active = confirmed
        self._active_commit = confirmed_commit
        confirmed.reconcile_review_trajectory()
        return confirmed, failed_commit

    def _activate_runtime(
        self,
        previous: Runtime,
        candidate: Runtime,
        *,
        context_through_sequence: int,
        context_through_offset: int,
    ) -> None:
        """Attach, validate, and prepare a candidate before changing active identity."""
        session = previous.release_session()
        attached = False
        try:
            attached_session = candidate.attach_session(session)
            attached = True
            if attached_session is not session:
                raise ValueError("Candidate attached a different target session")
            candidate.mark_harness_context_accepted(
                context_through_sequence,
                context_through_offset,
            )
            candidate.configure_target_phase(boxbox_enabled=True)
        except Exception:
            if attached:
                self._restore_session(previous, candidate, session)
            else:
                try:
                    released = candidate.release_session()
                except Exception:
                    released = session
                if released is not session:
                    raise RuntimeError("Candidate released a different target session")
                previous.attach_session(session)
            raise

    async def _read_candidate_commit(self, environment: BaseEnvironment) -> str:
        """Return the clean committed HEAD selected by review."""
        inspection = await environment.exec(
            """\
set -eu
candidate_commit=$(git rev-parse HEAD^{commit})
candidate_tree=$(git rev-parse "$candidate_commit^{tree}")
snapshot_index=$(mktemp /tmp/runtime-runtime-index.XXXXXX)
rm -f "$snapshot_index"
trap 'rm -f "$snapshot_index" "$snapshot_index.lock"' EXIT
GIT_INDEX_FILE="$snapshot_index" git read-tree "$candidate_commit"
GIT_INDEX_FILE="$snapshot_index" git add -A
test "$(GIT_INDEX_FILE="$snapshot_index" git write-tree)" = "$candidate_tree"
printf '%s\n' "$candidate_commit"
""",
            cwd=HARNESS_DIR,
            timeout_sec=30,
            user=environment.default_user,
        )
        if inspection.return_code != 0:
            raise RuntimeError(
                inspection.stdout
                or inspection.stderr
                or "review did not leave a clean committed runtime HEAD"
            )
        commit = inspection.stdout.strip().splitlines()[-1]
        self._validate_sha(commit, "Candidate runtime commit")
        return commit

    async def _download_candidate(
        self,
        environment: BaseEnvironment,
        commit: str,
        transition_dir: Path,
    ) -> Path:
        """Download a repository and materialize only the validated commit bytes."""
        repository = transition_dir / "candidate-repository"
        if repository.exists():
            shutil.rmtree(repository)
        bundle = transition_dir / "candidate.bundle"
        bundle.unlink(missing_ok=True)
        remote_bundle = "/tmp/runtime-candidate.bundle"
        bundled = await environment.exec(
            (
                f"rm -f {shlex.quote(remote_bundle)} && "
                f"git bundle create {shlex.quote(remote_bundle)} HEAD"
            ),
            cwd=HARNESS_DIR,
            timeout_sec=30,
            user=environment.default_user,
        )
        if bundled.return_code != 0:
            raise RuntimeError(
                bundled.stdout or bundled.stderr or "failed to bundle candidate runtime"
            )
        await environment.download_file(
            source_path=remote_bundle,
            target_path=bundle,
        )
        cloned = subprocess.run(
            ["git", "clone", "--quiet", str(bundle), str(repository)],
            capture_output=True,
            text=True,
            check=False,
        )
        if cloned.returncode != 0:
            raise ValueError(
                cloned.stderr.strip()
                or cloned.stdout.strip()
                or "failed to clone candidate runtime bundle"
            )
        if self._git_text(repository, "rev-parse", "HEAD^{commit}") != commit:
            raise ValueError("Downloaded runtime does not match the clean candidate commit")
        candidate_tree = self._git_text(repository, "rev-parse", f"{commit}^{{tree}}")
        descriptor, index_name = tempfile.mkstemp(prefix="runtime-runtime-index-")
        os.close(descriptor)
        Path(index_name).unlink()
        index_environment = {**os.environ, "GIT_INDEX_FILE": index_name}
        try:
            self._git_text(repository, "read-tree", commit, env=index_environment)
            self._git_text(repository, "add", "-A", env=index_environment)
            downloaded_tree = self._git_text(repository, "write-tree", env=index_environment)
        finally:
            Path(index_name).unlink(missing_ok=True)
            Path(f"{index_name}.lock").unlink(missing_ok=True)
        if downloaded_tree != candidate_tree:
            raise ValueError("Downloaded runtime worktree differs from the candidate commit")
        return self._materialize_commit(
            repository,
            commit,
            transition_dir / "candidate",
        )

    @staticmethod
    def _git_text(
        repository: Path,
        *arguments: str,
        env: dict[str, str] | None = None,
    ) -> str:
        """Run one local Git command and return stripped text output."""
        result = subprocess.run(
            ["git", "-C", str(repository), *arguments],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        if result.returncode != 0:
            raise ValueError(
                result.stderr.strip()
                or result.stdout.strip()
                or f"Git command failed: {' '.join(arguments)}"
            )
        return result.stdout.strip()

    @classmethod
    def _materialize_commit(
        cls,
        repository: Path,
        commit: str,
        destination: Path,
    ) -> Path:
        """Write regular files directly from one Git tree without checkout filters."""
        resolved = cls._git_text(repository, "rev-parse", f"{commit}^{{commit}}")
        if resolved != commit:
            raise ValueError("Runtime repository does not contain the requested commit")
        listing = subprocess.run(
            [
                "git",
                "-C",
                str(repository),
                "ls-tree",
                "-rz",
                "--full-tree",
                commit,
            ],
            capture_output=True,
            check=False,
        )
        if listing.returncode != 0:
            raise ValueError(
                listing.stderr.decode(errors="replace").strip()
                or "failed to inspect committed TerminusBoxBox tree"
            )
        if destination.exists():
            shutil.rmtree(destination)
        destination.mkdir(parents=True)
        for record in listing.stdout.split(b"\0"):
            if not record:
                continue
            metadata, separator, raw_path = record.partition(b"\t")
            if not separator:
                raise ValueError("Malformed Git tree entry in candidate commit")
            mode, kind, object_id = metadata.decode("ascii").split()
            if kind != "blob" or mode not in {"100644", "100755"}:
                raise ValueError("Candidate runtime may contain only regular committed files")
            try:
                relative = PurePosixPath(raw_path.decode("utf-8"))
            except UnicodeDecodeError as error:
                raise ValueError("Candidate runtime contains a non-UTF-8 path") from error
            if (
                relative.is_absolute()
                or not relative.parts
                or any(part in {"", ".", ".."} for part in relative.parts)
            ):
                raise ValueError("Candidate runtime contains an unsafe path")
            # Operational state and bytecode are not part of executable harness source,
            # even when a review deliberately commits its feedback under .runtime/.
            if (
                relative.parts[0] == RUNTIME_STATE_NAME
                or any(part in {".git", "__pycache__"} for part in relative.parts)
                or relative.suffix == ".pyc"
            ):
                continue
            blob = subprocess.run(
                ["git", "-C", str(repository), "cat-file", "blob", object_id],
                capture_output=True,
                check=False,
            )
            if blob.returncode != 0:
                raise ValueError(
                    blob.stderr.decode(errors="replace").strip()
                    or f"failed to read committed object {object_id}"
                )
            target = destination.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(blob.stdout)
            target.chmod(0o755 if mode == "100755" else 0o644)
        if not (destination / "__init__.py").is_file():
            raise ValueError("Candidate commit does not contain the TerminusBoxBox package")
        return destination

    def _load_candidate(self, source: Path, commit: str) -> Runtime:
        """Load a commit-addressed TerminusBoxBox class beside the active runtime."""
        package = source
        init = package / "__init__.py"
        # Identical revisions in different trials still own independent files
        # and module state. Do not reuse Python's submodule cache across copies.
        module_name = f"_terminus_boxbox_runtime_{commit}_{uuid.uuid4().hex}"
        spec = importlib.util.spec_from_file_location(
            module_name,
            init,
            submodule_search_locations=[str(package)],
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load TerminusBoxBox package from {init}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
            extension = importlib.import_module(f"{module_name}.boxbox")
            runtime_class = getattr(extension, "TerminusBoxBox", None)
            if not isinstance(runtime_class, type):
                raise TypeError("Runtime boxbox.py must export a TerminusBoxBox class")
        except Exception:
            for name in list(sys.modules):
                if name == module_name or name.startswith(module_name + "."):
                    sys.modules.pop(name, None)
            raise
        return self._create_runtime(runtime_class)

    def _create_reviewer(self, runtime: Runtime, transition_dir: Path) -> Runtime:
        """Create a reviewer from the active runtime class."""
        return self._create_runtime(type(runtime), logs_dir=transition_dir / "review")

    def _create_runtime(
        self,
        runtime_class: type[Runtime],
        *,
        logs_dir: Path | None = None,
    ) -> Runtime:
        """Create a runtime already attached to this Kernel."""
        constructor = dict(self._constructor)
        if logs_dir is not None:
            constructor["logs_dir"] = logs_dir
        return runtime_class(**constructor)

    def _validate_candidate(self, candidate: Runtime) -> None:
        """Validate the runtime interface required by Kernel."""
        if not isinstance(candidate, Runtime):
            raise TypeError("Candidate does not implement the TerminusBoxBox runtime Protocol")

    async def _restore_runtime_repo(
        self,
        environment: BaseEnvironment,
        commit: str,
    ) -> None:
        """Restore the review worktree to one loaded runtime commit."""
        self._validate_sha(commit, "Restored runtime commit")
        result = await environment.exec(
            (
                "git reset --hard HEAD && "
                "git clean -fd && "
                f"git checkout --detach {shlex.quote(commit)}"
            ),
            cwd=HARNESS_DIR,
            timeout_sec=60,
            user=environment.default_user,
        )
        if result.return_code != 0:
            raise RuntimeError(
                result.stdout or result.stderr or "failed to restore the runtime repository"
            )

    async def _append_fault(
        self,
        environment: BaseEnvironment,
        transition_dir: Path,
        *,
        source: str,
        stage: str,
        candidate_commit: str | None,
        error: BaseException,
        include_traceback: bool,
        active_commit: str | None = None,
    ) -> str:
        """Append one runtime or Kernel failure to the persistent fault journal."""
        event = {
            "schema_version": 1,
            "event_id": str(uuid.uuid4()),
            "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "transition_sequence": self._sequence,
            "source": source,
            "stage": stage,
            "active_commit": active_commit or self.active_commit,
            "candidate_commit": candidate_commit,
            "error": {
                "type": type(error).__name__,
                "message": str(error),
                "traceback": (
                    "".join(traceback.format_exception(type(error), error, error.__traceback__))
                    if include_traceback
                    else None
                ),
            },
        }
        line = json.dumps(event, ensure_ascii=True, separators=(",", ":"))
        journal = self._logs / "faults.jsonl"
        journal.parent.mkdir(parents=True, exist_ok=True)
        with journal.open("a", encoding="utf-8") as stream:
            stream.write(f"{line}\n")
        upload = transition_dir / f".fault-{event['event_id']}.jsonl"
        upload.write_text(f"{line}\n", encoding="utf-8")
        remote = f"{RUNTIME_STATE_DIR}/.{event['event_id']}.jsonl"
        try:
            await prepare_runtime_state_dir(environment)
            await environment.upload_file(upload, remote)
            ownership = await environment.exec(
                (
                    f"cat {shlex.quote(remote)} >> {shlex.quote(FAULT_LOG)} && "
                    f"rm -f {shlex.quote(remote)} && "
                    f"chown --reference={shlex.quote(RUNTIME_STATE_DIR)} {shlex.quote(FAULT_LOG)}"
                ),
                cwd=HARNESS_DIR,
                timeout_sec=30,
                user="root",
            )
            if ownership.return_code != 0:
                raise RuntimeError(
                    ownership.stdout
                    or ownership.stderr
                    or "failed to append the persistent fault journal"
                )
        finally:
            upload.unlink(missing_ok=True)
        return event["event_id"]

    def _latest_fault_event_at(self) -> str | None:
        """Return the timestamp of the newest host fault-journal event."""
        journal = self._logs / "faults.jsonl"
        if not journal.is_file():
            return None
        latest = ""
        with journal.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    latest = line
        if not latest:
            return None
        try:
            event = json.loads(latest)
        except json.JSONDecodeError as error:
            raise ValueError("Fault journal ends with invalid JSON") from error
        timestamp = event.get("timestamp")
        if not isinstance(timestamp, str) or not timestamp:
            raise ValueError("Latest fault event has no timestamp")
        return timestamp

    def _new_fault_report(self) -> FaultReport | None:
        """Describe fault evidence newer than the last successful review."""
        latest_event_at = self._latest_fault_event_at()
        if latest_event_at is None:
            return None
        if (
            self._last_reviewed_fault_at is not None
            and latest_event_at <= self._last_reviewed_fault_at
        ):
            return None
        return FaultReport(
            last_reviewed_at=self._last_reviewed_fault_at,
            latest_event_at=latest_event_at,
        )

    def _write_transition(
        self,
        transition_dir: Path,
        *,
        sequence: int,
        previous_commit: str,
        candidate_commit: str | None,
        selected_commit: str,
        context: AgentContext,
        outcome: str,
        error: str | None,
        trigger: str,
        fault_event_ids: list[str],
        context_through_sequence: int | None,
        context_through_offset: int | None,
        accepted_context_boundary: bool,
    ) -> dict[str, Any]:
        """Write and return the canonical review-handler result."""
        payload = {
            "schema_version": 1,
            "transition": {
                "sequence": sequence,
            },
            "lineage": {
                "previous_commit": previous_commit,
                "candidate_commit": candidate_commit,
                "selected_commit": selected_commit,
            },
            "usage": {
                "input_tokens": context.n_input_tokens or 0,
                "output_tokens": context.n_output_tokens or 0,
                "cache_tokens": context.n_cache_tokens or 0,
                "cost_usd": context.cost_usd or 0.0,
                "requests": len(context.rollout_details or []),
            },
            "outcome": outcome,
            "error": error,
            "trigger": trigger,
            "runtime_selection": {
                "confirmed_commit": self.confirmed_commit,
                "active_commit": self.active_commit,
                "provisional": self.has_provisional_runtime,
            },
            "context_boundary": {
                "through_sequence": context_through_sequence,
                "through_offset": context_through_offset,
                "accepted": accepted_context_boundary,
            },
            "fault_event_ids": fault_event_ids,
        }
        (transition_dir / "transition.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        return payload

    @staticmethod
    def _validate_sha(value: str, label: str) -> None:
        """Require one full lowercase Git object ID."""
        if (
            not isinstance(value, str)
            or len(value) != 40
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise ValueError(f"{label} must be a full lowercase Git SHA")
