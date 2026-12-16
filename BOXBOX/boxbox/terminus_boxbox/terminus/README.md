# Harness editing guide

The editable repository is `/opt/boxbox/harness/`; paths below are relative
to it. It implements the agent loop and interaction environment (E0): available
actions, execution, observations, and recording/reconstruction of relevant state.
These capabilities can evolve together. The review workflow and constraints are
in [`prompt-templates/review.txt`](prompt-templates/review.txt).

## Verify an improvement

1. Define the task-required result independently of the candidate. For a source
   read, save the requested range from the unchanged file as the reference.
2. Reproduce the interaction on the starting harness using its recorded actions
   and relevant saved state. Check the actual result delivered to the model.
   Identify the missing or incorrect content or effect. If the baseline passes,
   this case has not reproduced the claimed failure: inspect the selected state,
   actions, and continuation, including whether this was already a successful retry.
3. Compare the candidate on the same task requirement, relevant starting conditions,
   and success criterion. Each version uses its own tools and execution strategy;
   a new tool being unknown to the baseline is not evidence of the original failure.
4. Use assertions for checkable requirements. Preserve the reference, each version's
   actions and actual observations, comparison results, and source identity.

For file reads, compare **all requested content and its order**, accounting only
for presentation differences that preserve the required information. A filename
can come from command echo; first/last-line markers and one function name can
survive missing intervening content. Exit codes and `truncated=false` are
diagnostics, not content comparisons. Check the linked tool message in the
conversation, not just text printed by the experiment.

If both versions satisfy the requirement, measure any claimed cost or latency
benefit separately. For policy changes, compare actual decisions from the same
recorded task context. Compilation verifies loadability; behavioral checks
establish the improvement.

## Where to edit

| Behavior | Code |
| --- | --- |
| Agent loop and model requests | [`agent.py`](agent.py): `_run_agent_loop()`, `_handle_llm_interaction()`, `_call_llm_with_tools()` |
| Tool schemas, parsing, dispatch, observations | [`agent.py`](agent.py): `TOOLS`, `_get_tool_definitions()`, `_parse_tool_calls()`, `_execute_tool_batch()`, `_append_tool_result()` |
| Command waiting and output limits | [`agent.py`](agent.py): `_execute_commands()`, `_limit_output_length()` |
| Terminal control, capture, incremental output | [`tmux_session.py`](tmux_session.py): `TmuxSession`, `send_keys()`, `capture_pane()`, `get_incremental_output()` |
| Terminal state recording/restoration | [`tmux_session.py`](tmux_session.py): `export_state()`, `import_state()`; [`agent.py`](agent.py): `_capture_terminal_state()` |
| Completion, recovery, summarization | [`agent.py`](agent.py): `_text_return_feedback()`, `_resolve_completion_request()`, `_recover_dead_session()`, `_interrupt_terminal_on_cancel()`, `_summarize()` |
| Review tools, eligibility, continuation | [`boxbox.py`](boxbox.py): `_get_tool_definitions()`, `_parse_extra_tool()`, `prepare_resume()`; [`review.py`](review.py): review execution and trajectory access |
| Runtime state and transfer | [`agent.py`](agent.py): `export_target_state()`, `import_target_state()`; [`boxbox.py`](boxbox.py): `capture_state()`, `export_state()`, `import_state()` |
| Local experiments | [`validation.py`](validation.py): `LocalEnvironment`, `LocalAgent` |
| Task, review-request, review instructions | [`task.txt`](prompt-templates/task.txt), [`self-review.txt`](prompt-templates/self-review.txt), [`review.txt`](prompt-templates/review.txt) |
| Prompt selection | [`boxbox.py`](boxbox.py): `configure_target_phase()`, `configure_review_phase()`, `boxbox_policy()` |

```text
_run_agent_loop()
  -> _handle_llm_interaction() -> model response
  -> _execute_tool_batch() -> action -> _append_tool_result() -> conversation
  -> _resolve_completion_request() -> continue or return
```

Follow a tool change through schema, parsing, execution, and its linked result.
Check valid inputs, errors, and cancellation where relevant.

## Runtime and environment boundary

```text
Task/review execution:
  host: Kernel -> candidate runtime -> DockerEnvironment -> task container

Experiment from the review terminal:
  task container: LocalAgent -> candidate runtime -> LocalEnvironment
                                                      -> same container
```

After setup, `runtime.environment` is the attached session's `BaseEnvironment`.
Use `await self.environment.exec(...)` or `download_file(...)` for task files and
processes; `_execute_image_read()` is an example. Direct Python file access uses
the runtime's machine, which is the host during normal execution.

A local check can hide this distinction. Test with different contents at the same
local and environment path, including an environment read failure; then verify
execution in the real task environment with its actual dependencies.
Host provisioning, access control, and official Judge evaluation are outside E0.

## Evidence and saved state

| Evidence | Location and use |
| --- | --- |
| Task interactions | `/logs/agent/review-trajectory.jsonl`; `read_trajectory(start, end)` returns complete raw records in the inclusive range, without terminal capture. Ranges are limited to the current review entry. |
| Actual API requests/responses | `/logs/model-calls.jsonl` and `/logs/model-calls/*.jsonl`, when enabled; match `step.extra.response_id` to `response_id`. |
| Pre-action terminal state | `step.extra.terminal_state`, relative to that trajectory's directory (`/logs/agent/` for task records). Capture occurs after the model response, before its actions. |
| Trap-entry state | `/logs/agent/traps/<id>.json`, before handling `submit`, `boxbox`, or a fault; includes `origin`, `runtime`, and capture errors. |
| Current review | `/logs/agent/transitions/NNNN/review/trajectory.json` and `/logs/agent/runtime-review-NNNN.pane`. |

Compare raw terminal bytes, the linked tool observation, and the next API request
to locate information loss. Raw streams also contain input echo and terminal
control sequences. State capture leaves the output reader unchanged; partial
terminal inspection errors are in `errors`, and a failed per-step capture sets
`step.extra.terminal_state_error`.

Use `await agent.session.import_state(saved_terminal)` to restore selected fields:
`history_and_screen`, `metadata`, `previous_buffer`, and `markers`. History or
metadata creates a fresh Bash pane; reader fields alone keep the pane. Text is
painted as output, not executed. Running processes and shell variables are not
restored; reconstruct the conditions your check needs and inspect the result.

Restore once before the selected action sequence, without a preliminary terminal
read consuming the restored cursor. Keep the session open through later output.
`execute_commands.duration` controls waiting, not command lifetime. Preserve
the actual wall-clock gaps between actions, including model-call latency;
Gateway `finished_at` records response timing,
and trajectory step timestamps record tool returns. A timeout leaves the
experiment incomplete.

For conversation experiments, load a trap record's `runtime` and pass its `target`
and `task` fields to `agent.runtime.import_target_state(...)`. Conversation and
terminal state can be selected or adapted independently. The runtime owns its
state layout; Kernel stores it with the harness revision without interpreting
component fields.

## Run experiments

Before editing, preserve the starting revision. Use the provided interpreter to
select the entire harness before imports, including its validation helpers:

```bash
git worktree add --detach /tmp/baseline-harness HEAD
"$HARNESS_PYTHON" --harness /tmp/baseline-harness /tmp/check.py
"$HARNESS_PYTHON" --harness /opt/boxbox/harness /tmp/check.py
```

Import the selected package as `harness`. The directory's basename can differ;
invalid directories and failed imports stop execution. Preserve the launcher's
`HARNESS_SOURCE` stderr record: path, Git commit, and source SHA-256 including
uncommitted edits, excluding bytecode and `.runtime` files.

`HARNESS_PYTHON` supplies runner-matched dependencies, patched Harbor, and fixed
Kernel modules. The task's Python environment remains independent. Use a fresh
Python process and output directory per version. Without `--harness`, ordinary
Python invocations retain the default editable-package/import-path behavior.

`LocalEnvironment` executes real commands as the current user in the shared
container, with a private tmux server. It does not isolate files or switch users.
Use temporary writable fixtures; the target workspace is read-only during review.
Context exit stops its processes and tmux while preserving experiment files/logs.
`LocalAgent` uses the selected runtime's normal setup and execution paths.

This coroutine dispatches selected native API `calls` (each with `id`,
`type: "function"`, and `function.name`/JSON `arguments`) from `saved_terminal`.
Call it from your experiment and check the returned messages against the reference:

```python
from pathlib import Path
from harbor.llms.chat import Chat
from harness.validation import LocalAgent, LocalEnvironment

async def replay_actions(calls, saved_terminal, output_dir):
    async with LocalEnvironment(Path(output_dir)) as env:
        async with LocalAgent(env, enable_summarize=False) as agent:
            await agent.session.import_state(saved_terminal)
            chat = Chat(agent.runtime._llm)
            chat._messages.append({"role": "assistant", "tool_calls": calls})
            observations = []
            await agent.runtime._execute_tool_batch(calls, chat, "", observations)
            return chat.messages
```

Observations are appended to the supplied list and `chat.messages`;
`_execute_tool_batch()` returns handoff/analysis/plan, not those observations.
The snippet dispatches actions without a model call. For an offline full-loop
check, replace `_call_llm_with_tools` with an async callback returning
`harness.agent.ToolCallResponse` and inspect the next request's linked tool result.

`await agent.run(instruction)` uses the configured model and Gateway accounting.
Use `max_turns=1, enable_summarize=False` for one model decision and its actions;
choose an experiment timeout. Repeated calls retain conversation and shell state.
Logs are under `agent.logs_dir/0001/`, `0002/`, etc.; the terminal stream is
`agent.logs_dir/terminus_2.pane`. `agent.runtime` and `agent.session` remain directly
available for your own experiments while the context is open.

## Continuation and live activation

Task and review threads use this repository's `TmuxSession`. Kernel activation
preserves the live session object and shell process. `agent.py:attach_session()`
changes the object's class to the selected revision without rerunning its
`__init__()`. When adding or changing session fields, initialize or migrate them
during attachment or before their first use, while preserving existing state.
Validate this path by creating a session with the previous revision, attaching
that same object to the candidate, and exercising the changed behavior. Creating
a fresh candidate session and importing saved state does not test live activation.
Also check rollback: `restart_session()` binds the confirmed implementation before
restarting a faulted terminal.

Resumed task segments pass through `Kernel.step()` and
`boxbox.py:prepare_resume(instruction)`. Preserve the incoming instruction.
Initial task input skips this hook; final delivery uses it with review disabled
and without a research nudge.

The synchronous tool hooks in `boxbox.py` already maintain review eligibility;
extend that behavior and use `_review_phase` to scope task/review differences:

| Hook | Contract |
| --- | --- |
| `_validate_tool_batch(calls)` | Return a rejection reason or `None`; called for the batch and during per-call parsing. |
| `_before_tool_batch()` | Prepare per-batch state. |
| `_after_tool_result(name, commands)` | Runs after a tool without parser feedback or an exception. |
| `_after_tool_batch()` | Runs from `finally`, including after an execution exception. |
