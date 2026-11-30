# Harness editing guide

Your editable harness repository is `/tmp/harness-state/harness/`.
Use the tables below to find the code for the behavior you want to change.
Paths are relative to this repository.

## Agent loop and tools

| What you want to change | Where to look |
| --- | --- |
| Agent loop: request a model response, execute its actions, continue or return | [`agent.py`](agent.py): `_run_agent_loop()` |
| Model request construction and response handling | [`agent.py`](agent.py): `_call_llm_with_tools()`, `_handle_llm_interaction()` |
| Tool definitions, argument parsing, and dispatch | [`agent.py`](agent.py): `TOOLS`, `_get_tool_definitions()`, `_parse_tool_calls()`, `_execute_tool_batch()`; [`boxbox.py`](boxbox.py): `_get_tool_definitions()`, `_parse_extra_tool()` for review-related tools |
| Shell command execution and output | [`agent.py`](agent.py): `_execute_commands()`, `_limit_output_length()` |
| Tool result messages and interrupted batches | [`agent.py`](agent.py): `_append_tool_result()`, `_execute_tool_batch()` |
| Text-only response or completion handling | [`agent.py`](agent.py): `_text_return_feedback()`, `_resolve_completion_request()`, `run()`; [`boxbox.py`](boxbox.py): `_text_return_feedback()`, `_resolve_completion_request()` |
| Terminal recovery and cancellation | [`agent.py`](agent.py): `_recover_dead_session()`, `_interrupt_terminal_on_cancel()` |
| Conversation summarization | [`agent.py`](agent.py): `_summarize()` |

For loop changes, follow this path in `agent.py`:

```text
_run_agent_loop()
  -> _handle_llm_interaction()       # obtain the model response
  -> _execute_tool_batch()          # parse calls, execute tools, record results
  -> _resolve_completion_request()  # handle completion
  -> continue or return
```

For a tool change, follow its definition through argument parsing, execution,
and the result returned to the model. Exercise that path with both valid and
invalid inputs.

## Hooks

For tool hooks, edit these methods in [`boxbox.py`](boxbox.py). Their call sites
are in [`agent.py`](agent.py), in `_execute_tool_batch()` and `_parse_tool_calls()`.

| When to intervene | Method and available input |
| --- | --- |
| Validate tool calls before execution | `_validate_tool_batch(calls)`: return an explanation to reject the calls, or `None` to allow them. It is called for the batch and during individual-call parsing. |
| Before processing a tool batch | `_before_tool_batch()`: initialize per-batch state. |
| After a tool is processed without parser feedback or an exception | `_after_tool_result(name, commands)`: inspect the tool name and parsed shell commands. |
| When batch processing exits, including on an execution exception | `_after_tool_batch()`: finalize per-batch state; called from `finally`. |

These methods are synchronous and already maintain review eligibility. Extend
their existing work. Use `_review_phase` to distinguish reviewer execution from
target execution when scoping an intervention.

For access to raw tool output, edit `_execute_tool_batch()` around its
`_append_tool_result()` call. For behavior before or after a model response, edit
`_run_agent_loop()` around its `_handle_llm_interaction()` call.

## Prompts and guidance

| What you want to change | Where to look |
| --- | --- |
| Target Agent's task instructions | [`prompt-templates/task.txt`](prompt-templates/task.txt) |
| Target Agent's guidance for requesting review | [`prompt-templates/self-review.txt`](prompt-templates/self-review.txt) |
| Reviewer's instructions and editing workflow | [`prompt-templates/review.txt`](prompt-templates/review.txt) |
| How the reviewer diagnoses evidence and selects an intervention | [`skills/self_review/SKILL.md`](skills/self_review/SKILL.md) |
| How prompts and review policy are selected | [`boxbox.py`](boxbox.py): `configure_target_phase()`, `configure_review_phase()`, `boxbox_policy()` |

## Review behavior and continuing state

- Review execution and trajectory access: [`review.py`](review.py).
- Review triggers and feedback delivery: [`boxbox.py`](boxbox.py).
- State carried across harness changes: export/import methods in
  [`agent.py`](agent.py) for target state and [`boxbox.py`](boxbox.py) for review state.
