# Pi CLI agent

The PerfRace `pi` agent runs the official
`@earendil-works/pi-coding-agent@1.2.0` CLI inside the task environment.
Python owns the evaluation lifecycle; Pi owns model requests, tools, and its
native session. The integration uses CLI JSON output and a loaded extension.

## Configuration

Use the [run configuration](../../configs/run.example.yaml), retaining its
`api_gateway` configuration and replacing the agent entry:

```yaml
task_budget_sec: 14400
job:
  agents:
    - name: pi
      model_name: REPLACE_WITH_MODEL_ID
      kwargs:
        thinking: high
        context_window: 200000
        max_tokens: 32768
```

The import path is `agents.pi.agent:PiAgent`. The defaults above apply when the
kwargs are omitted. `thinking` accepts `off`, `minimal`, `low`, `medium`, `high`,
and `xhigh`; the token limits describe the selected model and must match its
capabilities. `max_tokens` must be smaller than `context_window`.

PerfRace injects `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL`. Pi uses the exact
model ID through an OpenAI Responses provider configured for SSE. Credentials
are referenced through environment variables rather than written into model
configuration or CLI arguments. Usage and cost accounting come from the
[gateway](../../perfrace/run/README.md#model-gateway).

Setup installs curl through apt and Node 22 through Harbor's nvm installer,
then installs the pinned npm package as the agent user. It requires network
access during setup and a Linux environment supported by that installer.

## Execution and continuation

```text
PerfRace run/resume → Pi CLI → gateway → model
                       ├─ read / bash / edit / write
                       └─ submit → stop after the tool batch → PerfRace verification
```

`submit` requests verification after all tools in the response have finished
and their results have been persisted. A textual response alone does not
request verification. `resume()` appends feedback to the same session file.
`finalize()` removes `submit` from the available tools and requests a textual
handoff. File changes persist across these invocations.

Pi's native session stores tool interactions and provider reasoning signatures.
The CLI replays these when resuming. Automatic compaction uses Pi's defaults.
Agent-level retries are disabled in the supplied settings so PerfRace handles
failed invocations. The CLI runs offline with the adapter's explicit extension
and tool selection; task-provided skills can be loaded through `skills_dir`.

Session continuation requires the existing task environment and session file.
The adapter does not accept the interaction `checkpoint` option. CLI process
errors and model errors fail the invocation; cancellation stops the launcher,
Pi, and its current descendants before returning control.

## Artifacts

Artifacts live under the trial's `agent/pi/` directory:

- `session.jsonl`: the native Pi session, shared across continuations.
- `config/`: model configuration and settings; the API key remains an environment reference.
- `segments/<id>/`: CLI arguments, raw JSON events, stderr, process/exit metadata,
  and a submission marker when verification was requested.

Only finalized `message_end` events from the current segment contribute to the
adapter's token counters. Streaming deltas and earlier segments are not counted
again. Pi's token counts are retained in context metadata for comparison with
gateway accounting; its placeholder model prices are not used as experiment costs.

## Offline verification

Unit checks run with `pytest tests/agents/test_pi.py`. To include the real CLI
against a local simulated model and gateway, install the pinned package in an
isolated directory and supply its executable:

```bash
npm install --prefix /tmp/pi-check --no-audit --no-fund \
  @earendil-works/pi-coding-agent@1.2.0
PI_TEST_CLI=/tmp/pi-check/node_modules/.bin/pi \
  uv run pytest tests/agents/test_pi.py
```

These checks exercise submission, complete tool batches, session/reasoning
replay, final delivery, provider failure, cancellation, and recovery. They make
no external model requests.
