# Model Call Recording

Records for JSON and streaming model calls through the PerfRace gateway.

## Purpose

Preserve the complete API request and response observed at the gateway, together with identity, timing, outcome, and usage. These records let readers verify what the harness submitted and what the upstream returned. For example, comparing a response with the next request can establish whether a returned field was sent again or whether the request referenced an earlier response.

The observation boundary is the gateway. An external proxy may transform requests further, and provider-internal state is outside this record.

```text
Harness ---- API request ----> Gateway ----> External upstream
Harness <--- API response ---- Gateway <---- External upstream
                                |
                                v
                     Model call records
                     (<run>/gateway/<session>.jsonl)
                                |
                     +----------+----------+
                     |                     |
                     v                     v
                Inspect calls       Aggregate usage
                                    (summary, progress)

Trajectory (<trial>/agent/trajectory*.json)
  Harness-recorded decisions, tool calls, and observations
```

## Record contents

The design draws on LiteLLM's [structured call logging](https://docs.litellm.ai/docs/proxy/logging_spec) and [raw request/response capture](https://docs.litellm.ai/docs/observability/raw_request_response), storing both in one JSONL entry.

Each forwarded HTTP attempt receives a unique `call_id` before forwarding and one record when it completes or fails. `session_id` identifies its authenticated PerfRace accounting session. A caller retry produces another record with a new `call_id`; retries internal to an external upstream are outside the gateway's observation boundary.

| Field | Meaning |
| --- | --- |
| `call_id` | Gateway-generated identifier, available even when no response arrives. |
| `response_id` | Identifier from the upstream JSON response or SSE events; `null` when absent. |
| `session_id` | Groups calls by their authenticated PerfRace session. |
| `endpoint`, `model` | API path and requested model. The response body retains the returned model. |
| `started_at`, `finished_at`, `duration_ms` | UTC ISO 8601 timestamps and elapsed milliseconds measured with a monotonic clock. |
| `status`, `error` | `success` or `failure`; failures carry an error source (`upstream` or `gateway`), type, and safe message. `error` is `null` on success. |
| `http_status` | Upstream HTTP status, including success codes; `null` when no HTTP response arrives. |
| `request_body`, `response_body` | Bodies received at the gateway boundary, including the received prefix of an interrupted stream. Request parameters remain in the request body. |
| `usage` | Unmodified upstream usage object, including cache and reasoning-token details when supplied; `null` when absent. |
| `bodies_recorded` | Whether body capture was enabled for this call. |

Preserve all JSON body fields, including unfamiliar fields and opaque values. Non-JSON bodies use `{"encoding": "base64", "data": "..."}` to retain their bytes losslessly. Recording does not select, summarize, or truncate conversation content. Authentication headers and gateway credentials are excluded. Error messages must not expose credentials from transport exceptions.

Terminus preserves the upstream response ID in `step.extra.response_id` in `/logs/agent/review-trajectory.jsonl`. Reviewers read this trajectory directly and use the ID to locate matching records in the mounted model-call JSONL files.

PerfRace enables body recording by default for experiment inspection. Set `api_gateway.record_bodies: false` to disable it. With capture disabled, both body fields are `null`, `bodies_recorded` is `false`, and metadata and usage remain. A call that receives no response has `http_status: null` and `response_body: null`.

## Example

An illustrative successful call in `<run>/gateway/qrisp__agent.jsonl`, expanded here for readability. The model name, identifiers, and usage numbers are fictional; the file stores each record on one line.

```json
{
  "call_id": "971f9f02-1aad-4c88-8c0f-314e5054e324",
  "response_id": "chatcmpl-example-1",
  "session_id": "qrisp__agent",
  "endpoint": "/v1/chat/completions",
  "model": "example-model",
  "started_at": "2026-11-20T10:00:00.000Z",
  "finished_at": "2026-11-20T10:00:01.200Z",
  "duration_ms": 1200,
  "status": "success",
  "http_status": 200,
  "error": null,
  "bodies_recorded": true,
  "request_body": {
    "model": "example-model",
    "messages": [{"role": "user", "content": "What is 2 + 2?"}],
    "stream": false
  },
  "response_body": {
    "id": "chatcmpl-example-1",
    "object": "chat.completion",
    "created": 1795168801,
    "model": "example-model",
    "choices": [{
      "index": 0,
      "message": {"role": "assistant", "content": "4"},
      "finish_reason": "stop"
    }],
    "usage": {"prompt_tokens": 12, "completion_tokens": 1, "total_tokens": 13}
  },
  "usage": {"prompt_tokens": 12, "completion_tokens": 1, "total_tokens": 13}
}
```

This record shows the submitted question, the returned answer, and a 1.2-second gateway-to-upstream round trip. `call_id` identifies the gateway attempt; `response_id` identifies the upstream result. The top-level `usage` is extracted from the response for accounting and remains available when body recording is disabled.

A timeout before receiving a response has `status: "failure"`, `http_status: null`, `response_id: null`, and `usage: null`, with an error such as `{"source": "gateway", "type": "TimeoutError", "message": "Upstream request failed"}`. It still has its own `call_id` and timing.

## Streaming calls

Both `/v1/responses` and `/v1/chat/completions` accept `stream: true`. The gateway
forwards SSE bytes as they arrive and observes events separately for accounting.
The recorded `response_body` contains the raw SSE body in the existing base64
representation, including opaque reasoning fields and tool-call deltas. HTTP
chunk framing is transport metadata and is not part of this body.

For Responses, `usage` comes from the response in a `response.completed`,
`response.failed`, or `response.incomplete` event. For Chat Completions, it comes
from the last reported usage object; clients should request
`stream_options.include_usage: true`. Repeated usage snapshots replace earlier
snapshots rather than adding tokens. One HTTP attempt produces one record and
one accounting update when forwarding ends.

A normal Responses stream ends with `response.completed`; a normal Chat
Completions stream ends with `[DONE]`. Error events, malformed events, premature
EOF, transport failures, and client disconnects before a terminal event produce failure records.
Received usage is retained even for failed calls. Missing usage leaves
consumption unknown. A client disconnect closes the upstream connection,
including while it is idle between events. The gateway does not retry calls or
append a JSON error after streaming headers have been sent.

The summary updates when the call finishes. `record_bodies: false` disables SSE
body capture while preserving event-based usage extraction.

## Storage and accounting

For gateway-routed checkpoint trials, PerfRace mounts the trial's agent-session JSONL file read-only at `/logs/model-calls.jsonl`. Readers access the file directly; no HTTP lookup or copy is needed.

The per-session JSONL file is the single persisted source for model-call evidence and usage. Usage summaries and progress statistics are derived from these records; an in-memory aggregate serves live summary reads. Normalize token counts from the supported APIs' usage fields for aggregation, retaining the original usage in each record. The example contributes 12 input tokens and 1 output token. Missing usage represents unknown consumption, not zero. Cost is derived from reported usage and the applicable pricing table; it is an estimate, not a value reported by the model.

The summary's `requests` counts completed forwarding attempts, including failures. Token totals sum reported usage; `usage_complete` is `false` if any attempt has missing or invalid token counts, and `cost_usd` is then `null`. Progress orders records by completion time and sums reported input and output tokens.

Records are append-only. Concurrent calls must produce intact, independently identifiable entries. Reading `/sessions/<id>/summary` leaves the records and cumulative usage unchanged.

Record upstream HTTP errors and transport failures as well as successful responses. Storage failures are reported explicitly; they do not retry the model call or replace an already received upstream response. A process terminated before recording an attempt's outcome can leave a gap in the log.

## Responsibilities

- [Gateway](../../perfrace/run/services/gateway.py): forward calls, capture their records, and serve cumulative session usage.
- [Progress](../../perfrace/run/progress.py): read recorded usage to construct the usage timeline.
- [Trial](../../perfrace/run/trial.py) and [verifier](../../perfrace/run/verifier/verifier.py): consume usage summaries for their accounting intervals and evaluation results.

The trajectory remains the harness's account of task execution. Model-call records provide the API evidence against which that account can be checked.
