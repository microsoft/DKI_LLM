"""Host-side OpenAI-compatible gateway with JSON and SSE forwarding.

The gateway is a transparent forwarding and audit layer for target-agent LLM
traffic inside PerfRace trials::

    container target agent
        -> PerfRace gateway
        -> upstream LLM gateway/provider

The gateway serves three purposes:

1. Container access: expose an endpoint reachable from task containers and
   forward requests to the host-configured upstream, including services bound
   to host loopback.
2. Usage accounting: record upstream-reported usage by trial/session,
   independently of the agent's own usage reports.
3. Session identity and credentials: identify callers through session-scoped
   API keys and forward requests using the upstream credential held on the host.

Target agents see a normal OpenAI-compatible endpoint and authenticate with a
trial/session API key injected by the PerfRace verifier::

    LLM_BASE_URL = http://host.docker.internal:<gateway-port>/v1
    LLM_API_KEY  = <trial-specific gateway key>
    LLM_MODEL    = <resolved instance model>

The gateway has two surfaces:

1. Data plane for target agents: JSON and streaming ``/v1/chat/completions`` and
   ``/v1/responses`` requests are forwarded to ``api_gateway.base_url`` using the
   upstream gateway credential. Responses are returned unchanged; each forwarded
   attempt records its request, response, timing, outcome, and reported usage.
2. Control plane for PerfRace: ``/sessions/<id>/summary`` returns cumulative
   session usage without changing the counters or request log.

Accounting is isolated by API key. ``GatewayState`` maps each injected
trial/session key to a session id, then stores token counters and request logs
under that session. Multiple Harbor trials in the same PerfRace run can share
one host-side gateway process without mixing token usage.

The externally managed upstream service owns provider-specific API routing,
model aliases, and credential refresh.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import select
import socket
import threading
import time
import tomllib
import urllib.error
import urllib.request
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

from perfrace.run.config import ApiGatewayConfig
from perfrace.run.services.session_identity import (
    decode_gateway_api_key,
    gateway_api_key,
    generate_gateway_secret,
)
from perfrace.run.services.sse import SSEObserver

__all__ = [
    "decode_gateway_api_key",
    "gateway_api_key",
    "gateway_log_path",
    "generate_gateway_secret",
    "read_gateway_summary",
]


logger = logging.getLogger(__name__)

# Separate, file-only logger for per-HTTP-request gateway traffic
# (summary/record/forward -- easily dozens of lines per trial, one
# per measurement repetition or actual LLM call the agent makes). These
# used to log through `logger` at INFO, which was invisible before this
# session added logging.basicConfig() -- once visible, printing this
# volume from the gateway's own background ThreadingHTTPServer thread
# interleaved with and corrupted Harbor's rich.Live progress display's
# cursor-based redraw (looked like continuous screen flooding). Routing
# request-level detail to its own file (never the console, regardless of
# --log-level) keeps the full audit trail available without that problem;
# `logger` itself keeps carrying the low-frequency, console-worthy
# lifecycle events (gateway start/stop, gateway listening, etc.).
_REQUEST_LOG_NAME = f"{__name__}.requests"
request_logger = logging.getLogger(_REQUEST_LOG_NAME)
request_logger.propagate = False
request_logger.setLevel(logging.INFO)


async def read_gateway_summary(
    host_base_url: str,
    session_id: str,
) -> dict[str, Any]:
    """Read one session's audited usage from the host-only gateway."""
    url = f"{host_base_url.rstrip('/')}/sessions/{session_id}/summary"

    def read() -> dict[str, Any]:
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (
            json.JSONDecodeError,
            urllib.error.URLError,
            TimeoutError,
            OSError,
            UnicodeDecodeError,
        ) as exc:
            raise GatewayError(
                f"failed to read gateway summary for {session_id}: {exc}"
            ) from exc
        if not isinstance(payload, dict):
            raise GatewayError(f"gateway summary for {session_id} is not an object")
        return payload

    return await asyncio.to_thread(read)


def _configure_request_logger(log_dir: Path) -> None:
    """Attach a file handler for `request_logger`, once per process.

    Safe to call more than once (e.g. if `create_server` is ever called
    again in the same process) -- only adds a handler the first time.
    """
    if request_logger.handlers:
        return
    log_dir.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(log_dir / "gateway-requests.log")
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", datefmt="%H:%M:%S"))
    request_logger.addHandler(handler)


class GatewayError(RuntimeError):
    """Raised when the gateway or its upstream service cannot be used."""


def _wait_for_healthcheck(
    healthcheck: str,
    *,
    ready_timeout_sec: float = 30.0,
    poll_interval_sec: float = 1.0,
) -> None:
    deadline = time.monotonic() + ready_timeout_sec
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(healthcheck, timeout=5) as response:
                if 200 <= response.status < 300:
                    return
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
        time.sleep(poll_interval_sec)

    logger.error("Upstream healthcheck timed out: %s", healthcheck)
    raise GatewayError(
        f"api_gateway healthcheck did not pass at {healthcheck} within {ready_timeout_sec}s"
    ) from last_error


@dataclass
class SessionUsage:
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    requests: int = 0
    usage_complete: bool = True
    models: set[str] = field(default_factory=set)

    def add(self, model: str, usage: dict[str, Any] | None) -> None:
        self.requests += 1
        self.models.add(model)
        if usage is None:
            self.usage_complete = False
            return
        input_fields = ("prompt_tokens", "input_tokens", "input_token_count")
        output_fields = ("completion_tokens", "output_tokens", "output_token_count")
        if not any(usage.get(k) is not None for k in input_fields) or not any(
            usage.get(k) is not None for k in output_fields
        ):
            self.usage_complete = False
        input_tokens = int(
            usage.get("prompt_tokens")
            or usage.get("input_tokens")
            or usage.get("input_token_count")
            or 0
        )
        cached_input_tokens = _cached_input_tokens(usage)
        output_tokens = int(
            usage.get("completion_tokens")
            or usage.get("output_tokens")
            or usage.get("output_token_count")
            or 0
        )
        total_tokens = int(usage.get("total_tokens") or (input_tokens + output_tokens))
        if min(input_tokens, cached_input_tokens, output_tokens, total_tokens) < 0:
            raise ValueError("negative token usage")

        self.input_tokens += input_tokens
        self.cached_input_tokens += cached_input_tokens
        self.output_tokens += output_tokens
        self.total_tokens += total_tokens

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "requests": self.requests,
            "usage_complete": self.usage_complete,
            "models": sorted(self.models),
        }


def gateway_log_path(log_dir: Path, session_id: str) -> Path:
    """Return the canonical JSONL path for one gateway session."""
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in session_id)
    return log_dir / f"{safe}.jsonl"


class GatewayState:
    def __init__(
        self,
        *,
        upstream_base_url: str,
        upstream_api_key: str | None,
        log_dir: Path,
        secret: str,
        record_bodies: bool = True,
    ):
        if upstream_api_key and any(
            not 0x21 <= ord(character) <= 0x7E for character in upstream_api_key
        ):
            # HTTP libraries may include the complete header in their exceptions.
            raise GatewayError(
                "api_gateway.api_key must be a single printable ASCII token"
            )
        self.upstream_base_url = upstream_base_url.rstrip("/")
        self.upstream_api_key = upstream_api_key
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.secret = secret
        self.record_bodies = record_bodies
        self._usage: dict[str, SessionUsage] = {}
        self._lock = threading.Lock()

    def session_for_api_key(self, api_key: str | None) -> str | None:
        decoded = decode_gateway_api_key(api_key, secret=self.secret)
        return decoded[0] if decoded is not None else None

    def model_for_api_key(self, api_key: str | None) -> str | None:
        decoded = decode_gateway_api_key(api_key, secret=self.secret)
        return decoded[1] if decoded is not None else None

    def summary(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            usage = self._usage.setdefault(session_id, SessionUsage())
            data = usage.to_json_dict()
            data["session_id"] = session_id
            data["log_path"] = str(gateway_log_path(self.log_dir, session_id))
            data["model"] = _single_model(usage.models)
            data["cost_usd"] = estimate_cost_usd(data["model"], usage)
            request_logger.info(
                "Summarized gateway session: session=%s requests=%s total_tokens=%s model=%s",
                session_id,
                data["requests"],
                data["total_tokens"],
                data["model"],
            )
            return data

    def record(self, record: dict[str, Any]) -> None:
        """Account for an attempt and persist its API evidence.

        Storage failures leave live accounting intact and must not cause a
        completed upstream call to fail or be retried by the client.
        """
        session_id = record["session_id"]
        record = {**record, "bodies_recorded": self.record_bodies}
        if not self.record_bodies:
            record.update(request_body=None, response_body=None)
        with self._lock:
            aggregate = self._usage.setdefault(session_id, SessionUsage())
            try:
                aggregate.add(record["model"], record["usage"])
            except (TypeError, ValueError, OverflowError):
                aggregate.usage_complete = False
            try:
                with gateway_log_path(self.log_dir, session_id).open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record, separators=(",", ":")) + "\n")
            except OSError as exc:
                logger.error(
                    "Failed to persist gateway call: call_id=%s error_type=%s",
                    record["call_id"], type(exc).__name__,
                )
            request_logger.info(
                "Gateway call completed: session=%s call_id=%s status=%s",
                session_id,
                record["call_id"],
                record["status"],
            )


def make_handler(state: GatewayState) -> type[BaseHTTPRequestHandler]:
    class GatewayHandler(BaseHTTPRequestHandler):
        server_version = "PerfRaceGateway/0.1"

        def do_GET(self) -> None:  # noqa: N802
            parsed = _request_session_and_suffix(state, self.path, self.headers)
            if not parsed or not _is_summary_suffix(parsed[1]):
                self._send_json(404, {"error": "not found"})
                return
            request_logger.info("Gateway summary request: session=%s", parsed[0])
            self._send_json(200, state.summary(parsed[0]))

        def do_POST(self) -> None:  # noqa: N802
            parsed = _request_session_and_suffix(state, self.path, self.headers)
            if not parsed:
                self._send_json(404, {"error": "not found"})
                return

            session_id, suffix = parsed
            if not suffix.startswith("v1/"):
                self._send_json(404, {"error": "not found"})
                return

            body = self._read_json()
            model = str(body.get("model") or "")
            allowed_model = state.model_for_api_key(_bearer_token(self.headers))
            if allowed_model and model != allowed_model:
                logger.warning(
                    "Rejected gateway model: session=%s model=%s allowed_model=%s",
                    session_id,
                    model,
                    allowed_model,
                )
                self._send_json(
                    403,
                    {
                        "error": "model is not allowed for this PerfRace session",
                        "model": model,
                        "allowed_model": allowed_model,
                    },
                )
                return

            if body.get("stream") is True:
                if suffix not in {"v1/responses", "v1/chat/completions"}:
                    self._send_json(400, {"error": "Unsupported streaming endpoint"})
                    return
                self._serve_stream(state, session_id, suffix, body)
                return

            call_id = str(uuid4())
            started_at = datetime.now(UTC).isoformat()
            started = time.monotonic()
            http_status = None
            response = None
            error = None
            headers = {"Content-Type": "application/json"}
            try:
                # request_logger: fires once per LLM call the agent makes --
                # same high-frequency, cross-thread-write concern as
                # record above.
                request_logger.info(
                    "Forwarding gateway request: session=%s model=%s path=%s",
                    session_id,
                    model,
                    suffix,
                )
                http_status, headers, response = _forward_json(
                    state=state,
                    session_id=session_id,
                    suffix=suffix,
                    body=body,
                )
            except Exception as exc:  # noqa: BLE001 - never expose transport exception details
                # Transport exceptions can embed upstream credentials or headers.
                logger.error(
                    "Failed to forward gateway request: session=%s path=%s error_type=%s",
                    session_id,
                    suffix,
                    type(exc).__name__,
                )
                error = {
                    "source": "gateway",
                    "type": type(exc).__name__,
                    "message": "Upstream request failed",
                }

            finished_at = datetime.now(UTC).isoformat()
            duration_ms = (time.monotonic() - started) * 1000
            if http_status is not None and http_status >= 400:
                error = {
                    "source": "upstream", "type": "HTTPError",
                    "message": f"Upstream returned HTTP {http_status}",
                }
            response_body = _recorded_body(response)
            usage = response_body.get("usage") if isinstance(response_body, dict) else None
            state.record({
                "call_id": call_id,
                "response_id": (
                    response_body.get("id") if isinstance(response_body, dict) else None
                ),
                "session_id": session_id,
                "endpoint": f"/{suffix}",
                "model": model,
                "started_at": started_at,
                "finished_at": finished_at,
                "duration_ms": duration_ms,
                "status": "failure" if error else "success",
                "http_status": http_status,
                "error": error,
                "request_body": body,
                "response_body": response_body,
                "usage": usage if isinstance(usage, dict) else None,
            })
            if http_status is None:
                self._send_json(502, {"error": "upstream request failed"})
            else:
                self._send_bytes(http_status, response, headers)

        def _serve_stream(
            self, state: GatewayState, session_id: str, suffix: str, body: dict[str, Any],
        ) -> None:
            started = time.monotonic()
            record = {
                "call_id": str(uuid4()), "session_id": session_id,
                "endpoint": f"/{suffix}", "model": str(body.get("model") or ""),
                "started_at": datetime.now(UTC).isoformat(),
                "http_status": None, "error": None, "response_body": None,
                "response_id": None, "usage": None, "request_body": body,
            }
            observer = SSEObserver(responses=suffix == "v1/responses")
            captured = bytearray()
            headers_sent = False
            is_sse = False
            request_logger.info(
                "Forwarding gateway stream: session=%s model=%s path=%s",
                session_id, record["model"], suffix,
            )
            try:
                with _open_upstream(
                    state=state, session_id=session_id, suffix=suffix, body=body,
                ) as upstream:
                    record["http_status"] = upstream.status
                    content_type = upstream.headers.get("Content-Type", "").split(";")[0]
                    is_sse = content_type.strip().lower() == "text/event-stream"
                    if upstream.status >= 400 or not is_sse:
                        raw = upstream.read()
                        record["response_body"] = _recorded_body(raw)
                        payload = record["response_body"]
                        if isinstance(payload, dict):
                            usage = payload.get("usage")
                            record["usage"] = usage if isinstance(usage, dict) else None
                            record["response_id"] = payload.get("id")
                        record["error"] = {
                            "source": "upstream",
                            "type": "HTTPError" if upstream.status >= 400 else "UnexpectedContentType",
                            "message": "Upstream did not return a successful SSE response",
                        }
                        headers_sent = True
                        self._send_bytes(upstream.status, raw, dict(upstream.headers))
                        return

                    # Close-delimited HTTP/1.0 avoids buffering for Content-Length.
                    # urllib removes upstream chunk framing; do not forward it.
                    self.close_connection = True
                    headers_sent = True
                    self.send_response(upstream.status)
                    excluded = {
                        "content-length", "transfer-encoding", "connection", "keep-alive",
                        "proxy-authenticate", "proxy-authorization", "te", "trailer", "upgrade",
                    }
                    excluded.update(
                        token.strip().lower()
                        for token in upstream.headers.get("Connection", "").split(",")
                    )
                    for key, value in upstream.headers.items():
                        if key.lower() not in excluded:
                            self.send_header(key, value)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    with _watch_disconnect(self.connection, upstream) as disconnected:
                        while chunk := upstream.read1(64 * 1024):
                            if state.record_bodies:
                                captured.extend(chunk)
                            observer.feed(chunk)
                            self.wfile.write(chunk)
                            self.wfile.flush()
                        if disconnected.is_set() and not observer.terminal:
                            raise ConnectionAbortedError("Downstream disconnected")
                    observer.finish()
                    record["error"] = observer.error
            except Exception as exc:  # noqa: BLE001 - transport errors may contain credentials
                record["error"] = {
                    "source": "gateway", "type": type(exc).__name__,
                    "message": "Stream forwarding failed",
                }
                logger.error(
                    "Gateway stream failed: session=%s error_type=%s",
                    session_id, type(exc).__name__,
                )
                if not headers_sent:
                    self._send_json(502, {"error": "upstream request failed"})
                self.close_connection = True
            finally:
                if is_sse and record["http_status"] is not None and record["http_status"] < 400:
                    record.update(
                        response_body=_recorded_body(bytes(captured)) if state.record_bodies else None,
                        response_id=observer.response_id, usage=observer.usage,
                    )
                record.update(
                    finished_at=datetime.now(UTC).isoformat(),
                    duration_ms=(time.monotonic() - started) * 1000,
                    status="failure" if record["error"] else "success",
                )
                state.record(record)

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def _send_json(self, status: int, data: dict[str, Any]) -> None:
            encoded = json.dumps(data).encode("utf-8")
            self._send_bytes(status, encoded, {"Content-Type": "application/json"})

        def _send_bytes(
            self,
            status: int,
            data: bytes,
            headers: dict[str, str],
        ) -> None:
            self.send_response(status)
            for key, value in headers.items():
                if key.lower() in {
                    "content-length",
                    "transfer-encoding",
                    "connection",
                }:
                    continue
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return GatewayHandler


def create_server(
    *,
    host: str,
    port: int,
    upstream_base_url: str,
    upstream_api_key: str | None,
    log_dir: Path,
    record_bodies: bool = True,
) -> tuple[ThreadingHTTPServer, GatewayState]:
    _configure_request_logger(log_dir)
    state = GatewayState(
        upstream_base_url=upstream_base_url,
        upstream_api_key=upstream_api_key,
        log_dir=log_dir,
        secret=generate_gateway_secret(),
        record_bodies=record_bodies,
    )
    server = ThreadingHTTPServer((host, port), make_handler(state))
    logger.info(
        "Created gateway server: host=%s port=%s upstream=%s log_dir=%s",
        server.server_address[0],
        server.server_address[1],
        state.upstream_base_url,
        log_dir,
    )
    return server, state


@contextmanager
def run_gateway(
    upstream: ApiGatewayConfig | None,
) -> Generator[dict[str, object], None, None]:
    """Own the gateway lifecycle around the caller's run::

        Enter run_gateway()
          |
          +-- Check external upstream readiness, if healthcheck is configured
          |
          +-- Upstream endpoint configured for this gateway?
          |     +-- Yes: create_server(), start the gateway thread
          |     |         yield gateway addresses and signing secret
          |     |         Agent -> Gateway -> upstream
          |     |         Gateway records calls and usage by session
          |     |
          |     `-- No: yield {} without starting a gateway server
          |               Caller retains its own agent configuration
          |               Agent -> explicitly configured model endpoint
          |               Requests bypass gateway usage accounting
          |
          `-- Exit normally or with an exception
                +-- Shut down and close the gateway server, if started
                `-- Join the gateway thread, if started

    Yields ``container_gateway_base_url``, ``host_gateway_base_url``,
    ``gateway_secret``, and ``gateway_log_dir``, or ``{}`` when no upstream
    endpoint is configured here.
    In the latter case, agents that read ``LLM_BASE_URL`` and ``LLM_API_KEY``
    from ``job.agents[].env`` can use those values to connect directly.
    Externally managed upstream services are left running; request logs remain
    on disk after shutdown.
    """
    gateway_server: ThreadingHTTPServer | None = None
    gateway_thread: threading.Thread | None = None

    try:
        if upstream is not None and upstream.healthcheck:
            logger.info("Waiting for upstream healthcheck: %s", upstream.healthcheck)
            _wait_for_healthcheck(upstream.healthcheck)
            logger.info("Upstream healthcheck passed: %s", upstream.healthcheck)
        if upstream is not None and upstream.base_url is not None:
            assert upstream.log_dir is not None, (
                "ApiGatewayConfig.log_dir must be set before run_gateway() runs"
            )
            gateway_server, gateway_state = create_server(
                host="0.0.0.0",
                port=0,
                upstream_base_url=upstream.base_url,
                upstream_api_key=upstream.api_key,
                log_dir=upstream.log_dir / "gateway",
                record_bodies=upstream.record_bodies,
            )
            port = int(gateway_server.server_address[1])
            gateway_thread = threading.Thread(
                target=gateway_server.serve_forever,
                name="perfrace-gateway",
                daemon=True,
            )
            gateway_thread.start()
            logger.info("Gateway listening: port=%s", port)
            yield {
                "container_gateway_base_url": f"http://host.docker.internal:{port}",
                "host_gateway_base_url": f"http://127.0.0.1:{port}",
                "gateway_secret": gateway_state.secret,
                "gateway_log_dir": str(gateway_state.log_dir.resolve()),
            }
        else:
            logger.info("No upstream endpoint configured; trials get no LLM_* env injection")
            yield {}
    finally:
        if gateway_server is not None:
            logger.info("Stopping gateway")
            gateway_server.shutdown()
            gateway_server.server_close()
        if gateway_thread is not None:
            gateway_thread.join(timeout=5)


@dataclass(frozen=True)
class CostModel:
    input_cost_per_token: float
    cached_input_cost_per_token: float
    output_cost_per_token: float


def estimate_cost_usd(model: str | None, usage: SessionUsage) -> float | None:
    if model is None or not usage.usage_complete:
        return None
    cost_model = load_cost_models().get(model)
    if cost_model is None:
        return None
    uncached_input_tokens = max(usage.input_tokens - usage.cached_input_tokens, 0)
    return (
        uncached_input_tokens * cost_model.input_cost_per_token
        + usage.cached_input_tokens * cost_model.cached_input_cost_per_token
        + usage.output_tokens * cost_model.output_cost_per_token
    )


def load_cost_models() -> dict[str, CostModel]:
    from perfrace.settings import settings

    configured = settings().get("cost_models_file")
    path = (
        Path(configured).expanduser()
        if configured
        else Path(__file__).resolve().parents[1] / "resources" / "cost-models.toml"
    )
    if not path.exists():
        return {}
    data = tomllib.loads(path.read_text())
    result: dict[str, CostModel] = {}
    for name, values in data.get("cost_models", {}).items():
        result[str(name)] = CostModel(
            input_cost_per_token=float(values["input_cost_per_token"]),
            cached_input_cost_per_token=float(values["cached_input_cost_per_token"]),
            output_cost_per_token=float(values["output_cost_per_token"]),
        )
    return result


def _cached_input_tokens(usage: dict[str, Any]) -> int:
    details = (
        usage.get("prompt_tokens_details")
        or usage.get("input_tokens_details")
        or usage.get("input_token_details")
        or {}
    )
    if not isinstance(details, dict):
        return 0
    return int(details.get("cached_tokens") or 0)


def _single_model(models: set[str]) -> str | None:
    if len(models) != 1:
        return None
    return next(iter(models))


def _parse_session_path(path: str) -> tuple[str, str] | None:
    parsed = urlparse(path)
    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) < 3 or parts[0] != "sessions":
        return None
    return parts[1], "/".join(parts[2:])


def _request_session_and_suffix(
    state: GatewayState,
    path: str,
    headers: Any,
) -> tuple[str, str] | None:
    parsed = _parse_session_path(path)
    if parsed:
        return parsed

    suffix = _parse_default_path(path)
    if suffix is None:
        return None
    session_id = state.session_for_api_key(_bearer_token(headers))
    if session_id is None:
        return None
    return session_id, suffix


def _parse_default_path(path: str) -> str | None:
    parsed = urlparse(path)
    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) >= 1 and parts[0] == "v1":
        return "/".join(parts)
    return None


def _is_summary_suffix(suffix: str) -> bool:
    return suffix == "summary"


def _bearer_token(headers: Any) -> str | None:
    auth = headers.get("Authorization") if hasattr(headers, "get") else None
    if not auth:
        return None
    prefix = "Bearer "
    if auth.startswith(prefix):
        return auth[len(prefix) :]
    return None


def _forward_json(
    *,
    state: GatewayState,
    session_id: str,
    suffix: str,
    body: dict[str, Any],
) -> tuple[int, dict[str, str], bytes]:
    with _open_upstream(state=state, session_id=session_id, suffix=suffix, body=body) as response:
        return response.status, dict(response.headers), response.read()


@contextmanager
def _watch_disconnect(client: socket.socket, upstream: Any) -> Generator[threading.Event, None, None]:
    """Cancel a blocked upstream read when the downstream connection disappears."""
    stopped = threading.Event()
    disconnected = threading.Event()
    # A duplicate descriptor lets shutdown interrupt read1 without touching
    # urllib's buffered-reader internals or blocking on its read lock.
    cancel_socket = socket.socket(fileno=os.dup(upstream.fileno()))

    def watch() -> None:
        while not stopped.wait(0.1):
            try:
                if not select.select([client], [], [], 0)[0]:
                    continue
                pending = client.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
                if pending:
                    # This HTTP/1.0 handler accepts one request per connection.
                    return
            except BlockingIOError:
                continue
            except OSError:
                pass
            disconnected.set()
            try:
                cancel_socket.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            return

    thread = threading.Thread(target=watch, daemon=True)
    thread.start()
    try:
        yield disconnected
    finally:
        stopped.set()
        thread.join()
        cancel_socket.close()


def _open_upstream(
    *, state: GatewayState, session_id: str, suffix: str, body: dict[str, Any],
) -> Any:
    """Open one HTTP attempt; callers own consumption and closing the response."""
    if state.upstream_base_url.endswith("/v1") and suffix.startswith("v1/"):
        url = f"{state.upstream_base_url}/{suffix.removeprefix('v1/')}"
    else:
        url = f"{state.upstream_base_url}/{suffix}"
    data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, method="POST")
    request.add_header("Content-Type", "application/json")
    request.add_header("Accept", "text/event-stream" if body.get("stream") else "application/json")
    request.add_header("Accept-Encoding", "identity")
    request.add_header("X-PerfRace-Session", session_id)

    if state.upstream_api_key:
        request.add_header("Authorization", f"Bearer {state.upstream_api_key}")

    try:
        return urllib.request.urlopen(request, timeout=600)
    except urllib.error.HTTPError as exc:
        return exc


def _recorded_body(raw: bytes | None) -> Any:
    """Keep JSON fields intact and encode non-JSON bodies losslessly."""
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return {"encoding": "base64", "data": base64.b64encode(raw).decode("ascii")}
