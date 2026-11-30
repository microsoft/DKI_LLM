from __future__ import annotations

import base64
import http.client
import json
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from perfrace.run.config import ApiGatewayConfig
from perfrace.run.services import gateway
from perfrace.run.services.gateway import gateway_api_key, run_gateway
from perfrace.run.services.sse import SSEObserver

USAGE = {"input_tokens": 17, "output_tokens": 3, "input_tokens_details": {"cached_tokens": 11}}
CHAT_USAGE = {"prompt_tokens": 17, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 11}}


def event(value, newline=b"\n"):
    return b"data: " + json.dumps(value, ensure_ascii=False).encode() + newline * 2


def response_end(kind="response.completed", usage=USAGE):
    return event({"type": kind, "response": {"id": "resp-test", "usage": usage}})


@contextmanager
def upstream_server(handler):
    class Upstream(BaseHTTPRequestHandler):
        def do_POST(self):
            handler(self)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def request(settings, *, session="trial-1", endpoint="responses", model="test-model"):
    key = gateway_api_key(session, "test-model", secret=settings["gateway_secret"])
    return urllib.request.Request(
        f"{settings['host_gateway_base_url']}/v1/{endpoint}",
        data=json.dumps({"model": model, "stream": True}).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )


def opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def records(tmp_path, session="trial-1"):
    return [json.loads(line) for line in (tmp_path / "gateway" / f"{session}.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("newline", [b"\n", b"\r\n", b"\r"])
def test_observer_frames_utf8_multiline_events_across_every_byte(newline):
    raw = (
        b": heartbeat" + newline * 2
        + b"event: response.output_text.delta" + newline
        + b'data: {"delta":' + newline + 'data: "你好"}'.encode() + newline * 2
        + response_end().replace(b"\n", newline)
    )
    observer = SSEObserver(responses=True)
    for value in raw:
        observer.feed(bytes([value]))
    observer.finish()
    assert observer.terminal and observer.error is None
    assert observer.response_id == "resp-test"
    assert observer.usage == USAGE


@pytest.mark.parametrize("responses", [True, False])
def test_usage_snapshots_are_not_summed(responses):
    observer = SSEObserver(responses=responses)
    raw = response_end() * 2 if responses else (
        event({"id": "chat-test", "usage": CHAT_USAGE}) * 2 + b"data: [DONE]\n\n"
    )
    observer.feed(raw)
    observer.finish()
    assert observer.usage == (USAGE if responses else CHAT_USAGE)
    assert observer.error is None


@pytest.mark.parametrize("kind", ["response.failed", "response.incomplete"])
def test_failed_terminal_event_keeps_usage(kind):
    observer = SSEObserver(responses=True)
    observer.feed(response_end(kind))
    observer.finish()
    assert observer.terminal and observer.error["type"] == kind
    assert observer.usage == USAGE


@pytest.mark.parametrize("raw", [b"data: {}\n\n", response_end().rstrip(b"\n"), b"data: [DONE]\n\n"])
def test_responses_requires_dispatched_terminal_response(raw):
    observer = SSEObserver(responses=True)
    observer.feed(raw)
    observer.finish()
    assert observer.error["type"] == "IncompleteStream"


@pytest.mark.parametrize("raw,kind", [
    (b"data: broken\n\n", "InvalidStreamEvent"),
    (event({"type": "error", "message": "private upstream details"}), "StreamError"),
])
def test_invalid_or_error_events_are_reported_without_echoing_payload(raw, kind):
    observer = SSEObserver(responses=True)
    observer.feed(raw)
    observer.finish()
    assert observer.error["type"] == kind
    assert "private" not in observer.error["message"]


@pytest.mark.parametrize("endpoint", ["responses", "chat/completions"])
@pytest.mark.parametrize("record_bodies", [True, False])
def test_stream_is_forwarded_before_completion_and_accounted_once(tmp_path, endpoint, record_bodies):
    release = threading.Event()
    first = event({"type": "response.function_call_arguments.delta", "delta": '你好{"path":'})
    final = response_end() if endpoint == "responses" else (
        event({"id": "chat-test", "usage": CHAT_USAGE}) * 2 + b"data: [DONE]\n\n"
    )
    observed = []

    def serve(handler):
        body = json.loads(handler.rfile.read(int(handler.headers["Content-Length"])))
        observed.append((body, handler.headers["X-PerfRace-Session"], handler.headers["Accept"]))
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
        handler.send_header("Transfer-Encoding", "chunked")
        handler.end_headers()

        def write_chunk(data):
            handler.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            handler.wfile.flush()

        write_chunk(first)
        if not release.wait(timeout=5):
            return
        # Fragment UTF-8/JSON independently from HTTP chunk boundaries.
        for offset in range(0, len(final), 7):
            write_chunk(final[offset:offset + 7])
        handler.wfile.write(b"0\r\n\r\n")

    with (
        upstream_server(serve) as base,
        run_gateway(ApiGatewayConfig(base_url=base, log_dir=tmp_path, record_bodies=record_bodies)) as settings,
    ):
        try:
            with opener().open(request(settings, endpoint=endpoint), timeout=5) as response:
                assert response.headers["Content-Type"].startswith("text/event-stream")
                assert response.headers.get("Transfer-Encoding") is None
                assert response.read(len(first)) == first
                release.set()
                assert response.read() == final
            with opener().open(f"{settings['host_gateway_base_url']}/sessions/trial-1/summary") as response:
                summary = json.load(response)
            assert summary["requests"] == 1
            assert summary["input_tokens"] == 17 and summary["output_tokens"] == 3
            assert summary["cached_input_tokens"] == 11 and summary["usage_complete"]
        finally:
            release.set()
    assert observed == [({"model": "test-model", "stream": True}, "trial-1", "text/event-stream")]
    record, = records(tmp_path)
    assert record["status"] == "success"
    assert record["usage"] == (USAGE if endpoint == "responses" else CHAT_USAGE)
    assert record["response_id"] == ("resp-test" if endpoint == "responses" else "chat-test")
    if record_bodies:
        assert base64.b64decode(record["response_body"]["data"]) == first + final
    else:
        assert record["response_body"] is None and record["request_body"] is None


@pytest.mark.parametrize("raw,status,content_type,error_type", [
    (b"data: {}\n\n", 200, "text/event-stream", "IncompleteStream"),
    (b"data: broken\n\n", 200, "text/event-stream", "InvalidStreamEvent"),
    (b'{"error":"busy"}', 429, "application/json", "HTTPError"),
    (b'{}', 200, "application/json", "UnexpectedContentType"),
    (response_end(usage=None), 200, "text/event-stream", None),
])
def test_failures_and_missing_usage_preserve_response(tmp_path, raw, status, content_type, error_type):
    def serve(handler):
        handler.rfile.read(int(handler.headers["Content-Length"]))
        handler.send_response(status)
        handler.send_header("Content-Type", content_type)
        handler.end_headers()
        handler.wfile.write(raw)

    with (
        upstream_server(serve) as base,
        run_gateway(ApiGatewayConfig(base_url=base, log_dir=tmp_path)) as settings,
    ):
        try:
            response = opener().open(request(settings), timeout=5)
        except urllib.error.HTTPError as exc:
            response = exc
        with response:
            assert response.status == status and response.read() == raw
    record, = records(tmp_path)
    assert record["status"] == ("failure" if error_type else "success")
    assert (record["error"]["type"] if record["error"] else None) == error_type
    assert record["usage"] is None


def test_concurrent_sessions_and_model_restriction(tmp_path):
    observed = []

    def serve(handler):
        handler.rfile.read(int(handler.headers["Content-Length"]))
        observed.append(handler.headers["X-PerfRace-Session"])
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.end_headers()
        handler.wfile.write(response_end())

    with (
        upstream_server(serve) as base,
        run_gateway(ApiGatewayConfig(base_url=base, log_dir=tmp_path)) as settings,
    ):
        def call(session):
            with opener().open(request(settings, session=session), timeout=5) as response:
                assert response.read() == response_end()
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(call, [f"trial-{i}" for i in range(4)]))
        with pytest.raises(urllib.error.HTTPError) as error:
            opener().open(request(settings, model="wrong-model"), timeout=5)
        assert error.value.code == 403
        error.value.close()
    assert sorted(observed) == [f"trial-{i}" for i in range(4)]
    for session in observed:
        record, = records(tmp_path, session)
        assert record["session_id"] == session and record["usage"] == USAGE


@pytest.mark.parametrize("terminal", [False, True])
def test_client_disconnect_closes_idle_upstream_and_records_received_body(tmp_path, monkeypatch, terminal):
    upstream_closed = threading.Event()
    recorded = threading.Event()
    original_record = gateway.GatewayState.record

    def record(state, value):
        original_record(state, value)
        recorded.set()

    monkeypatch.setattr(gateway.GatewayState, "record", record)
    first = response_end() if terminal else event({"type": "response.output_text.delta", "delta": "partial"})

    def serve(handler):
        handler.rfile.read(int(handler.headers["Content-Length"]))
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.end_headers()
        handler.wfile.write(first)
        handler.wfile.flush()
        handler.connection.settimeout(5)
        if handler.rfile.read(1) == b"":
            upstream_closed.set()

    with (
        upstream_server(serve) as base,
        run_gateway(ApiGatewayConfig(base_url=base, log_dir=tmp_path)) as settings,
    ):
        url = urllib.parse.urlparse(settings["host_gateway_base_url"])
        client = http.client.HTTPConnection(url.hostname, url.port, timeout=5)
        req = request(settings)
        client.request("POST", "/v1/responses", body=req.data, headers=dict(req.header_items()))
        response = client.getresponse()
        assert response.read(len(first)) == first
        response.close()
        client.close()
        assert upstream_closed.wait(timeout=3), "Gateway kept generating after cancellation"
        assert recorded.wait(timeout=3)
    record, = records(tmp_path)
    assert record["status"] == ("success" if terminal else "failure")
    assert record["usage"] == (USAGE if terminal else None)
    if terminal:
        assert record["error"] is None
    else:
        assert record["error"]["type"] == "ConnectionAbortedError"
    assert base64.b64decode(record["response_body"]["data"]) == first


@pytest.mark.parametrize("before_headers", [True, False])
def test_stream_timeout_is_recorded_without_retry_or_appended_json(tmp_path, monkeypatch, before_headers):
    attempts = []
    first = event({"type": "response.output_text.delta", "delta": "partial"})
    original_open = gateway._open_upstream

    class InterruptedResponse:
        def __init__(self, wrapped):
            self.wrapped = wrapped
            self.read = False

        def __getattr__(self, key):
            return getattr(self.wrapped, key)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.wrapped.close()

        def read1(self, size):
            if self.read:
                raise TimeoutError("private transport details")
            self.read = True
            return self.wrapped.read1(size)

    def open_upstream(**kwargs):
        attempts.append(1)
        if before_headers:
            raise TimeoutError("private transport details")
        return InterruptedResponse(original_open(**kwargs))

    monkeypatch.setattr(gateway, "_open_upstream", open_upstream)

    def serve(handler):
        handler.rfile.read(int(handler.headers["Content-Length"]))
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.end_headers()
        handler.wfile.write(first)

    with (
        upstream_server(serve) as base,
        run_gateway(ApiGatewayConfig(base_url=base, log_dir=tmp_path)) as settings,
    ):
        try:
            response = opener().open(request(settings), timeout=5)
        except urllib.error.HTTPError as exc:
            response = exc
        with response:
            raw = response.read()
            assert response.status == (502 if before_headers else 200)
            if not before_headers:
                assert raw == first
    record, = records(tmp_path)
    assert len(attempts) == 1
    assert record["error"]["type"] == "TimeoutError"
    assert "private" not in json.dumps(record)
