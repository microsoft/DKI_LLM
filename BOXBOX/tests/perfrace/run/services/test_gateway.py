from __future__ import annotations

import asyncio
import base64
import json
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar

import pytest

from perfrace.run.config import ApiGatewayConfig
from perfrace.run.services.gateway import (
    GatewayError,
    GatewayState,
    SessionUsage,
    decode_gateway_api_key,
    estimate_cost_usd,
    read_gateway_summary,
    run_gateway,
    gateway_api_key,
    _forward_json,
    _request_session_and_suffix,
    _wait_for_healthcheck,
)


class _Response:
    status = 200
    headers: ClassVar[dict[str, str]] = {"Content-Type": "application/json"}

    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def read(self) -> bytes:
        return b"{}"


def test_session_usage_accepts_chat_and_responses_usage_shapes() -> None:
    usage = SessionUsage()
    usage.add(
        "gpt-5.4",
        {
            "prompt_tokens": 10,
            "completion_tokens": 3,
            "prompt_tokens_details": {"cached_tokens": 4},
        },
    )
    usage.add("gpt-5.4", {"input_tokens": 7, "output_tokens": 5, "total_tokens": 20})

    assert usage.to_json_dict() == {
        "input_tokens": 17,
        "cached_input_tokens": 4,
        "output_tokens": 8,
        "total_tokens": 33,
        "requests": 2,
        "usage_complete": True,
        "models": ["gpt-5.4"],
    }


def test_gateway_state_records_and_summarizes(tmp_path: Path) -> None:
    state = GatewayState(
        upstream_base_url="http://localhost:4000/v1",
        upstream_api_key="sk-test",
        log_dir=tmp_path,
        secret="test-secret",
    )
    usage = {
        "prompt_tokens": 11,
        "completion_tokens": 2,
        "prompt_tokens_details": {"cached_tokens": 4},
    }
    state.record({
        "call_id": "test-call", "session_id": "session-1", "model": "gpt-5.5",
        "status": "success", "request_body": {"model": "gpt-5.5"},
        "response_body": {"usage": usage}, "usage": usage,
    })

    summary = state.summary("session-1")
    assert summary["input_tokens"] == 11
    assert summary["cached_input_tokens"] == 4
    assert summary["output_tokens"] == 2
    assert summary["total_tokens"] == 13
    assert summary["requests"] == 1
    assert summary["model"] == "gpt-5.5"
    assert Path(summary["log_path"]).exists()
    record = json.loads(Path(summary["log_path"]).read_text(encoding="utf-8"))
    assert record["usage"] == record["response_body"]["usage"] == usage
    assert record["bodies_recorded"] is True


def test_read_gateway_summary_uses_host_control_plane(monkeypatch) -> None:
    captured: dict[str, str] = {}

    class SummaryResponse(_Response):
        def read(self) -> bytes:
            return b'{"session_id":"trial-1","input_tokens":10}'

    def fake_urlopen(url: str, timeout: int):
        captured["url"] = url
        captured["timeout"] = str(timeout)
        return SummaryResponse()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    summary = asyncio.run(read_gateway_summary("http://127.0.0.1:44071/", "trial-1"))

    assert captured == {
        "url": "http://127.0.0.1:44071/sessions/trial-1/summary",
        "timeout": "30",
    }
    assert summary == {"session_id": "trial-1", "input_tokens": 10}


def test_estimate_cost_uses_short_alias_cost_model() -> None:
    usage = SessionUsage(input_tokens=11, cached_input_tokens=4, output_tokens=2)

    assert estimate_cost_usd("gpt-5.5", usage) == (7 * 5.0e-6 + 4 * 0.5e-6 + 2 * 30.0e-6)


def test_missing_usage_is_distinct_from_reported_zero() -> None:
    usage = SessionUsage()
    usage.add("gpt-5.5", {"input_tokens": 0, "output_tokens": 0})
    assert usage.usage_complete is True
    assert estimate_cost_usd("gpt-5.5", usage) == 0
    usage.add("gpt-5.5", None)
    assert usage.requests == 2
    assert usage.usage_complete is False
    assert estimate_cost_usd("gpt-5.5", usage) is None


def test_forward_json_does_not_duplicate_v1_prefix(
    tmp_path: Path,
    monkeypatch,
) -> None:
    captured: dict[str, str] = {}

    def fake_urlopen(request, timeout: int):
        captured["url"] = request.full_url
        captured["timeout"] = str(timeout)
        return _Response()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    state = GatewayState(
        upstream_base_url="http://localhost:4000/v1",
        upstream_api_key=None,
        log_dir=tmp_path,
        secret="test-secret",
    )

    _forward_json(
        state=state,
        session_id="trial-1",
        suffix="v1/chat/completions",
        body={"model": "gpt-5.2"},
    )

    assert captured["url"] == "http://localhost:4000/v1/chat/completions"


def test_forward_json_does_not_forward_trial_authorization(
    tmp_path: Path,
    monkeypatch,
) -> None:
    captured: dict[str, str] = {}

    def fake_urlopen(request, timeout: int):
        captured.update(dict(request.header_items()))
        return _Response()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    state = GatewayState(
        upstream_base_url="http://localhost:4000/v1",
        upstream_api_key=None,
        log_dir=tmp_path,
        secret="test-secret",
    )

    _forward_json(
        state=state,
        session_id="trial-1",
        suffix="v1/chat/completions",
        body={"model": "gpt-5.2"},
    )

    assert "Authorization" not in captured
    assert captured["X-perfrace-session"] == "trial-1"


def test_default_paths_resolve_session_from_bearer_token(tmp_path: Path) -> None:
    secret = "test-secret"
    state = GatewayState(
        upstream_base_url="http://localhost:4000/v1",
        upstream_api_key=None,
        log_dir=tmp_path,
        secret=secret,
    )
    token = gateway_api_key("trial-1", "gpt-5.5", secret=secret)

    parsed = _request_session_and_suffix(
        state,
        "/v1/chat/completions",
        {"Authorization": f"Bearer {token}"},
    )

    assert parsed == ("trial-1", "v1/chat/completions")
    assert decode_gateway_api_key(token, secret=secret) == ("trial-1", "gpt-5.5")


def test_session_path_resolves_summary(tmp_path: Path) -> None:
    state = GatewayState(
        upstream_base_url="http://localhost:4000/v1",
        upstream_api_key=None,
        log_dir=tmp_path,
        secret="test-secret",
    )

    assert _request_session_and_suffix(state, "/sessions/trial-1/summary", {}) == (
        "trial-1",
        "summary",
    )


def test_run_gateway_accepts_ready_healthcheck(monkeypatch) -> None:
    calls = []

    def fake_urlopen(url: str, timeout: int):
        calls.append((url, timeout))
        return _Response()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    with run_gateway(ApiGatewayConfig(healthcheck="http://127.0.0.1:4000/health")) as kwargs:
        assert kwargs == {}

    assert calls == [("http://127.0.0.1:4000/health", 5)]


def test_run_gateway_stops_before_yielding_when_healthcheck_fails(monkeypatch) -> None:
    def unavailable(url: str, timeout: int):
        raise urllib.error.URLError("unavailable")

    def short_healthcheck(url: str) -> None:
        _wait_for_healthcheck(url, ready_timeout_sec=0.01, poll_interval_sec=0)

    monkeypatch.setattr("urllib.request.urlopen", unavailable)
    monkeypatch.setattr("perfrace.run.services.gateway._wait_for_healthcheck", short_healthcheck)
    with (
        pytest.raises(GatewayError, match="healthcheck did not pass"),
        run_gateway(ApiGatewayConfig(healthcheck="http://127.0.0.1:4000/health")),
    ):
        pytest.fail("The caller must not run when the configured healthcheck fails")


def test_run_gateway_yields_empty_kwargs_without_a_gateway_config(tmp_path: Path) -> None:
    with run_gateway(None) as kwargs:
        assert kwargs == {}


def test_run_gateway_yields_empty_kwargs_without_a_base_url(tmp_path: Path) -> None:
    gateway = ApiGatewayConfig(base_url=None, log_dir=tmp_path)

    with run_gateway(gateway) as kwargs:
        assert kwargs == {}


def test_run_gateway_starts_and_cleanly_stops_the_gateway_server(tmp_path: Path) -> None:
    gateway = ApiGatewayConfig(
        base_url="http://localhost:9999/v1", api_key="upstream-secret", log_dir=tmp_path
    )

    with run_gateway(gateway) as kwargs:
        assert kwargs["container_gateway_base_url"].startswith("http://host.docker.internal:")
        assert kwargs["host_gateway_base_url"].startswith("http://127.0.0.1:")
        assert isinstance(kwargs["gateway_secret"], str) and kwargs["gateway_secret"]
        assert Path(kwargs["gateway_log_dir"]) == (tmp_path / "gateway").resolve()

    # Exiting the context must shut the server thread down without hanging;
    # reaching this line at all is the assertion.


@pytest.mark.parametrize("record_bodies", [True, False])
def test_gateway_rejects_reset_and_preserves_cumulative_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record_bodies: bool,
) -> None:
    usages = [
        {"input_tokens": 3, "output_tokens": 2},
        {"input_tokens": 5, "output_tokens": 2},
    ]
    responses = iter(json.dumps({"usage": usage}).encode() for usage in usages)
    monkeypatch.setattr(
        "perfrace.run.services.gateway._forward_json",
        lambda **kwargs: (200, {"Content-Type": "application/json"}, next(responses)),
    )
    gateway = ApiGatewayConfig(
        base_url="http://localhost:9999/v1", log_dir=tmp_path, record_bodies=record_bodies,
    )
    body = {"model": "test-model", "input": [{"type": "reasoning", "encrypted_content": "opaque"}]}
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with run_gateway(gateway) as settings:
        base = settings["host_gateway_base_url"]
        token = gateway_api_key("trial-1", "test-model", secret=settings["gateway_secret"])
        request = urllib.request.Request(
            f"{base}/v1/responses",
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        )

        def summary():
            with opener.open(f"{base}/sessions/trial-1/summary", timeout=5) as response:
                return json.load(response)

        previous = summary()
        assert previous["requests"] == 0
        records = []
        for usage in usages:
            with opener.open(request, timeout=5) as response:
                assert response.status == 200
            current = summary()
            for field in ("input_tokens", "output_tokens"):
                assert current[field] - previous[field] == usage[field]
            assert current["requests"] - previous["requests"] == 1
            log_path = Path(current["log_path"])
            saved_log = log_path.read_bytes()
            reset = urllib.request.Request(f"{base}/sessions/trial-1/reset", data=b"{}")
            with pytest.raises(urllib.error.HTTPError) as error:
                opener.open(reset, timeout=5)
            assert error.value.code == 404
            error.value.close()
            assert summary() == current
            assert log_path.read_bytes() == saved_log
            records.append(json.loads(saved_log.splitlines()[-1]))
            record = records[-1]
            assert log_path == tmp_path / "gateway" / "trial-1.jsonl"
            assert record["request_body"] == (body if record_bodies else None)
            assert record["response_body"] == ({"usage": usage} if record_bodies else None)
            assert record["usage"] == usage
            assert record["bodies_recorded"] is record_bodies
            assert record["endpoint"] == "/v1/responses"
            assert record["status"] == "success" and record["http_status"] == 200
            assert record["error"] is None
            assert datetime.fromisoformat(record["finished_at"]) >= datetime.fromisoformat(record["started_at"])
            assert record["duration_ms"] >= 0
            assert [json.loads(line) for line in saved_log.splitlines()] == records
            previous = current
        assert current["total_tokens"] == 12
        assert current["requests"] == 2
        assert len({record["call_id"] for record in records}) == 2


@pytest.mark.parametrize("separator", ["\n", "\r", "\t", " ", "\0", "\x7f", "\u2603"])
def test_invalid_upstream_credential_is_rejected_without_echoing_it(
    tmp_path: Path, separator: str,
) -> None:
    credential = f"private-marker{separator}private-marker"
    with pytest.raises(GatewayError) as error:
        GatewayState(
            upstream_base_url="http://localhost:9999/v1",
            upstream_api_key=credential,
            log_dir=tmp_path / "logs",
            secret="test-secret",
        )
    assert "private-marker" not in str(error.value)
    assert not (tmp_path / "logs").exists()


def test_proxy_transport_failure_hides_secrets_and_allows_recovery(
    tmp_path: Path, monkeypatch, caplog,
) -> None:
    credential = "private-upstream-marker"
    attempts = 0

    def forward(**kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ValueError(f"Invalid header value: Bearer {credential}")
        return 200, {"Content-Type": "application/json"}, json.dumps({
            "model": "test-model", "usage": {"input_tokens": 3, "output_tokens": 2},
        }).encode()

    monkeypatch.setattr("perfrace.run.services.gateway._forward_json", forward)
    gateway = ApiGatewayConfig(
        base_url="http://localhost:9999/v1", api_key=credential, log_dir=tmp_path,
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with run_gateway(gateway) as settings:
        token = gateway_api_key(
            "trial-1", "test-model", secret=settings["gateway_secret"],
        )
        base = settings["host_gateway_base_url"]
        request = urllib.request.Request(
            f"{base}/v1/responses",
            data=json.dumps({"model": "test-model"}).encode(),
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        )
        with pytest.raises(urllib.error.HTTPError) as error:
            opener.open(request, timeout=5)
        assert error.value.code == 502
        body = error.value.read().decode()
        error.value.close()
        assert json.loads(body) == {"error": "upstream request failed"}
        assert credential not in body

        with opener.open(request, timeout=5) as response:
            assert response.status == 200
        with opener.open(f"{base}/sessions/trial-1/summary", timeout=5) as response:
            summary = json.load(response)
        assert summary["requests"] == 2
        assert summary["total_tokens"] == 5
        assert summary["usage_complete"] is False
        assert summary["cost_usd"] is None
        records = [json.loads(line) for line in Path(summary["log_path"]).read_text().splitlines()]
        assert [record["status"] for record in records] == ["failure", "success"]
        assert records[0]["http_status"] is None
        assert records[0]["usage"] is None
        assert records[0]["response_body"] is None
        assert records[0]["error"]["type"] == "ValueError"

    assert "error_type=ValueError" in caplog.text
    assert credential not in caplog.text
    assert "Invalid header value" not in caplog.text
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert credential not in path.read_text()


def _call_gateway(settings, body, endpoint="/v1/responses"):
    token = gateway_api_key("trial-1", body["model"], secret=settings["gateway_secret"])
    request = urllib.request.Request(
        f"{settings['host_gateway_base_url']}{endpoint}",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        response = opener.open(request, timeout=5)
    except urllib.error.HTTPError as exc:
        response = exc
    with response:
        return response.status, response.read()


@pytest.mark.parametrize("endpoint,status", [("/v1/chat/completions", 200), ("/v1/responses", 429)])
def test_gateway_records_actual_http_exchange(tmp_path: Path, endpoint: str, status: int) -> None:
    response_body = {
        "id": "upstream-result", "model": "resolved-model",
        "choices": [{"message": {"content": "answer", "opaque": {"data": "retained"}}}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 2},
    }
    raw = json.dumps(response_body, indent=2).encode() if status == 200 else b"unavailable\xff"
    observed = []

    class Upstream(BaseHTTPRequestHandler):
        def do_POST(self):
            observed.append((
                self.path, self.headers["Authorization"], self.headers["X-PerfRace-Session"],
                json.loads(self.rfile.read(int(self.headers["Content-Length"]))),
            ))
            self.send_response(status)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args):
            pass

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    thread.start()
    body = {"model": "gpt-5.5", "messages": [{"role": "user", "content": "question"}], "extra": [1, 2]}
    config = ApiGatewayConfig(
        base_url=f"http://127.0.0.1:{upstream.server_port}/v1",
        api_key="upstream-secret", log_dir=tmp_path,
    )
    try:
        with run_gateway(config) as settings:
            assert _call_gateway(settings, body, endpoint) == (status, raw)
        assert observed == [(endpoint, "Bearer upstream-secret", "trial-1", body)]
        text = (tmp_path / "gateway" / "trial-1.jsonl").read_text()
        record = json.loads(text)
        assert record["request_body"] == body
        assert record["http_status"] == status
        assert "upstream-secret" not in text
        if status == 200:
            assert record["response_body"] == response_body
            assert record["response_id"] == "upstream-result"
            assert record["usage"] == response_body["usage"]
        else:
            assert record["status"] == "failure"
            assert record["error"]["source"] == "upstream"
            assert record["response_body"]["encoding"] == "base64"
            assert base64.b64decode(record["response_body"]["data"]) == raw
    finally:
        upstream.shutdown()
        upstream.server_close()
        thread.join(timeout=5)


def test_concurrent_calls_survive_a_log_write_failure(tmp_path: Path, monkeypatch, caplog) -> None:
    attempts = []

    def forward(**kwargs):
        attempts.append(kwargs["body"])
        return 200, {}, b'{"usage":{"input_tokens":3,"output_tokens":2}}'

    original_open = Path.open
    failed = False

    def open_with_one_failure(path, mode="r", *args, **kwargs):
        nonlocal failed
        if path.suffix == ".jsonl" and mode == "a" and not failed:
            failed = True
            raise OSError("private-error-details")
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr("perfrace.run.services.gateway._forward_json", forward)
    monkeypatch.setattr(Path, "open", open_with_one_failure)
    config = ApiGatewayConfig(base_url="http://localhost:9999/v1", log_dir=tmp_path)
    with run_gateway(config) as settings:
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(
                lambda i: _call_gateway(settings, {"model": "gpt-5.5", "input": str(i)}),
                range(6),
            ))
        summary = asyncio.run(read_gateway_summary(settings["host_gateway_base_url"], "trial-1"))
    assert all(status == 200 for status, _ in results)
    assert len(attempts) == summary["requests"] == 6
    assert summary["total_tokens"] == 30
    assert summary["usage_complete"] is True
    records = [json.loads(line) for line in Path(summary["log_path"]).read_text().splitlines()]
    assert len(records) == len({r["call_id"] for r in records}) == 5
    assert "Failed to persist gateway call" in caplog.text
    assert "private-error-details" not in caplog.text
