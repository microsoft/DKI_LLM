"""Observe OpenAI SSE metadata without changing the forwarded bytes."""

from __future__ import annotations

import json
import re
from typing import Any


class SSEObserver:
    """Incrementally frame events, retaining only their accounting metadata."""

    def __init__(self, *, responses: bool):
        self.responses = responses
        self.usage: dict[str, Any] | None = None
        self.response_id: str | None = None
        self.terminal = False
        self.error: dict[str, str] | None = None
        self._pending = b""
        self._data: list[bytes] = []
        self._event = ""

    def fail(self, kind: str, message: str) -> None:
        if self.error is None:
            self.error = {"source": "upstream", "type": kind, "message": message}

    def feed(self, chunk: bytes) -> None:
        self._pending += chunk
        start = 0
        for match in re.finditer(rb"\r\n|\r|\n", self._pending):
            # A CR at the chunk boundary may be the first half of CRLF.
            if match.group() == b"\r" and match.end() == len(self._pending):
                break
            self._line(self._pending[start:match.start()])
            start = match.end()
        self._pending = self._pending[start:]

    def finish(self) -> None:
        if self._pending.endswith(b"\r"):
            self._line(self._pending[:-1])
        # SSE requires a blank line to dispatch an event, even at EOF.
        if not self.terminal:
            self.fail("IncompleteStream", "Stream ended without a terminal event")

    def _line(self, line: bytes) -> None:
        if not line:
            if self._data:
                self._dispatch(b"\n".join(self._data))
            self._data = []
            self._event = ""
            return
        name, _, value = line.partition(b":")
        if value.startswith(b" "):
            value = value[1:]
        if name == b"data":
            self._data.append(value)
        elif name == b"event":
            self._event = value.decode("utf-8", errors="replace")

    def _dispatch(self, data: bytes) -> None:
        if data == b"[DONE]":
            if not self.responses:
                self.terminal = True
            return
        try:
            event = json.loads(data)
        except (ValueError, UnicodeDecodeError):
            self.fail("InvalidStreamEvent", "Stream contained an invalid JSON event")
            return
        if not isinstance(event, dict):
            self.fail("InvalidStreamEvent", "Stream event was not an object")
            return
        kind = event.get("type", self._event)
        if kind == "error" or event.get("error"):
            self.fail("StreamError", "Upstream reported a stream error")
            self.terminal = True
        if self.responses:
            response = event.get("response")
            if isinstance(response, dict):
                self.response_id = response.get("id") or self.response_id
                if kind in ("response.completed", "response.failed", "response.incomplete"):
                    self.terminal = True
                    self._usage(response.get("usage"))
                    if kind != "response.completed":
                        self.fail(str(kind), "Upstream response did not complete")
        else:
            self.response_id = event.get("id") or self.response_id
            self._usage(event.get("usage"))

    def _usage(self, usage: Any) -> None:
        if isinstance(usage, dict):
            # Providers may repeat cumulative snapshots; never sum chunks.
            self.usage = usage
