#!/usr/bin/env python3
"""Compare the complete observable detector outputs."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path


def fail(message: str) -> None:
    raise SystemExit(message)


def main(actual_path: Path, expected_path: Path) -> None:
    actual = json.loads(actual_path.read_text(encoding="utf-8"))
    expected = json.loads(expected_path.read_text(encoding="utf-8"))
    actual_streams = actual.get("streams")
    expected_streams = expected.get("streams")
    if not isinstance(actual_streams, list) or not isinstance(expected_streams, list):
        fail("result is missing stream outputs")
    if len(actual_streams) != len(expected_streams):
        fail("stream count differs")

    for index, (actual_stream, expected_stream) in enumerate(
        zip(actual_streams, expected_streams)
    ):
        for field in ("stream", "records"):
            if actual_stream.get(field) != expected_stream.get(field):
                fail(f"stream {index} {field} differs")
        actual_scores = actual_stream.get("scores")
        expected_scores = expected_stream.get("scores")
        if not isinstance(actual_scores, list) or not isinstance(expected_scores, list):
            fail(f"stream {index} is missing scores")
        if len(actual_scores) != len(expected_scores):
            fail(f"stream {index} score count differs")
        for score_index, (actual_score, expected_score) in enumerate(
            zip(actual_scores, expected_scores)
        ):
            if not isinstance(actual_score, (int, float)) or not math.isfinite(actual_score):
                fail(f"stream {index} score {score_index} is invalid")
            if actual_score != expected_score:
                fail(f"stream {index} score {score_index} differs")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
