#!/usr/bin/env python3
"""Replay timestamped operational metrics through PySAD RelativeEntropy."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.replay import score_streams


def load_stream(path: Path) -> np.ndarray:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["timestamp", "value"]:
            raise ValueError(f"{path} must have timestamp,value columns")
        values = np.fromiter((float(row["value"]) for row in reader), dtype=np.float64)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError(f"{path} contains no finite values")
    return values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    files = sorted(args.input.glob("*.csv"))
    if not files:
        raise ValueError(f"no CSV streams under {args.input}")
    streams = [(path.name, load_stream(path)) for path in files]

    started = time.perf_counter()
    results = score_streams(streams)
    detect_seconds = time.perf_counter() - started

    if not math.isfinite(detect_seconds) or detect_seconds <= 0:
        raise RuntimeError("invalid detection duration")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"streams": results}, separators=(",", ":"), allow_nan=False),
        encoding="utf-8",
    )
    print(f"DETECT_SECONDS={detect_seconds:.9f}")


if __name__ == "__main__":
    main()
