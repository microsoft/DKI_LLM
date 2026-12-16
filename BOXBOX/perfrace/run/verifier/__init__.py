"""PerfRace verifier: runs an instance's own Harbor test script and reads
the ``measurement.json`` it produces (``verifier.py``), executing it
inside a disposable shadow container snapshotted from the trial's own live
state (``shadow.py``) so a wedged/OOM-killed run can never take the
agent's own container down with it.
"""

from __future__ import annotations

from perfrace.run.verifier.verifier import (
    MEASUREMENT_FILENAME,
    PerfRaceVerifier,
    PerfRaceVerifierResult,
)

__all__ = ["MEASUREMENT_FILENAME", "PerfRaceVerifier", "PerfRaceVerifierResult"]
