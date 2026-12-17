"""`session_report.wait_until_ready` keeps waiting when one Postgres poll fails.

8/12: the DAG `online_session` failed after 80 minutes of waiting because a single poll hit "Temporary failure in
name resolution" while the Docker VM was out of memory. No Postgres or network needed.

Run:
    .venv/Scripts/python.exe stream/test_session_report.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import session_report  # noqa: E402


def test_failed_poll_is_retried() -> None:
    answers = [OSError("Temporary failure in name resolution"), (False, 1, 3), (True, 0, 0)]
    calls, sleeps = [], []

    def fake_readiness(dsn, sid):
        calls.append(sid)
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a

    real_r, real_sleep = session_report._readiness, session_report.time.sleep
    session_report._readiness = fake_readiness
    session_report.time.sleep = sleeps.append
    try:
        session_report.wait_until_ready("dsn", "room1", timeout_s=60, poll_s=5)
    finally:
        session_report._readiness, session_report.time.sleep = real_r, real_sleep
    assert len(calls) == 3 and sleeps == [5, 5], (calls, sleeps)
    print("  [PASS] a failed poll is logged and retried, the wait ends when the room is ready")


def test_timeout_still_raises() -> None:
    real_r, real_sleep = session_report._readiness, session_report.time.sleep
    session_report._readiness = lambda dsn, sid: (_ for _ in ()).throw(OSError("down"))
    session_report.time.sleep = lambda s: None
    try:
        session_report.wait_until_ready("dsn", "room1", timeout_s=0, poll_s=5)
        raise AssertionError("must time out")
    except TimeoutError:
        pass
    finally:
        session_report._readiness, session_report.time.sleep = real_r, real_sleep
    print("  [PASS] Postgres down for the whole wait still ends in TimeoutError")


if __name__ == "__main__":
    test_failed_poll_is_retried()
    test_timeout_still_raises()
    print("OK")
