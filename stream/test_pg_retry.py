"""Test common.get_pg_conn_retry without Postgres (8/12: one slow connect killed J3 and the whole spark container).

Run: .venv/Scripts/python.exe stream/test_pg_retry.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def _fake_connect(outcomes):
    calls = []

    def connect(dsn=None, autocommit=True):
        calls.append(dsn)
        out = outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return out
    return connect, calls


def test_slow_connects_are_retried() -> None:
    orig = common.get_pg_conn
    connect, calls = _fake_connect([TimeoutError("connection timeout expired"), OSError("dns"), "CONN"])
    sleeps: list[float] = []
    common.get_pg_conn = connect
    try:
        got = common.get_pg_conn_retry("dsn", total_s=60, sleep=sleeps.append, label="T")
    finally:
        common.get_pg_conn = orig
    assert got == "CONN", got
    assert len(calls) == 3, calls
    assert sleeps == [2.0, 4.0], sleeps
    print("OK slow connects are retried")


def test_gives_up_after_budget() -> None:
    orig = common.get_pg_conn
    connect, calls = _fake_connect([TimeoutError("down")] * 5)
    common.get_pg_conn = connect
    try:
        try:
            common.get_pg_conn_retry("dsn", total_s=0, sleep=lambda s: None)
        except TimeoutError:
            pass
        else:
            raise AssertionError("should raise when the retry budget is spent")
    finally:
        common.get_pg_conn = orig
    assert len(calls) == 1, calls
    print("OK gives up after the retry budget")


if __name__ == "__main__":
    test_slow_connects_are_retried()
    test_gives_up_after_budget()
