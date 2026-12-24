"""Tests for J3 handling several products of one micro-batch at once (25/12). 0 API calls, no Postgres, no Kafka.

    python stream/test_j3_parallel.py      # last line must be OK
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "stream"), str(ROOT / "stream" / "jobs")]
import j3_product as j3  # noqa: E402


def ev(product: str, version: int, event: str = "close", room: str = "A") -> dict:
    return {"stream_id": room, "product": product, "version": version, "event": event}


def test_skip_replaced() -> None:
    batch = [ev("m01", 1), ev("m02", 1), {"stream_id": "A", "product": "m03", "version": 1, "event": "open"},
             ev("m01", 2), ev("m01", 1, room="B"), ev("m04", 1), ev("m04", 2, "dropped"), ev("m02", 2, "final")]
    got = [(e["stream_id"], e["product"], e["version"]) for e in j3.product_events(batch)]
    assert got == [("A", "m01", 2), ("B", "m01", 1), ("A", "m02", 2)]  # newest version only, rooms kept apart


def test_at_once() -> None:
    now, peak, lock = 0, 0, threading.Lock()

    def handle(_ev: dict) -> int:
        nonlocal now, peak
        with lock:
            now += 1
            peak = max(peak, now)
        time.sleep(0.1)
        with lock:
            now -= 1
        return 1
    events = [ev(f"m{i:02d}", 1) for i in range(8)]
    assert j3.run_products(events, handle, 4) == 8 and peak == 4
    peak = 0
    assert j3.run_products(events[:3], handle, 1) == 3 and peak == 1  # --workers 1: one by one, as before
    assert j3.run_products([], handle, 4) == 0


def test_error_after_the_rest() -> None:
    saved = []

    def handle(e: dict) -> int:
        if e["product"] == "m00":
            raise RuntimeError("Postgres down")
        time.sleep(0.05)
        saved.append(e["product"])
        return 1
    try:
        j3.run_products([ev(f"m{i:02d}", 1) for i in range(5)], handle, 4)
    except RuntimeError as ex:
        assert str(ex) == "Postgres down"
    else:
        raise AssertionError("the error must reach Spark so that the batch is replayed")
    assert sorted(saved) == ["m01", "m02", "m03", "m04"]


if __name__ == "__main__":
    for t in (test_skip_replaced, test_at_once, test_error_after_the_rest):
        t()
        print(f"  [PASS] {t.__name__}")
    print("OK")
