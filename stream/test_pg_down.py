"""Postgres down: registry lookups and LLM call logging must fall back quickly instead of blocking.

Before 2/12 a refused connection on Windows waited ~260 s per psycopg.connect (no connect_timeout), so J3 stalled
minutes per product and stream/test_m4.py hung when Docker was off. Uses a port nothing listens on; no Docker needed.

Run:
    .venv/Scripts/python.exe stream/test_pg_down.py
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
import common  # noqa: E402
import llm_gate  # noqa: E402

common.ensure_repo_paths()
import providers  # noqa: E402

DEAD = "postgresql://liveclip:liveclip@127.0.0.1:1/liveclip"  # one address, nothing listens on port 1
LIMIT = common.PG_CONNECT_TIMEOUT + 5  # Windows refuses after ~2 s per address; Linux at once


def test_registry_fallback() -> None:
    common._REGISTRY_CACHE.clear()
    t = time.monotonic()
    row = common.get_active_model("prompt", "card", dsn=DEAD)
    first = time.monotonic() - t
    assert first < LIMIT, f"first lookup took {first:.1f}s"
    assert row["params"].get("prompt") == common.DEFAULT_REGISTRY[("prompt", "card")]["params"].get("prompt"), row
    t = time.monotonic()
    for _ in range(10):
        common.get_active_model("prompt", "card", dsn=DEAD)
    again = time.monotonic() - t
    assert again < 0.1, f"cached lookups took {again:.2f}s"
    print(f"  [PASS] registry fallback with Postgres down ({first:.1f}s once, then cached)")


def test_gate_logging_backoff() -> None:
    calls = []

    def mock_call(_a, _k, _b):
        calls.append(1)
        return {"choices": [{"message": {"content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2}}

    gate = llm_gate.LLMGate(dsn=DEAD, call_fn=mock_call, key_fn=lambda _a: "dummy", fallbacks={})
    args = argparse.Namespace(provider="google", model="gemini-3-flash-preview", thinking="disabled", json="auto",
                              temperature=0.0, top_p=None, top_k=None, base_url=None, key_file=None, workers=1,
                              max_tokens=256)
    providers.resolve(args)
    t = time.monotonic()
    for i in range(5):
        body = providers.make_body(args, [{"role": "user", "content": f"hello {i}"}])
        gate.call(args, "dummy", body, job="card", stream_id="s1")
    took = time.monotonic() - t
    assert len(calls) == 5 and len(gate.records) == 5, (len(calls), len(gate.records))
    assert took < LIMIT, f"5 calls took {took:.1f}s (logging should back off after the first failure)"
    print(f"  [PASS] llm_gate keeps calling with Postgres down; logging backs off ({took:.1f}s for 5 calls)")


if __name__ == "__main__":
    test_registry_fallback()
    test_gate_logging_backoff()
    print("ALL PG-DOWN TESTS PASSED")
