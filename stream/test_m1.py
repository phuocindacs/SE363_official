"""Offline unit tests for Milestone M1 (replay ordering, counts, envelope, schema, topics).

Run:
    .venv/Scripts/python.exe stream/test_m1.py
"""
from __future__ import annotations

import asyncio
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
import common  # noqa: E402
import replay  # noqa: E402


def test_prettyskin_replay_parity() -> None:
    """Verify replay.py emits exact counts & monotonic t/seq for tt_prettyskin.vietnam_20261027_0922."""
    sid = "tt_prettyskin.vietnam_20261027_0922"
    raw_dir = common.RAW_DIR / sid
    if not (raw_dir / "sentences.json").exists():
        print("  [SKIP] prettyskin raw cache not present")
        return

    emitted_sid, events = replay.load_session_events(sid, common.RAW_DIR, text_mode="pw", speed=60.0)
    assert emitted_sid == sid

    captured: list[tuple[str, str, dict]] = []

    def sink(topic: str, key: str, value: dict) -> None:
        captured.append((topic, key, value))

    summary = asyncio.run(replay.replay_one(emitted_sid, events, 0.0, sink))
    counts = collections.Counter(t for t, _, _ in captured)

    # Check sentence count matches offline load_session (939 sentences in prettyskin_0922)
    sents = json.loads((raw_dir / "sentences.json").read_text(encoding="utf-8"))["utterances"]
    expected_sents = sum(1 for u in sents if (u.get("text") or "").strip())
    assert counts[common.TOPIC_SENTENCES] == expected_sents == 939, (
        f"Expected 939 sentences, got {counts[common.TOPIC_SENTENCES]}"
    )

    # Check comments / viewers / shop_events counts against files within window
    w0, w1 = float(sents[0]["start"]), float(sents[-1]["end"])
    for fname, topic in (("comments.jsonl", common.TOPIC_COMMENTS),
                         ("viewers.jsonl", common.TOPIC_VIEWERS),
                         ("shop_events.jsonl", common.TOPIC_SHOP_EVENTS)):
        lines = [json.loads(x) for x in (raw_dir / fname).read_text(encoding="utf-8").splitlines() if x.strip()]
        exp = sum(1 for r in lines if r.get("t") is not None and w0 <= float(r["t"]) <= w1)
        assert counts[topic] == exp, f"{topic}: got {counts[topic]} vs expected {exp}"

    assert counts[common.TOPIC_SESSIONS] == 2
    assert captured[0][0] == common.TOPIC_SESSIONS and captured[0][2]["event"] == "start"
    assert captured[-1][0] == common.TOPIC_SESSIONS and captured[-1][2]["event"] == "end"

    # Monotonic seq and non-decreasing t across the stream
    seqs = [m["seq"] for _, _, m in captured]
    ts = [m["t"] for _, _, m in captured]
    assert seqs == list(range(1, len(captured) + 1)), "seq must be strictly 1..N"
    assert all(ts[i] <= ts[i + 1] for i in range(len(ts) - 1)), "t must be non-decreasing"
    assert all(k == sid and m["stream_id"] == sid for _, k, m in captured)

    # Verify suffix mode for load testing
    suf_sid, suf_events = replay.load_session_events(sid, common.RAW_DIR, stream_suffix="__r02")
    assert suf_sid == f"{sid}__r02"
    assert suf_events[0][2]["stream_id"] == suf_sid

    print(f"  [PASS] M1 prettyskin replay parity ({summary['total']} msgs: {dict(counts)})")


def test_schema_and_topics() -> None:
    schema = (ROOT / "stream" / "sql" / "schema.sql").read_text(encoding="utf-8")
    for tbl in ("sessions", "sentences", "products", "cards", "clips", "room_stats", "llm_calls", "model_registry"):
        assert f"CREATE TABLE IF NOT EXISTS {tbl}" in schema, f"Missing table {tbl}"
    assert len(common.TOPICS) == 11  # 22/12: + live.alerts, live.words
    assert common.phase_labels_g3() == ["BAN", "GIA_CHOT", "KHAC"]
    print("  [PASS] M1 schema tables, topics, and phase labels")


if __name__ == "__main__":
    test_schema_and_topics()
    test_prettyskin_replay_parity()
    print("ALL M1 TESTS PASSED")
