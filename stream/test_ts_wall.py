"""Offline tests for `ts_wall` (22/12): wall clock of an event in this run, used to measure end-to-end latency.

Run:
    .venv/Scripts/python.exe stream/test_ts_wall.py
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
sys.path.insert(0, str(ROOT / "stream" / "jobs"))
import common  # noqa: E402
import asr_worker  # noqa: E402
import j1_phase  # noqa: E402
import latency  # noqa: E402
import replay  # noqa: E402

OLD = 1_790_000_000.0  # wall clock of the recording day


def _replay(speed: float) -> list[dict]:
    events = [(t, common.TOPIC_COMMENTS, common.make_envelope("r", t, i + 1, {"text": "a", "ts_wall": OLD + t}))
              for i, t in enumerate((10.0, 12.0, 14.0))]
    got: list[dict] = []
    asyncio.run(replay.replay_one("r", events, speed, lambda _t, _k, m: got.append(m)))
    assert events[0][2]["ts_wall"] == OLD + 10.0, "loaded events must not be changed"
    return got


def test_replay_overwrites_recorded_clock() -> None:
    before = time.time()
    got = _replay(10.0)
    assert all(before - 0.01 <= m["ts_wall"] <= time.time() + 0.01 for m in got), got
    gap = got[2]["ts_wall"] - got[0]["ts_wall"]
    assert 0.35 <= gap < 2.0, f"4 s at x10 should take about 0.4 s, got {gap}"
    assert [m["ts_wall"] for m in _replay(0.0)] == [None] * 3
    print("  [PASS] replay writes the send time, None at speed 0")


def test_speech_wall() -> None:
    assert asr_worker.speech_wall(30.0, 1000.0, 1015.0, 0.0, 0.0) == 1030.0          # live: t0 + end
    assert asr_worker.speech_wall(130.0, 0.0, 5000.0, 120.0, 5.0) == 5002.0          # file from 120 s at x5
    assert asr_worker.speech_wall(30.0, 0.0, 5000.0, 0.0, 0.0) is None               # file at full speed
    print("  [PASS] speech_wall for live, paced file and full-speed file")


def test_phase_keeps_ts_wall() -> None:
    st = j1_phase.PhaseStreamState(stream_id="r")
    for i in range(2):
        st.add_sentence({"utt_id": f"s{i}", "start": i, "end": i + 1, "text": "câu", "ts_wall": 500.0 + i}, wall_now=600.0)
    old = json.loads(st.to_json())
    del old["buffer"][1]["ts_wall"]  # a sentence buffered by the previous version
    st = j1_phase.PhaseStreamState.from_json(json.dumps(old))
    out = st.step(lambda rows: [[1.0, 0.0, 0.0]] * len(rows), flush_all=True, wall_now=601.0)
    assert [m["ts_wall"] for m in out] == [500.0, None], out
    print("  [PASS] J1 carries ts_wall through its state, old checkpoints still load")


def test_collector_emitter() -> None:
    try:
        common.ensure_repo_paths()
        import collect_live
    except ImportError as ex:
        print(f"  [SKIP] collect_live: {ex}")
        return
    sent: list[dict] = []

    class Producer:
        def send(self, _topic, key=None, value=None):
            sent.append(value)

    em = collect_live.KafkaEmitter(bootstrap="x", producer=Producer())
    em.emit("live.comments", "r", 1.0, {"text": "a", "ts_wall": 123.0})
    em.emit("live.sessions", "r", 0.0, {"event": "start"})
    assert sent[0]["ts_wall"] == 123.0 and abs(sent[1]["ts_wall"] - time.time()) < 5
    print("  [PASS] collector keeps the row's ts_wall and stamps room events")


def test_latency_summary() -> None:
    assert latency.summarize([]) == {"n": 0, "p50": None, "p95": None, "max": None}
    assert latency.summarize([float(x) for x in range(100, 0, -1)]) == {"n": 100, "p50": 50.5, "p95": 96.0, "max": 100.0}
    print("  [PASS] latency summary")


if __name__ == "__main__":
    test_replay_overwrites_recorded_clock()
    test_speech_wall()
    test_phase_keeps_ts_wall()
    test_collector_emitter()
    test_latency_summary()
    print("ALL TS_WALL TESTS PASSED")
