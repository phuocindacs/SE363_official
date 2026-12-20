"""Offline unit tests for Milestones M6 (load_test sizing/bench) and M7 (live Kafka emitter + ASR worker).

Run:
    .venv/Scripts/python.exe stream/test_m6_m7.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
sys.path.insert(0, str(ROOT / "collect"))
import asr_worker  # noqa: E402
import collect_live  # noqa: E402
import load_test  # noqa: E402


def test_m6_load_sizing_and_markdown() -> None:
    sizing = load_test.estimate_100_rooms(phobert_sent_per_sec=2.6)
    assert sizing["rooms"] == 100
    assert sizing["estimated_cpu_nodes"] >= 1
    assert sizing["estimated_llm_cost_usd_per_hour_100_rooms"] == 35.0
    md = load_test.format_markdown(
        [{"copies": 1, "speed": 10.0, "messages": 1972, "replay_s": 12.3,
          "j1_lag_p50_s": 0.8, "j1_lag_p95_s": 1.9, "cpu_avg_pct": 42.0, "ram_peak_gb": 5.4, "llm_cost_usd": 0.71}],
        sizing,
    )
    assert "## Load Test Results (M6)" in md and "100 Concurrent Rooms" in md
    print(f"  [PASS] M6 sizing & markdown ({sizing['estimated_cpu_nodes']} CPU nodes for 100 rooms)")


def test_m7_streaming_vad_and_sentence_buffer() -> None:
    # Build synthetic audio: 0.5s silence -> 1.5s tone -> 0.8s silence -> 1.2s tone -> 0.6s silence
    sr = asr_worker.SR
    t1 = np.arange(int(1.5 * sr)) / sr
    t2 = np.arange(int(1.2 * sr)) / sr
    audio = np.concatenate([
        np.zeros(int(0.5 * sr), dtype=np.float32),
        (0.2 * np.sin(2 * np.pi * 440 * t1)).astype(np.float32),
        np.zeros(int(0.8 * sr), dtype=np.float32),
        (0.2 * np.sin(2 * np.pi * 660 * t2)).astype(np.float32),
        np.zeros(int(0.6 * sr), dtype=np.float32),
    ])
    vad = asr_worker.StreamingVAD(min_silence_s=0.5, min_speech_s=0.3)
    segs = vad.feed(audio) + vad.flush()
    assert len(segs) == 2, f"Expected 2 VAD segments, got {len(segs)}"
    assert 0.4 <= segs[0][0] <= 0.6 and 1.9 <= segs[0][1] <= 2.2
    assert 2.7 <= segs[1][0] <= 2.9 and 3.9 <= segs[1][1] <= 4.2

    # Test SentenceBuffer commit lag, pause cut, hallucination drop, and flush_all
    sb = asr_worker.SentenceBuffer(stream_id="tt_live_1", commit_lag_s=10.0, pause_cut_s=1.0)
    sb.add_vad_text(0.0, 4.0, "xin chao ca nha hom nay len ma so mot")
    # Hallucination: 15 words in 0.5s (30 w/s > 12 w/s) -> must be dropped
    sb.add_vad_text(5.0, 5.5, " ".join(["bia"] * 15))
    assert sb.commit(flush_all=False) == []  # tail is at 4.0s, not yet 10s past

    sb.add_vad_text(16.0, 20.0, "gia hom nay chi con mot tram chin chin nghin")
    emitted = sb.commit(flush_all=False)
    assert len(emitted) == 1
    assert emitted[0]["utt_id"] == "s0001" and emitted[0]["asr"] == "gipformer"
    assert emitted[0]["t"] == emitted[0]["end"]
    assert "bia" not in emitted[0]["text"]

    tail = sb.commit(flush_all=True)
    assert len(tail) == 1 and tail[0]["utt_id"] == "s0002"
    print("  [PASS] M7 StreamingVAD + SentenceBuffer (hallucination filter, 10s lag, flush)")


def test_sentence_buffer_punctuation() -> None:
    """Fake punctuation model: "nha" ends a sentence. No 1s pause anywhere, so without it the cut is every 18s."""
    words = ("mau bon dang len cho ca nha minh xem day nha mau tam con bay cai cuoi nha " * 10).split()
    seen: list[list[str]] = []

    def fake(ws: list[str]) -> list[str]:
        seen.append(list(ws))
        return ["." if w == "nha" and i + 1 < len(ws) and ws[i + 1] == "mau" else "" for i, w in enumerate(ws)]

    def run(punct) -> tuple[list[dict], asr_worker.SentenceBuffer]:
        sb = asr_worker.SentenceBuffer(stream_id="tt_p", punct=punct)
        out = []
        for k in range(0, len(words), 30):  # 30 words in 12s, like VAD segments of a host who never pauses
            sb.add_vad_text(k * 0.4, (k + 30) * 0.4, " ".join(words[k:k + 30]))
            out += sb.commit()
        return out + sb.commit(flush_all=True), sb

    old, _ = run(None)
    new, sb = run(fake)
    plain = lambda ms: " ".join(m["text"] for m in ms).replace(".", "").split()  # noqa: E731
    assert plain(old) == plain(new) == words, "no word lost or repeated"
    assert max(m["end"] - m["start"] for m in old) > 15 and max(m["end"] - m["start"] for m in new) < 8
    assert all(m["text"].startswith("mau") for m in new)
    assert [m["utt_id"] for m in new] == [f"s{i:04d}" for i in range(1, len(new) + 1)]
    assert all(a["end"] <= b["start"] + 1e-6 for a, b in zip(new, new[1:]))
    assert len(sb.ctx) == asr_worker.PUNCT_CTX and seen[-1][0] != "", "committed words stay as context"

    def broken(_ws):
        raise RuntimeError("no torch")

    fell, sb = run(broken)
    assert sb.punct is None and [m["text"] for m in fell] == [m["text"] for m in old]
    print("  [PASS] SentenceBuffer with punctuation (cut at marks, context, fallback)")


def test_punct_and_min_run_env() -> None:
    import os
    import common
    keep = {k: os.environ.pop(k, None) for k in ("LIVECLIP_PUNCT", "LIVECLIP_SEG_MIN_RUN")}
    cfg = common.DEFAULT_REGISTRY[("prompt", "segment")]
    try:
        assert not asr_worker.punct_enabled()
        assert common._apply_env("prompt", "segment", cfg)["params"]["min_run"] == 30.0
        os.environ.update(LIVECLIP_PUNCT="1", LIVECLIP_SEG_MIN_RUN="20")
        assert asr_worker.punct_enabled()
        assert float(common._apply_env("prompt", "segment", cfg)["params"]["min_run"]) == 20.0
        os.environ.update(LIVECLIP_PUNCT="0", LIVECLIP_SEG_MIN_RUN="")
        assert not asr_worker.punct_enabled()
        assert common._apply_env("prompt", "segment", cfg)["params"]["min_run"] == 30.0
    finally:
        for k, v in keep.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v
    print("  [PASS] LIVECLIP_PUNCT / LIVECLIP_SEG_MIN_RUN off by default")


def test_m7_collect_live_kafka_emitter() -> None:
    sent = []

    class DummyProducer:
        def send(self, topic, key=None, value=None):
            sent.append((topic, key, value))

        def flush(self):
            pass

        def close(self):
            pass

    em = collect_live.KafkaEmitter(bootstrap="localhost:9092", producer=DummyProducer())
    em.emit("live.comments", "tt_shop_1", 12.5, {"comment_id": "c00001", "text": "chot don"})
    em.emit("live.viewers", "tt_shop_1", 13.0, {"viewers": 120})
    # a segment ends (flush) and the live goes on in tt_shop_1_p2: its events must still reach Kafka
    em.flush()
    em.emit("live.sessions", "tt_shop_1_p2", 0.0, {"event": "start"})
    em.close()
    em.emit("live.comments", "tt_shop_1_p2", 5.0, {"text": "after close"})  # closed for good: dropped
    assert len(sent) == 3
    assert sent[0][0] == "live.comments" and sent[0][2]["seq"] == 1 and sent[0][2]["stream_id"] == "tt_shop_1"
    assert sent[1][0] == "live.viewers" and sent[1][2]["seq"] == 2
    assert sent[2][0] == "live.sessions" and sent[2][2]["stream_id"] == "tt_shop_1_p2" and sent[2][2]["seq"] == 1
    # Disabled emitter is a safe no-op
    noop = collect_live.KafkaEmitter(bootstrap="")
    noop.emit("live.comments", "tt_shop_1", 1.0, {"text": "x"})
    print("  [PASS] M7 collect_live.KafkaEmitter")


if __name__ == "__main__":
    test_m6_load_sizing_and_markdown()
    test_m7_streaming_vad_and_sentence_buffer()
    test_sentence_buffer_punctuation()
    test_punct_and_min_run_env()
    test_m7_collect_live_kafka_emitter()
    print("ALL M6-M7 TESTS PASSED")
