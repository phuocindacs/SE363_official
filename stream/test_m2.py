"""Offline parity tests for Milestone M2 (J1 stateful ctx2 buffering + PhoBERT inference).

Run:
    .venv/Scripts/python.exe stream/test_m2.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
sys.path.insert(0, str(ROOT / "stream" / "jobs"))
import common  # noqa: E402
import j1_phase  # noqa: E402

common.ensure_repo_paths()
import phase  # noqa: E402


def test_j1_buffering_and_timeout() -> None:
    """Verify ctx2 buffering emits strictly when 2 next sentences exist, or on flush/end."""
    st = j1_phase.PhaseStreamState(stream_id="tt_synth_0", n_prev=2, n_next=2, n_cmt=0)
    calls = []

    def fake_predict(rows):
        calls.append([r["id"] for r in rows])
        return [[0.7, 0.2, 0.1] for _ in rows]

    # Add 4 sentences one by one
    emitted = []
    for i in range(4):
        st.add_sentence({"utt_id": f"s{i:04d}", "start": i * 5.0, "end": i * 5.0 + 4.0, "text": f"cau {i}"})
        emitted.extend(st.step(fake_predict))
    # With 4 sentences and n_next=2, exactly s0000 and s0001 should have been emitted
    assert [e["utt_id"] for e in emitted] == ["s0000", "s0001"]
    assert len(st.buffer) == 2

    # Timeout flush emits remaining s0002, s0003
    emitted.extend(st.step(fake_predict, flush_all=True))
    assert [e["utt_id"] for e in emitted] == ["s0000", "s0001", "s0002", "s0003"]
    assert len(st.buffer) == 0

    # Roundtrip state serialization
    raw = st.to_json()
    st2 = j1_phase.PhaseStreamState.from_json(raw)
    assert st2.history_texts == ["cau 2", "cau 3"]
    assert st2.seq_out == 4
    print("  [PASS] M2 J1 ctx2 buffering, timeout flush, and state serialization")


def test_j1_prettyskin_parity() -> None:
    """Verify streaming J1 state machine matches offline phobert.jsonl <= 1e-3 on prettyskin_0922."""
    runs = common.phobert_run_dirs()
    ref_file = (ROOT / "data" / "pipeline" /
                "tt_prettyskin.vietnam_20261027_0922__0-7193_g3_seg-gemini-3-flash-preview" / "phobert.jsonl")
    sid = "tt_prettyskin.vietnam_20261027_0922"
    sent_path = common.RAW_DIR / sid / "sentences.json"
    if not runs or not ref_file.exists() or not sent_path.exists():
        print("  [SKIP] M2 prettyskin parity (missing weights or cache)")
        return

    ref = {}
    for line in ref_file.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            ref[r["id"]] = r["probs"]

    sents = sorted(json.loads(sent_path.read_text(encoding="utf-8"))["utterances"], key=lambda u: u["start"])
    # Take a contiguous slice of 24 sentences containing ref ids (includes 2 context sentences before/after)
    first_idx = next(i for i, u in enumerate(sents) if f"{sid}/{u['utt_id']}" in ref)
    lo = max(0, first_idx - 2)
    hi = min(len(sents), first_idx + 22)
    subset = [u for u in sents[lo:hi] if (u.get("text") or "").strip()]

    models = phase.load_models(runs, device="cpu", threads=4)
    st = j1_phase.PhaseStreamState(stream_id=sid, n_prev=models.n_prev, n_next=models.n_next,
                                   n_cmt=models.n_cmt, labels=list(models.labels))
    emitted = []
    t0 = time.time()
    # Feed in micro-batches of 5 sentences to mimic Spark Structured Streaming batches
    for start_i in range(0, len(subset), 5):
        for u in subset[start_i : start_i + 5]:
            st.add_sentence({"utt_id": u["utt_id"], "start": u["start"], "end": u["end"], "text": u["text"]})
        emitted.extend(st.step(lambda rows: phase.predict_rows(models, rows, batch_size=32)))
    st.mark_ended()
    emitted.extend(st.step(lambda rows: phase.predict_rows(models, rows, batch_size=32), flush_all=True))

    assert len(emitted) == len(subset)
    # Compare inner sentences (exclude first 2 and last 2 boundary sentences of the slice)
    checked = 0
    max_diff = 0.0
    for e in emitted[2:-2]:
        uid = f"{sid}/{e['utt_id']}"
        if uid in ref:
            checked += 1
            diff = max(abs(a - b) for a, b in zip(e["probs"], ref[uid]))
            max_diff = max(max_diff, diff)
    assert checked >= 10, f"Expected >= 10 checked sentences, got {checked}"
    assert max_diff <= 1e-3, f"max_diff {max_diff} > 1e-3"
    print(f"  [PASS] M2 J1 prettyskin parity ({checked} sents, max_diff={max_diff:.6f}, {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    test_j1_buffering_and_timeout()
    test_j1_prettyskin_parity()
    print("ALL M2 TESTS PASSED")
