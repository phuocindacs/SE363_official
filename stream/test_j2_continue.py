"""J2 when the host keeps selling one product for many chunks (live bigsizephungngogiare 08/12: one outfit for 17
minutes, the page showed the product for 5 minutes and the later sentences without a product).

Checks, without Kafka/Spark/LLM: every processed chunk marks the sentence assignment dirty, a product still open after
a chunk gets an "update" event with its grown segments, and first_t is the product's first sentence, not the chunk end.

Run: .venv/Scripts/python.exe stream/test_j2_continue.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
sys.path.insert(0, str(ROOT / "stream" / "jobs"))
import common  # noqa: E402

common.ensure_repo_paths()
import j2_segment  # noqa: E402
import providers  # noqa: E402


def fake_call(_args, _key, body):
    """Chunk 1 opens product 1, every later chunk keeps all its sentences on product 1."""
    msg = body["messages"][-1]["content"]
    ids = sorted({w.strip("[]():,") for w in msg.split() if w.strip("[]():,").startswith("s0")})
    new = [] if "s0001" not in ids else [{"id": 1, "name": "Bo do lua", "code": "1"}]
    content = json.dumps({"new_products": new, "labels": {i: 1 for i in ids}})
    return {"choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}


def main() -> None:
    sa = argparse.Namespace(provider="google", model="gemini-3-flash-preview", thinking="disabled",
                            json="auto", temperature=0.0, top_p=None, top_k=None,
                            base_url=None, key_file=None, workers=1, max_tokens=32768,
                            chunk_seconds=300.0, split_seconds=0.0, min_run=30.0, run=0, method="v2c")
    providers.resolve(sa)
    st = j2_segment.SegmentStreamState(stream_id="tt_test_continue", shop="", chunk_seconds=300.0,
                                       split_seconds=0.0, min_run=30.0, method="v2c")
    # one sentence every 20 s from 42 s to ~17 min
    sents = [{"utt_id": f"s{i + 1:04d}", "start": 42.0 + 20 * i, "end": 42.0 + 20 * i + 15, "text": f"cau {i}"}
             for i in range(50)]
    events, dirty_after_chunk = [], []
    for s in sents:
        st.add_sentence(s)
        before = st.processed_count
        ev = st.step(sa, "", [], call_fn=fake_call)
        events.extend(ev)
        if st.processed_count != before:
            dirty_after_chunk.append(st.assign_dirty)
            st.assign_dirty = False  # what process_stream does after writing the assignment

    kinds = [e["event"] for e in events]
    assert kinds[0] == "open", kinds
    assert "update" in kinds, kinds
    assert "close" not in kinds, kinds
    assert dirty_after_chunk and all(dirty_after_chunk), dirty_after_chunk
    print(f"  [PASS] chunks={len(dirty_after_chunk)} events={kinds}: every chunk writes the assignment, "
          "the open product gets updates")

    last_upd = [e for e in events if e["event"] == "update"][-1]
    covered_to = last_upd["segments"][-1][1]
    assigned = [a for a in st.sentence_product_assignments() if a[1] == "m01"]
    assert covered_to == assigned[-1][0], (covered_to, assigned[-1])
    assert len(assigned) == st.processed_count, (len(assigned), st.processed_count)
    print(f"  [PASS] m01 covers {len(assigned)} sentences up to {covered_to} (not only the first chunk)")

    assert events[0]["first_t"] == 42.0, events[0]["first_t"]
    assert events[0]["t"] > 300, events[0]["t"]
    print(f"  [PASS] first_t {events[0]['first_t']} = first sentence (event t {events[0]['t']} = chunk end)")
    print("OK")


if __name__ == "__main__":
    main()
