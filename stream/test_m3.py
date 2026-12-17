"""Offline unit and parity tests for Milestone M3 (llm_gate circuit breaker + J2 prettyskin parity).

Run:
    .venv/Scripts/python.exe stream/test_m3.py
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
sys.path.insert(0, str(ROOT / "stream" / "jobs"))
import common  # noqa: E402
import j2_segment  # noqa: E402
import llm_gate  # noqa: E402

common.ensure_repo_paths()
import providers  # noqa: E402
import segment  # noqa: E402


def test_llm_gate_fallback_and_cache() -> None:
    """Verify circuit breaker trips after 3 consecutive errors and switches to fallback, plus disk cache."""
    calls = []

    def mock_call(args, _key, body):
        calls.append((args.provider, args.model))
        if args.provider == "google" and args.model == "gemini-3-flash-preview":
            raise RuntimeError("HTTP 503 overloaded")
        return {
            "choices": [{"message": {"content": '{"ok": true}'}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        }

    with tempfile.TemporaryDirectory() as td:
        gate = llm_gate.LLMGate(
            max_concurrent=4, fail_threshold=3, fail_window_s=120.0,
            cache_dir=Path(td), call_fn=mock_call, key_fn=lambda _a: "dummy",
            fallbacks={"segment": [("uit-qwen", "qwen3.8-27b")]},
        )
        args = argparse.Namespace(provider="google", model="gemini-3-flash-preview", thinking="disabled",
                                  json="auto", temperature=0.0, top_p=None, top_k=None,
                                  base_url=None, key_file=None, workers=1, max_tokens=1024)
        providers.resolve(args)
        body = providers.make_body(args, [{"role": "user", "content": "hello"}])

        # First 2 calls raise before tripping
        for _ in range(2):
            try:
                gate.call(args, "dummy", body, job="segment", stream_id="s1")
                assert False, "expected error"
            except RuntimeError:
                pass
        # 3rd call trips circuit and automatically falls back to uit-qwen
        res = gate.call(args, "dummy", body, job="segment", stream_id="s1")
        assert res["choices"][0]["message"]["content"] == '{"ok": true}'
        assert calls[-1] == ("uit-qwen", "qwen3.8-27b")

        # 4th call with same body hits disk cache (no new API call)
        n_before = len(calls)
        res2 = gate.call(args, "dummy", body, job="segment", stream_id="s1")
        assert len(calls) == n_before and res2 == res
        assert any(r["error"] and "circuit tripped" in r["error"] for r in gate.records)
    print("  [PASS] M3 llm_gate fallback circuit breaker + disk cache + call logging")


def test_gate_cost() -> None:
    """8/12: the gate logs the cost the provider reports (Kaggle proxy usage.cost, nanodollars) over its own table."""
    usage = {"prompt_tokens": 1000, "completion_tokens": 200,
             "cost": {"input_cost_nanodollars": 500_000, "output_cost_nanodollars": 600_000, "note": "x"}}
    assert llm_gate.reported_cost(usage) == 0.0011
    assert llm_gate.reported_cost({"prompt_tokens": 5}) is None and llm_gate.reported_cost({}) is None
    assert llm_gate.estimate_cost("google/gemini-3-flash-preview", 1_000_000, 0) == 0.5

    def mock_call(_args, _key, _body):
        return {"choices": [{"message": {"content": "{}"}}], "usage": usage}

    gate = llm_gate.LLMGate(call_fn=mock_call, key_fn=lambda _a: "dummy", fallbacks={})
    args = argparse.Namespace(provider="google", model="gemini-3-flash-preview", thinking="disabled",
                              json="auto", temperature=0.0, top_p=None, top_k=None,
                              base_url=None, key_file=None, workers=1, max_tokens=64)
    providers.resolve(args)
    gate.call(args, "dummy", providers.make_body(args, [{"role": "user", "content": "hi"}]), job="card")
    assert gate.records[-1]["cost_usd"] == 0.0011, gate.records[-1]
    print("  [PASS] M3 llm_gate logs the provider-reported cost (0.0011 USD), table only as fallback")


def test_j2_prettyskin_parity() -> None:
    """Replay prettyskin_0922 through J2 SegmentStreamState using cached tach_mon.json responses (0 API calls)."""
    sid = "tt_prettyskin.vietnam_20261027_0922"
    tach_path = (ROOT / "data" / "pipeline" /
                 "tt_prettyskin.vietnam_20261027_0922__0-7193_g3_seg-gemini-3-flash-preview" / "tach_mon.json")
    sent_path = common.RAW_DIR / sid / "sentences.json"
    if not tach_path.exists() or not sent_path.exists():
        print("  [SKIP] M3 prettyskin parity (missing tach_mon.json or raw cache)")
        return

    offline = json.loads(tach_path.read_text(encoding="utf-8"))
    chunk_by_span = {(c["chunk"][0], c["chunk"][1]): c["content"] for c in offline.get("chunk_calls", [])}
    split_by_span = {(c["run"][0], c["run"][1]): c["content"] for c in offline.get("calls", [])}
    sents = sorted(
        [u for u in json.loads(sent_path.read_text(encoding="utf-8"))["utterances"] if (u.get("text") or "").strip()],
        key=lambda u: u["start"],
    )

    def cached_call(_args, _key, body):
        user_msg = body["messages"][-1]["content"]
        # Match chunk or split header by first..last utt_id
        for (a_id, b_id), content in chunk_by_span.items():
            if f"({a_id}–{b_id}," in user_msg:
                return {"choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": 100, "completion_tokens": 50}}
        for (a_id, b_id), content in split_by_span.items():
            if f"({a_id}–{b_id}," in user_msg:
                return {"choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": 100, "completion_tokens": 50}}
        # Fallback: return empty labels (keeps current product)
        return {"choices": [{"message": {"content": '{"new_products": [], "labels": {}}'}}], "usage": {}}

    sa = argparse.Namespace(provider="google", model="gemini-3-flash-preview", thinking="disabled",
                            json="auto", temperature=0.0, top_p=None, top_k=None,
                            base_url=None, key_file=None, workers=1, max_tokens=32768,
                            chunk_seconds=300.0, split_seconds=240.0, min_run=30.0, run=0, method="v2c")
    providers.resolve(sa)

    st = j2_segment.SegmentStreamState(stream_id=sid, shop="prettyskin", chunk_seconds=300.0,
                                       split_seconds=240.0, min_run=30.0, method="v2c")
    all_events = []
    # Stream sentences in batches of 25
    for i in range(0, len(sents), 25):
        for u in sents[i : i + 25]:
            st.add_sentence(u)
        all_events.extend(st.step(sa, "dummy", [], call_fn=cached_call))
    st.mark_ended()
    all_events.extend(st.step(sa, "dummy", [], call_fn=cached_call))

    # Verify offline vs online sentence-level parity >= 95%
    u_off = {"utts": sents}
    off_lab = segment.pred_labels(u_off, offline["products"], 30)
    on_lab = st.seg_state.lab
    assert len(on_lab) == len(off_lab) == 939

    mp = segment.mapping(off_lab, on_lab)
    either = sum(a is not None or b is not None for a, b in zip(off_lab, on_lab))
    match = sum(a is not None and b is not None and mp.get(b) == a for a, b in zip(off_lab, on_lab))
    ratio = match / either if either else 1.0
    assert ratio >= 0.95, f"Online vs offline sentence parity {ratio:.3f} < 0.95"

    # Verify lifecycle invariant: every product has exactly 1 `open` and >= 1 `close`/`final`
    ev_by_prod = collections.defaultdict(list)
    for ev in all_events:
        ev_by_prod[ev["product"]].append(ev["event"])
    for pcode, evs in ev_by_prod.items():
        assert evs.count("open") == 1, f"{pcode}: expected 1 open, got {evs}"
        assert any(e in ("close", "final") for e in evs), f"{pcode}: missing close/final in {evs}"

    # Verify serialization roundtrip
    st2 = j2_segment.SegmentStreamState.from_json(st.to_json())
    assert st2.seg_state.lab == st.seg_state.lab

    print(f"  [PASS] M3 J2 prettyskin parity ({match}/{either} = {ratio:.1%} sentences match, "
          f"{len(ev_by_prod)} products, {len(all_events)} lifecycle events)")


if __name__ == "__main__":
    test_llm_gate_fallback_and_cache()
    test_gate_cost()
    test_j2_prettyskin_parity()
    print("ALL M3 TESTS PASSED")
