"""Tests for clip_n2 and clip_j4x2 (24/12, off by default): two judging calls per clip; clip_n2 also cuts the clips where the
host starts and ends a point.

A made-up room (no real host words) and LLM answers written in advance: 0 API calls, no Postgres.

    python stream/test_clip_n2.py      # last line must be OK
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
sys.path.insert(0, str(ROOT / "stream" / "jobs"))
import common  # noqa: E402
import j3_product  # noqa: E402
import llm_gate  # noqa: E402

common.ensure_repo_paths()
import cham_clip as cc  # noqa: E402
import chon_hl as hl  # noqa: E402
import clip_n2 as n2  # noqa: E402

# sha256 of the prompts and weights as measured on 24/12; change one of them = measure again
MARK_SHA256 = "59ab57bef7677bad7b7c4317fcfd2d76dd6213d0182b5d964e6a35ba599e34f2"
SECOND_SHA256 = "4f5d1881541f52d8ef0d688152437c7a36d87ce096c8f2df5fe5fab303ab8f6e"
WEIGHTS_SHA256 = "ed2b8253411f964dc96e3762d8af723441871323055b72f8fa2d0df389cab065"
SID, N = "tt_shopthu_20261224_1900", 60  # 60 sentences of 5 seconds
UTTS = [{"utt_id": f"s{i + 1:04d}", "start": 5.0 * i, "end": 5.0 * i + 4.8} for i in range(N)]
TEXT = {x["utt_id"]: f"câu thử số {i + 1}" for i, x in enumerate(UTTS)}
BAN, CHOT, KHAC = [0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]
PROBS = [CHOT if i % 10 == 9 else KHAC if i % 10 == 5 else BAN for i in range(N)]
SEGS = [(0, N - 1)]
MARKS = {"mo": ["s0011", "s0031"], "ket": ["s0020", "s0040"], "ten": ["s0011", {"cau": "s0031"}], "lac": ["s0006"]}
FIRST = {"ten": "s0011", "ma": "", "cong_dung": [{"cau": "s0012", "y": "a"}, {"cau": "s0013", "y": "b"}], "thu": "",
         "khen_chung": False, "lac_de": ["s0012", "s0016"], "mo_tron": True, "ket_tron": True, "gia": "s0020",
         "uu_dai": "", "keu_chot": "s0020", "gia_mo_ho": "", "why": "ổn", "canh_thu": ["s0014"]}
SECOND = {"c1": 2, "c2": 2, "c3": 2, "c4": 2, "c5": 2, "mo": 2, "ket": 2, "mach": 2, "xem": 9, "lac": ["s0016"],
          "thu_mon": True, "dang": "dat"}
BAD = {"c1": 0, "c2": 0, "c3": 0, "c4": 0, "c5": 0, "mo": 0, "ket": 0, "mach": 0, "xem": 0, "lac": [], "thu_mon": False,
       "dang": "khong"}


def room() -> dict:
    return {"stream_id": SID, "unit": SID, "utts": UTTS, "text": TEXT}


def test_frozen() -> None:
    sha = lambda s: hashlib.sha256(s.encode()).hexdigest()  # noqa: E731
    assert sha(n2.MARK) == MARK_SHA256 and sha(n2.SECOND) == SECOND_SHA256
    assert sha(n2.WEIGHTS.read_text(encoding="utf-8")) == WEIGHTS_SHA256
    assert {k: len(v["coef"]) for k, v in n2.weights().items()} == {"cut": 26, "dat": 48, "khong": 48}


def test_cut() -> None:
    hl.use_groups("3")
    u, pr = room(), n2.hard(PROBS)
    mk = n2.marks({**MARKS, "mo": [*MARKS["mo"], "s9999"]}, u, SEGS)
    assert mk == {"mo": {10, 30}, "ket": {19, 39}, "ten": {10, 30}, "lac": {5}}  # unknown ids are dropped
    assert n2.marks({"mo": "s0011"}, u, SEGS)["mo"] == set()  # wrong type
    clips = n2.cut(u, pr, SEGS, mk, 4)
    assert {a for a, _ in clips[:2]} == {10, 30}, clips  # the two best clips open on the marked sentences
    assert {a for a, _ in n2.cut(u, pr, SEGS, n2.marks({}, u, SEGS), 4)[:2]} != {10, 30}  # and not without the marks
    assert len(clips) <= 4 and all(30 <= UTTS[b]["end"] - UTTS[a]["start"] <= 90 for a, b in clips)
    short = [(0, 2)]  # a segment under 30 seconds is one clip
    assert n2.cut(u, pr, short, n2.marks({}, u, short), 5) == [(0, 2)]
    text = n2.mark_prompt(u, [(5, 8), (20, 22)], "Món thử")
    assert "» 0s s0006" in text and "\n  -5s s0005" in text and "\n---\n" in text and '"Món thử"' in text


def test_merge() -> None:
    u, c, pr = room(), {"a": 10, "b": 19}, n2.hard(PROBS)
    good = n2.merge(FIRST, SECOND, u, c, pr)
    assert good["level"] == "dat" and good["evidence"]["canh_thu"] == ["s0014"]
    assert good["evidence"]["lac_de"] == ["s0016"]  # s0012 is BAN for the phase model
    assert n2.merge(FIRST, {**SECOND, "lac": []}, u, c, pr)["evidence"]["lac_de"] == []  # one call alone is not enough
    assert n2.merge(FIRST, {**SECOND, "thu_mon": False}, u, c, pr)["evidence"]["canh_thu"] == []
    empty = {"ten": "", "cong_dung": [], "mo_tron": False, "ket_tron": False, "lac_de": [], "gia": ""}
    assert n2.merge(empty, BAD, u, c, pr)["level"] == "khong"
    n2.merge(FIRST, {"c1": "x", "xem": None, "lac": "s0016"}, u, c, pr)  # odd types do not crash


def test_levels() -> None:
    """The level of clip_n2 is what the shop sees, whatever the five scores say; without it nothing changes."""
    for s in itertools.product(range(3), repeat=5):
        sc = dict(zip(cc.CRIT, s))
        for lv in ("dat", "tam", "khong"):
            assert hl.clip_status(cc.levels({**sc, "level": lv})) == lv
        assert cc.levels({**sc, "level": hl.clip_status(cc.levels(sc))}).keys() == cc.levels(sc).keys()


def test_failures() -> None:
    u, w = room(), hl.load_weights()
    old = hl.top_clips(UTTS, PROBS, [], SEGS, w, 99, 0.3)
    ask = lambda bad: lambda tag, _p: {} if tag.startswith(bad) else (  # noqa: E731
        MARKS if tag == "mark" else FIRST if tag.startswith("j4") else SECOND)
    run = lambda bad: n2.judge_product(u, SEGS, PROBS, [], w, "", ask(bad))  # noqa: E731
    clips, sc = run("nothing")
    assert len(clips) == len(old) and set(sc) == set(clips) and all("level" in x for x in sc.values())
    clips, sc = run("mark")
    assert clips == old and all("level" in x for x in sc.values())  # no marks: the formula's cuts
    clips, sc = run("second")
    assert set(sc) == set(clips) and not any("level" in x for x in sc.values())  # scores of clip_j4
    assert run("j4")[1] == {}


def test_two_calls_only() -> None:
    """clip_j4x2 = the formula's cuts, no marking call, the same level per clip as clip_n2 gives that clip."""
    u, w, tags = room(), hl.load_weights(), []

    def ask(tag: str, _p: str) -> dict:
        tags.append(tag)
        return FIRST if tag.startswith("j4") else SECOND
    clips, sc = n2.judge_product(u, SEGS, PROBS, [], w, "", ask, recut=False)
    assert clips == hl.top_clips(UTTS, PROBS, [], SEGS, w, 99, 0.3) and "mark" not in tags and len(tags) == 2 * len(clips)
    assert sc == {(a, b): n2.merge(FIRST, SECOND, u, {"a": a, "b": b}, n2.hard(PROBS)) for a, b in clips}


def run_j3(prompt: str) -> tuple[dict, dict]:
    count = {"mark": 0, "j4": 0, "second": 0, "j2": 0}

    def mock_call(_args, _key, body):
        t = body["messages"][-1]["content"]
        kind = ("mark" if t.startswith("Bạn giúp cắt clip") else "second" if t.startswith("Bạn chấm clip highlight")
                else "j4" if '"canh_thu"' in t else "j2" if "clip highlight" in t else "")
        if kind:
            count[kind] += 1
        ans = {"mark": MARKS, "j4": FIRST, "j2": FIRST, "second": SECOND}.get(kind, {})
        return {"choices": [{"message": {"content": json.dumps(ans, ensure_ascii=False)}}], "usage": {}}

    os.environ["LIVECLIP_ITEMIZE"] = "0"
    gate = llm_gate.LLMGate(call_fn=mock_call, key_fn=lambda _a: "dummy", fallbacks={})
    ctx = {"shop": "shopthu", "utts": UTTS, "text": TEXT, "prod_labels": ["m01"] * N, "comments_tv": [], "pin_times": [],
           "pb_probs": {f"{SID}/{x['utt_id']}": p for x, p in zip(UTTS, PROBS)}, "viewers": []}
    ev = {"stream_id": SID, "event": "final", "product": "m01", "version": 1, "name": "Món thử",
          "segments": [["s0001", f"s{N:04d}"]]}
    llm = {"provider": "kaggle", "model": "google/gemini-3-flash-preview"}
    res = j3_product.process_product_event(ev, ctx, gate=gate, card_cfg={**llm, "prompt": "v7", "max_tokens": 100},
                                           clip_cfg={**llm, "prompt": prompt, "thinking": "minimal"})
    return res, count


def test_j3() -> None:
    res, n = run_j3("clip_n2")
    clips = len(hl.top_clips(UTTS, PROBS, [], SEGS, hl.load_weights(), 99, 0.3))
    assert n == {"mark": 1, "j4": clips, "second": clips, "j2": 0}, n
    assert {50.0, 150.0} <= {c["start"] for c in res["clip_meta"]}  # the clips cut at the marks reach the shop
    assert all(c["status"] == c["scores"]["level"] for c in res["clip_meta"])
    json.dumps(res["clip_msgs"])  # goes to Kafka
    res, n = run_j3("clip_j4x2")
    assert n == {"mark": 0, "j4": clips, "second": clips, "j2": 0}, n
    assert all(c["status"] == c["scores"]["level"] for c in res["clip_meta"])
    _, n = run_j3("clip_j2")
    assert n == {"mark": 0, "j4": 0, "second": 0, "j2": clips}, n


def test_offline_cache() -> None:
    calls, real, key = [], cc.providers.call, cc.providers.api_key
    cc.providers.call = lambda *_a, **_k: calls.append(1) or {"choices": [{"message": {"content": '{"mo": []}'}}]}
    cc.providers.api_key = lambda _la: "dummy"
    try:
        with tempfile.TemporaryDirectory() as d:
            la = types.SimpleNamespace(**vars(cc.llm_hl.llm_args("kaggle", cc.MODEL)))
            la.thinking = "minimal"
            ask = n2.cached_ask(la, Path(d) / "x", "m01_")
            assert ask("mark", "một") == ask("mark", "một") == {"mo": []} and len(calls) == 1
            ask("mark", "hai")
            assert len(calls) == 2  # another prompt = called again
    finally:
        cc.providers.call, cc.providers.api_key = real, key


if __name__ == "__main__":
    for t in (test_frozen, test_cut, test_merge, test_levels, test_failures, test_two_calls_only, test_j3, test_offline_cache):
        t()
        print(f"  [PASS] {t.__name__}")
    print("OK")
