"""Tests for the clip_j4 judge (24/12): clip_j2 + one more question ("canh_thu", the host tries the product) + code that
keeps an off-topic sentence only when the phase model also puts it in group KHAC. Off by default.

A made-up room (no real host words) and LLM answers written in advance: 0 API calls, no Postgres.

    python stream/test_clip_j4.py      # last line must be OK
"""
from __future__ import annotations

import hashlib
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
import report_html  # noqa: E402

common.ensure_repo_paths()
import cham_clip as cc  # noqa: E402
import chon_hl  # noqa: E402

# sha256 of the two prompts as measured (clip_j2: 27/11, clip_j4: 23/12)
J2_SHA256 = "43bc882b51e39fdff35841b767d0763b3cb6b79f9433f225b39b82444ab75e0a"
J4_SHA256 = "3cd01c7e40724efd2c6e470f21cc4d6ff60d7062b1cd370fc433a33cc8946bdf"
SID = "tt_shopthu_20261224_0900"
TEXTS = ["giờ em lên kem dưỡng mã một nha", "kem dưỡng mã một cấp ẩm cả ngày", "em thoa lên tay cho mọi người xem nè",
         "chốt đơn kem dưỡng mã một đi cả nhà", "kem dưỡng mã một còn một trăm chín chín nghìn", "chào bạn mới vào nha",
         "da dầu dùng được luôn nha", "hôm nay trời mưa quá trời", "kem dưỡng mã một chốt nha cả nhà"]
UTTS = [{"utt_id": f"s{i + 1:04d}", "start": 5.0 * i, "end": 5.0 * i + 4.8} for i in range(len(TEXTS))]
BAN, CHOT, KHAC = [0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]
PROBS = [BAN, BAN, BAN, CHOT, CHOT, KHAC, BAN, KHAC, CHOT]
ANSWER = {"ten": "s0001", "ma": "", "cong_dung": [{"cau": "s0002", "y": "cấp ẩm"}, {"cau": "s0007", "y": "hợp da dầu"}],
          "khen_chung": False, "thu": "", "lac_de": ["s0004", {"cau": "s0006"}, "s0007", "s0009"], "mo_tron": True,
          "ket_tron": True, "gia": "s0005", "uu_dai": "", "keu_chot": "s0004", "gia_mo_ho": "", "why": "ổn",
          "canh_thu": ["s0003", "s9999"]}


def room() -> dict:
    return {"stream_id": SID, "unit": SID, "utts": UTTS, "text": {u["utt_id"]: t for u, t in zip(UTTS, TEXTS)}}


def test_prompts() -> None:
    sha = lambda s: hashlib.sha256(s.encode()).hexdigest()  # noqa: E731
    assert sha(cc.JUDGE2) == J2_SHA256 and sha(cc.JUDGE4) == J4_SHA256
    assert cc.PROMPT_VERSION == "clip_j2"
    extra = [x for x in cc.JUDGE4.splitlines() if x not in cc.JUDGE2.splitlines()]
    assert len(extra) == 2 and extra[0].startswith('- "canh_thu"')  # the question and the example answer, nothing else


def test_scores() -> None:
    chon_hl.use_groups("3")
    u, c = room(), {"a": 0, "b": 8, "name": "Kem dưỡng mã 1"}
    u["khac"] = cc.off_topic_ids(UTTS, PROBS)
    assert u["khac"] == {"s0006", "s0008"}
    assert cc.off_topic_ids(UTTS[:1], [[0.4, 0.2, 0.4]]) == {"s0001"}  # a tie counts as KHAC
    cc.PROMPT_VERSION = "clip_j2"
    old = cc.derive({k: v for k, v in ANSWER.items() if k != "canh_thu"}, u, c)
    assert old["c4"] == 0 and "canh_thu" not in old["evidence"]  # 4 sentences, 19.2 s off topic
    cc.PROMPT_VERSION = "clip_j4"
    new = cc.derive(ANSWER, u, c)
    assert new["evidence"]["lac_de"] == ["s0006"] and new["c4"] == 1  # 4.8 s: only the greeting is left
    assert new["evidence"]["canh_thu"] == ["s0003"]  # ids outside the clip are dropped
    assert {k: old[k] for k in ("c1", "c2", "c3", "c5")} == {k: new[k] for k in ("c1", "c2", "c3", "c5")}
    assert cc.derive({**ANSWER, "lac_de": "s0006", "canh_thu": None}, u, c)["evidence"]["canh_thu"] == []  # bad types
    cc.PROMPT_VERSION = "clip_j2"


def run_j3(prompt: str) -> tuple[dict, list[str]]:
    bodies = []

    def mock_call(_args, _key, body):
        text = body["messages"][-1]["content"]
        bodies.append(text)
        content = json.dumps(ANSWER, ensure_ascii=False) if "clip highlight" in text else "{}"
        return {"choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": 9, "completion_tokens": 9}}

    os.environ["LIVECLIP_ITEMIZE"] = "0"
    gate = llm_gate.LLMGate(call_fn=mock_call, key_fn=lambda _a: "dummy", fallbacks={})
    ctx = {"shop": "shopthu", "utts": UTTS, "text": room()["text"], "prod_labels": ["m01"] * 9, "comments_tv": [],
           "pb_probs": {f"{SID}/{u['utt_id']}": p for u, p in zip(UTTS, PROBS)}, "pin_times": [], "viewers": []}
    ev = {"stream_id": SID, "event": "final", "product": "m01", "version": 1, "name": "Kem dưỡng mã 1",
          "segments": [["s0001", "s0009"]]}
    llm = {"provider": "kaggle", "model": "google/gemini-3-flash-preview"}
    res = j3_product.process_product_event(ev, ctx, gate=gate, card_cfg={**llm, "prompt": "v7", "max_tokens": 100},
                                           clip_cfg={**llm, "prompt": prompt, "thinking": "minimal"})
    return res, [b for b in bodies if "clip highlight" in b]


def test_j3() -> None:
    (old, old_txt), (new, new_txt) = run_j3("clip_j2"), run_j3("clip_j4")
    assert old_txt and len(old_txt) == len(new_txt)  # no extra call
    assert all('"canh_thu"' in t for t in new_txt) and not any('"canh_thu"' in t for t in old_txt)
    a, b = old["clip_meta"][0], new["clip_meta"][0]
    assert (a["start"], a["end"]) == (b["start"], b["end"])
    assert len(b["scores"]["evidence"]["lac_de"]) < len(a["scores"]["evidence"]["lac_de"])
    assert b["scores"]["evidence"]["canh_thu"] == ["s0003"]


def test_config() -> None:
    key, var = ("prompt", "clip_judge"), "LIVECLIP_CLIP_PROMPT"
    row = common.DEFAULT_REGISTRY[key]
    keep = os.environ.pop(var, None)
    assert common._apply_env(*key, row)["params"]["prompt"] == "clip_j2"
    os.environ[var] = ""  # compose passes an empty value when docker/.env does not set it
    assert common._apply_env(*key, row)["params"]["prompt"] == "clip_j2"
    os.environ[var] = "clip_j4"
    assert common._apply_env(*key, row)["params"]["prompt"] == "clip_j4"
    os.environ.pop(var)
    if keep is not None:
        os.environ[var] = keep


def test_offline_cache() -> None:
    """judge_jobs (pipeline/run_session.py): same input = no call; a sentence changing phase = judged again."""
    calls, real = [], cc.providers.call
    cc.providers.call = lambda *_a, **_k: calls.append(1) or {"choices": [{"message": {"content": json.dumps(ANSWER)}}]}
    key, cc.providers.api_key = cc.providers.api_key, lambda _la: "dummy"
    la = types.SimpleNamespace(**vars(cc.llm_hl.llm_args("kaggle", cc.MODEL)))
    la.thinking, cc.PROMPT_VERSION, u = "minimal", "clip_j4", room()
    root = cc.ROOT
    try:
        with tempfile.TemporaryDirectory() as d:
            cc.ROOT = Path(d)
            job = [("m01__0-8", u, {"a": 0, "b": 8, "name": "Kem dưỡng mã 1"})]
            u["khac"] = {"s0006", "s0008"}
            first = cc.judge_jobs(job, la, Path(d) / "x")
            assert cc.judge_jobs(job, la, Path(d) / "x") == first and len(calls) == 1
            u["khac"] = {"s0004", "s0006", "s0007", "s0009"}
            assert cc.judge_jobs(job, la, Path(d) / "x")["m01__0-8"]["c4"] == 0 and len(calls) == 2
    finally:
        cc.providers.call, cc.providers.api_key, cc.PROMPT_VERSION, cc.ROOT = real, key, "clip_j2", root


def test_report() -> None:
    clip = {"product": "m01", "version": 1, "seg_no": 1, "rank": 1, "status": "dat", "start": 0.0, "end": 45.0, "why": "",
            "flags": [], "file": "", "export_error": "", "shop_choice": "", "viewers_avg": None}
    prod = {"product": "m01", "name": "Kem dưỡng mã 1", "seg_name": "", "brand": "", "category": "", "sale_price": None,
            "list_price": None, "sale_quote": "", "sale_quote_ok": None, "sale_quote_t": None, "price_hint": "",
            "claims": [], "claim_sources": [], "runs": [[0.0, 45.0]], "sold_s": 45.0, "first_t": 0.0,
            "viewers_avg": None, "prices": None}
    for tag in (True, False, None):  # None: a row read by older code
        page = report_html.render({"sid": SID, "session": {"channel": "shop", "source": "replay"}, "sentences": [],
                                   "products": [{**prod, "clips": [{**clip, "try_on": tag}]}], "comments": [],
                                   "viewers": [], "llm": []}, lambda _f: "", thumbs=False)
        assert ("có cảnh thử món" in page) == bool(tag)


if __name__ == "__main__":
    for t in (test_prompts, test_scores, test_j3, test_config, test_offline_cache, test_report):
        t()
        print(f"  [PASS] {t.__name__}")
    print("OK")
