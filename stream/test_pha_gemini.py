"""Tests for the Gemini phase read (25/12): `model/doc_pha.py`, `model/stack_g3_gem.*`, job `phase_read` in J3.

A made-up room and LLM answers written in advance: 0 API calls, no Postgres.

    python stream/test_pha_gemini.py      # last line must be OK
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
sys.path.insert(0, str(ROOT / "stream" / "jobs"))
import common  # noqa: E402
import j3_product  # noqa: E402
import llm_gate  # noqa: E402
import report_html as R  # noqa: E402

common.ensure_repo_paths()
import doc_pha  # noqa: E402
import stack  # noqa: E402

# sha256 of the prompt measured on 25/12 (macro-F1 on the held-out test 0.815 -> 0.842)
P3_SHA256 = "d2a3487c58f37c39d857d8ae96d6f3bbf3dce1753b44ebae0cc5d93029910c2c"
SID = "tt_shopthu_20261225_0900"
N = 100
TEXTS = [["áo gió hai lớp chống nước nha cả nhà", "giá ba trăm chín chín nghìn thôi", "dạ chị lan hỏi size m còn không ạ",
          "bấm vào giỏ hàng chốt đơn cho em nha"][i % 4] + f" {i}" for i in range(N)]
UTTS = [{"utt_id": f"s{i + 1:04d}", "start": 6.0 * i, "end": 6.0 * i + 5.0} for i in range(N)]
LETTER = ["M", "G", "H", "C"]
CARD_CFG = {"provider": "kaggle", "model": "google/gemini-3-flash-preview", "prompt": "v7", "max_tokens": 32768}
CLIP_CFG = {"provider": "kaggle", "model": "google/gemini-3-flash-preview", "prompt": "clip_j2", "thinking": "minimal"}


def check(cond, msg):
    assert cond, msg


def ids_in(text):
    return re.findall(r"^(s\d{4}) \[", text, re.M)


def answer(text):
    return json.dumps({x: LETTER[(int(x[1:]) - 1) % 4] for x in ids_in(text)})


def reset():
    doc_pha._READ.clear()
    doc_pha._LOCKS.clear()


def test_prompt_and_parse():
    check(hashlib.sha256(doc_pha.SYSTEM.encode("utf-8")).hexdigest() == P3_SHA256, "prompt changed: measure it again")
    text = doc_pha.message(UTTS, TEXTS, 40, 80, "shopthu", "Hãng Thử")
    check(ids_in(text) == [f"s{i:04d}" for i in range(41, 81)], "the 40 sentences to label")
    check(TEXTS[35] in text and TEXTS[34] not in text and TEXTS[82] in text and TEXTS[83] not in text, "5 before, 3 after")
    ids = ["s0001", "s0002"]
    check(doc_pha.parse('```json\n{"s0001": "M", "s0002": "g"}\n```', ids) == {"s0001": "INTRO", "s0002": "PRICE_DEAL"}, "")
    for bad in ("", "không rõ", '{"s0001": "M"}', '{"s0001": "M", "s0002": "?"}', '{"s0001": "M", '):
        check(doc_pha.parse(bad, ids) == {}, f"unreadable answer accepted: {bad!r}")
    print("  [PASS] prompt is the measured one; message, answers and broken answers")


def test_features():
    fs = doc_pha.add_features([{"id": x} for x in "abcd"], {"a": "INTRO", "b": "CTA", "d": "QA"})
    check(set(fs[0]) == {"id", *doc_pha.FEATURES}, "columns")
    check(fs[0]["G_3_0"] == 1 and fs[0]["G_3_1_+1"] == 1 and math.isnan(fs[0]["G_3_0_-1"]), "group and neighbours")
    check(math.isnan(fs[2]["G_7_CTA"]) and fs[2]["G_3_2_+1"] == 1 and fs[1]["G_7_CTA"] == 1, "sentence not read is empty")
    booster, meta = stack.load_model(stack.GEM_MODEL)
    check(meta["features"][-len(doc_pha.FEATURES):] == doc_pha.FEATURES and booster.num_feature() == len(meta["features"]),
          "saved model expects the same columns")
    old = stack.load_model()[1]["features"]
    check(meta["features"][:len(old)] == old, "the usual columns come first, unchanged")
    print("  [PASS] features match model/stack_g3_gem.*")


def test_read_session():
    reset()
    asked = []

    def ask(text):
        asked.append(ids_in(text)[0])
        return answer(text)

    got = doc_pha.read_session(SID, UTTS[:60], TEXTS[:60], 59, "shopthu", "", ask)
    check(len(got) == 60 and sorted(asked) == ["s0001", "s0041"], (len(got), asked))
    asked.clear()
    doc_pha.read_session(SID, UTTS[:60], TEXTS[:60], 30, "shopthu", "", ask)
    check(asked == [], "a chunk read before is not asked again")
    got = doc_pha.read_session(SID, UTTS, TEXTS, 99, "shopthu", "", ask)
    check(len(got) == N and sorted(asked) == ["s0041", "s0081"], ("only the grown chunk and the new one", asked))
    asked.clear()

    def broken(text):
        asked.append(1)
        raise RuntimeError("proxy down")

    more = UTTS + [{"utt_id": "s0101", "start": 601.0, "end": 605.0}]
    got = doc_pha.read_session(SID, more, TEXTS + ["câu mới"], 100, "shopthu", "", broken)
    check(len(got) == N and asked, "a failed call keeps what was read before")
    reset()
    check(doc_pha.read_session(SID, UTTS, TEXTS, 99, "shopthu", "", broken) == {}, "nothing read, no crash")

    reset()
    asked.clear()
    lock = threading.Lock()

    def slow(text):
        with lock:
            asked.append(ids_in(text)[0])
        time.sleep(0.05)
        return answer(text)

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        out = list(pool.map(lambda _: doc_pha.read_session(SID, UTTS, TEXTS, 99, "shopthu", "", slow), range(4)))
    check(all(len(o) == N for o in out) and len(asked) == 3, f"4 products at once ask each chunk once: {asked}")
    for i in range(20):
        doc_pha.read_session(f"tt_phong{i}_20261225_0900", UTTS[:5], TEXTS[:5], 4, "x", "", ask)
    check(len(doc_pha._LOCKS) <= doc_pha.KEEP_SESSIONS + 1 and len({k[0] for k in doc_pha._READ}) <= 9, "old rooms forgotten")
    print("  [PASS] read_session: no repeated calls, growing chunk, failures, 4 products at once, memory")


def run_j3(flag, fail=False):
    reset()
    os.environ["LIVECLIP_PHASE_LLM"] = flag
    reads = []

    def mock_call(args, _key, body):
        if body["messages"][0]["content"] == doc_pha.SYSTEM:
            reads.append((args.provider, args.thinking))
            if fail:
                raise RuntimeError("proxy down")
            content = answer(body["messages"][-1]["content"])
        else:
            content = "{}"
        return {"choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": 100, "completion_tokens": 20}}

    gate = llm_gate.LLMGate(call_fn=mock_call, key_fn=lambda _a: "dummy", fallbacks={})
    # PhoBERT unsure everywhere, so what Gemini read decides
    probs = {f"{SID}/{u['utt_id']}": [0.34, 0.33, 0.33] for u in UTTS}
    ctx = {"shop": "shopthu", "utts": UTTS, "text": {u["utt_id"]: t for u, t in zip(UTTS, TEXTS)}, "pb_probs": probs,
           "prod_labels": ["m01"] * 50 + ["m02"] * 50, "comments_tv": [], "pin_times": [], "viewers": [], "prod_names": {}}
    ev = {"stream_id": SID, "event": "close", "product": "m01", "version": 1, "name": "Áo gió", "segments": [["s0001", "s0050"]]}
    res = j3_product.process_product_event(ev, ctx, lgb_model=stack.load_model(), gate=gate, card_cfg=CARD_CFG,
                                           clip_cfg=CLIP_CFG)
    return res, gate, reads


def test_j3():
    off, _, reads = run_j3("0")
    check(not reads and len(off["phase_updates"]) == N, "off: no call, phases of the usual model")
    on, gate, reads = run_j3("1")
    check(len(reads) == 2 and set(reads) == {("kaggle", "minimal")}, f"2 chunks up to the last sentence: {reads}")
    check(sum(r["job"] == "phase_read" for r in gate.records) == 2, "logged as phase_read")
    check(on["card"] == off["card"] and on["clips"] == off["clips"] and on["clip_msgs"] == off["clip_msgs"]
          or [{k: v for k, v in c.items() if k not in ("ts", "produced_at")} for c in on["clip_msgs"]]
          == [{k: v for k, v in c.items() if k not in ("ts", "produced_at")} for c in off["clip_msgs"]], "card and clips stay")
    now, before = on["phase_updates"], off["phase_updates"]
    group = {0: 0, 1: 1, 2: 2, 3: 1}  # what Gemini answers: M, G, H, C -> BAN, GIA_CHOT, KHAC, GIA_CHOT
    up = [now[u["utt_id"]][1][group[i % 4]] > before[u["utt_id"]][1][group[i % 4]] for i, u in enumerate(UTTS[:80])]
    check(sum(up) >= 76, f"the group Gemini read becomes more likely: {sum(up)}/80")
    check(all(now[u["utt_id"]] == before[u["utt_id"]] for u in UTTS[80:]),
          "sentences not read yet keep the usual phases")
    bad, _, reads = run_j3("1", fail=True)
    check(reads and bad["phase_updates"] == off["phase_updates"] and bad["clips"] == off["clips"], "call fails: as if off")
    os.environ.pop("LIVECLIP_PHASE_LLM", None)
    check(not j3_product.phase_llm_enabled(), "off by default")
    check(llm_gate.PRIORITY["phase_read"] >= llm_gate.PRIORITY["clip_judge"] and R.JOB_VN.get("phase_read"), "job known")
    print("  [PASS] J3: off by default; on changes phases only; failure keeps the usual phases")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    test_prompt_and_parse()
    test_features()
    test_read_session()
    test_j3()
    print("OK")
