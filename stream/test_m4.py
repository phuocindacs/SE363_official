"""Offline parity tests for Milestone M4 (J3 LightGBM + card + judged clips + export_worker).

Replays all 15 products of prettyskin_0922 through J3 `process_product_event` using cached
offline cards and clip judge files (0 API calls) and checks clip parity against offline clips.csv.

Run:
    .venv/Scripts/python.exe stream/test_m4.py
"""
from __future__ import annotations

import collections
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
sys.path.insert(0, str(ROOT / "stream" / "jobs"))
import common  # noqa: E402
import export_worker  # noqa: E402
import j3_product  # noqa: E402
import llm_gate  # noqa: E402

common.ensure_repo_paths()
import card  # noqa: E402
import chon_hl  # noqa: E402
import segment  # noqa: E402
import stack  # noqa: E402


def test_j3_prettyskin_parity() -> None:
    sid = "tt_prettyskin.vietnam_20261027_0922"
    base = (ROOT / "data" / "pipeline" /
            "tt_prettyskin.vietnam_20261027_0922__0-7193_g3_seg-gemini-3-flash-preview")
    if not (base / "tach_mon.json").exists() or not (base / "clips.csv").exists():
        print("  [SKIP] M4 prettyskin offline cache not found")
        return

    # Load offline artifacts
    tach = json.loads((base / "tach_mon.json").read_text(encoding="utf-8"))
    sents = sorted(
        [u for u in json.loads((common.RAW_DIR / sid / "sentences.json").read_text(encoding="utf-8"))["utterances"]
         if (u.get("text") or "").strip()],
        key=lambda u: u["start"],
    )
    texts = {u["utt_id"]: u["text"].strip() for u in sents}
    pb_probs = stack.read_probs(ROOT / "data" / "phase_runs" / common.PHOBERT_RUN)
    for line in (base / "phobert.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            pb_probs[r["id"]] = r["probs"]
    cmts_tv, pin_times = stack.session_signals(sid)
    viewers = chon_hl.viewers_of(sid)

    lab_int = segment.pred_labels({"utts": sents}, tach["products"], 30)
    prod_codes = [f"m{v + 1:02d}" if v is not None else None for v in lab_int]

    # Build cached responses map for card + clip_judge (0 API calls)
    card_cache = {}
    for f in (base / "the").glob("m*.json"):
        rec = json.loads(f.read_text(encoding="utf-8"))
        card_cache[f.stem] = rec["content"]

    judge_dir = base / "clip_judge_clip_j2_think-minimal"
    judge_cache = {}
    for f in judge_dir.glob("m*.json"):
        rec = json.loads(f.read_text(encoding="utf-8"))
        judge_cache[f.stem] = rec["content"]

    # Map prompt text -> cached content for deterministic offline replay
    u_full = {"utts": sents, "text": texts, "stream_id": sid, "shop": "prettyskin"}
    clip_prompt_map = {}
    import cham_clip
    cham_clip.PROMPT_VERSION = "clip_j2"
    cham_clip.THINKING = "minimal"
    for cid, content in judge_cache.items():
        pcode, span = cid.split("__", 1)
        a_s, b_s = (int(x) for x in span.split("-"))
        k = int(pcode[1:]) - 1
        pname = tach["products"][k].get("name", "") if k < len(tach["products"]) else ""
        ptxt = cham_clip.clip_prompt(u_full, {"a": a_s, "b": b_s, "name": pname})
        clip_prompt_map[ptxt] = content

    # Track current product being processed so card mock returns matching cached card
    active = {"pcode": ""}

    def mock_call(_args, _key, body):
        user_msg = body["messages"][-1]["content"]
        if user_msg in clip_prompt_map:
            return {"choices": [{"message": {"content": clip_prompt_map[user_msg]}}],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 50}}
        if active["pcode"] in card_cache:
            return {"choices": [{"message": {"content": card_cache[active["pcode"]]}}],
                    "usage": {"prompt_tokens": 300, "completion_tokens": 80}}
        return {"choices": [{"message": {"content": "{}"}}], "usage": {}}

    gate = llm_gate.LLMGate(call_fn=mock_call, key_fn=lambda _a: "dummy", fallbacks={})
    lgb_model = stack.load_model()
    ctx = {
        "shop": "prettyskin", "utts": sents, "text": texts, "pb_probs": pb_probs,
        "prod_labels": prod_codes, "comments_tv": cmts_tv, "pin_times": pin_times, "viewers": viewers,
    }

    # Load offline clips.csv grouped by product
    off_clips = collections.defaultdict(list)
    with (base / "clips.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            off_clips[r["món"]].append((r["clip từ"], r["clip đến"], r["mức"]))

    keys = sorted({x for x in lab_int if x is not None})
    assert len(keys) == 15, f"Expected 15 products, got {len(keys)}"
    exact_match = 0
    total_clips = 0
    for k in keys:
        pcode = f"m{k + 1:02d}"
        active["pcode"] = pcode
        segs = chon_hl.runs_of(lab_int, k)
        ev = {
            "stream_id": sid, "event": "final", "product": pcode, "version": 1,
            "name": tach["products"][k].get("name", ""),
            "segments": [[sents[a]["utt_id"], sents[b]["utt_id"]] for a, b in segs],
        }
        res = j3_product.process_product_event(ev, ctx, lgb_model=lgb_model, gate=gate)
        got = [(r["clip từ"], r["clip đến"], r["mức"]) for r in res["clips"]]
        total_clips += len(got)
        if got == off_clips[pcode]:
            exact_match += 1

    assert exact_match >= 12, f"Expected >= 12/15 products matching offline clips.csv, got {exact_match}/15"

    # Also test export_worker path formatting
    out_p = export_worker.clip_output_path(sid, "m01", 2, "m01_0010")
    assert out_p.name == "m01_v2_m01_0010.mp4"
    print(f"  [PASS] M4 J3 prettyskin parity ({exact_match}/15 products exact match with offline clips.csv, "
          f"{total_clips} clips)")


if __name__ == "__main__":
    test_j3_prettyskin_parity()
    print("ALL M4 TESTS PASSED")
