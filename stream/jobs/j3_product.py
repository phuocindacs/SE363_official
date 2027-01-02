"""Spark Structured Streaming Job J3: closed product -> LightGBM phase refinement, card, judged clips.

Reads `live.products` (`close`, `final`) from Kafka. For each `(stream_id, product, version)`:
  1. Loads sentences, PhoBERT probs, comments, shop_events, viewers from Postgres.
  2. Refines 3-group phase probabilities via LightGBM (`model/stack.py`, `model/stack_g3.*`)
     and updates `sentences.phase_final`.
  3. Extracts product card via `llm/card.py` through `llm_gate` (model/prompt from `model_registry`). At the end of the
     room the card made during the live is kept when the segment barely changed (`card_still_fits`).
     With `catalog` on for the room (26/12, default off, stream/features.py), looks for the product in the shop's own list
     (`llm/danh_muc.py`, job `catalog`) while the clips are judged: one call, a second one only to suggest names when the
     first finds nothing.
  4. Generates candidate 30-90s clips via `highlight/chon_hl.py` (`top_clips(..., 99, 0.3)`).
  5. Judges candidate clips via `highlight/cham_clip.py` (`clip_j2`, `thinking=minimal`) through `llm_gate`.
     With `itemize` on for the room (18/12, default off, stream/features.py), lists every item the host sold in the
     product's segment (`llm/khai_mon.py`, job `itemize`) alongside steps 3-5, so a product merged into another one still shows up.
  6. Selects shop clips via `chon_hl.shop_clips` and assembles results via `pipeline/product_result.build_product`.
  7. Persists `cards` and `clips` in Postgres, supersedes older versions, and emits `live.clips` to Kafka.

Run inside Spark container:
    spark-submit --packages org.apache.spark:spark-sql-kafka-0-10_2.13:3.5.4 /app/src/stream/jobs/j3_product.py
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "stream"))
import common  # noqa: E402
import features  # noqa: E402
import llm_gate  # noqa: E402
import shop_catalog  # noqa: E402

common.ensure_repo_paths()
import card  # noqa: E402
import cham_clip  # noqa: E402
import chon_hl  # noqa: E402
import danh_muc  # noqa: E402
import khai_mon  # noqa: E402
import llm_hl  # noqa: E402
import product_result  # noqa: E402
import providers  # noqa: E402
import doc_pha  # noqa: E402  (model/doc_pha.py)
import stack  # noqa: E402

# Process-wide singletons
_LGB_MODEL = None
_GEM_MODEL = None
_WEIGHTS = None
_GATE: llm_gate.LLMGate | None = None
_LAST_CARDS: dict[tuple[str, str], dict[str, Any]] = {}  # (stream_id, product) -> last LLM card made during the live

# Words of money, or numbers read one after another ("một tám tám" = 188k, "hai củ rưỡi"), as hosts say prices.
_NUM = "không|một|mốt|hai|ba|bốn|tư|năm|lăm|sáu|bảy|bẩy|tám|chín|mười|mươi|chục|linh|lẻ|rưỡi"
MONEY = re.compile(rf"\b(?:giá|giảm|sale|voucher|đồng|nghìn|ngàn|trăm|triệu)\b|\d{{2,}}|\d\s*k\b"
                   rf"|\b(?:{_NUM})[\s,.]+(?:{_NUM})\b|\b(?:{_NUM})\s+(?:củ|xị|ca|k|cành)\b", re.I)


def _ensure_g3() -> dict:
    global _WEIGHTS
    if not chon_hl.GROUP_MAP:
        chon_hl.use_groups("3")
    if _WEIGHTS is None:
        _WEIGHTS = chon_hl.load_weights()
    return _WEIGHTS


def get_lgb_model():
    global _LGB_MODEL
    if _LGB_MODEL is None:
        reg = common.get_active_model("lightgbm", "stack_g3")
        p = Path(reg.get("path") or "model/stack_g3.json")
        if not p.is_absolute():
            p = ROOT / p
        _LGB_MODEL = stack.load_model(p)
        print(f"[J3] Loaded LightGBM model from {p}", flush=True)
    return _LGB_MODEL


def phase_llm_enabled() -> bool:
    """25/12: Gemini also reads the phase of every sentence (model/doc_pha.py) with LIVECLIP_PHASE_LLM=1. Off by
    default: it adds about one small call per 40 sentences."""
    return os.environ.get("LIVECLIP_PHASE_LLM", "0").strip().lower() in ("1", "true", "yes", "on")


def get_gem_model():
    global _GEM_MODEL
    if _GEM_MODEL is None:
        _GEM_MODEL = stack.load_model(stack.GEM_MODEL)
        print(f"[J3] Loaded LightGBM model from {stack.GEM_MODEL}", flush=True)
    return _GEM_MODEL


def read_phase_llm(gate, cfg: dict[str, Any], sid: str, shop: str, utts: list[dict], texts: dict[str, str],
                   upto: int) -> dict[str, str]:
    """{utt_id: 7-class phase} read by Gemini for the session's sentences up to index `upto`. Same account as the card
    unless LIVECLIP_PHASE_LLM_PROVIDER is set."""
    la = doc_pha.llm_args(os.environ.get("LIVECLIP_PHASE_LLM_PROVIDER", "").strip() or cfg.get("provider") or "kaggle",
                          os.environ.get("LIVECLIP_PHASE_LLM_MODEL", "").strip() or "google/gemini-3-flash-preview")

    def ask(text: str) -> str:
        return doc_pha.answer_text(gate.call(la, None, doc_pha.body_for(la, text), job="phase_read", stream_id=sid))

    clean = [stack.phase.clean_text(texts.get(u["utt_id"], "")) for u in utts]
    return doc_pha.read_session(sid, utts, clean, upto, card.channel_of(sid), card.SHOP_BRAND.get(shop) or "", ask)


def get_gate(dsn: str | None = None, cache_dir: Path | None = None) -> llm_gate.LLMGate:
    global _GATE
    if _GATE is None:
        _GATE = llm_gate.LLMGate(max_concurrent=16, timeout_s=60, dsn=dsn, cache_dir=cache_dir)
    return _GATE


def _card_args(cfg: dict[str, Any]) -> argparse.Namespace:
    prov = cfg.get("provider") or "kaggle"
    model = cfg.get("model") or "google/gemini-3-flash-preview"
    ns = argparse.Namespace(
        provider=prov, model=model, thinking="default", json="auto",
        temperature=None, top_p=None, top_k=None, base_url=None, key_file=None,
        workers=4, max_tokens=int(cfg.get("max_tokens") or 32768),
    )
    providers.resolve(ns)
    return ns


def _clip_args(cfg: dict[str, Any]) -> argparse.Namespace:
    prov = cfg.get("provider") or "kaggle"
    model = cfg.get("model") or cham_clip.MODEL
    la = llm_hl.llm_args(prov, model, workers=4)
    la.thinking = cfg.get("thinking") or cham_clip.THINKING
    return la


def itemize_enabled(room: dict | None = None) -> bool:
    """18/12: the itemize pass (one more LLM call per product) runs only when the room asked for it (`room` =
    sessions.features) or, for a room that says nothing, with LIVECLIP_ITEMIZE=1. Off by default: it adds a call per product
    on the same Kaggle account as the card (first live room: 21/12)."""
    return features.on("itemize", room)


def _itemize_args(cfg: dict[str, Any]) -> argparse.Namespace:
    prov = cfg.get("provider") or "kaggle"
    model = cfg.get("model") or "google/gemini-3-flash-preview"
    la = llm_hl.llm_args(prov, model, workers=4)
    la.thinking = cfg.get("thinking") or khai_mon.THINKING
    la.max_tokens = int(cfg.get("max_tokens") or khai_mon.MAX_TOKENS)
    return la


def _itemize_result(fut, pool, utts, texts, mine, sid, pcode) -> list[dict]:
    """Wait for the itemize call started next to the card; any failure leaves the product with no items."""
    if fut is None:
        return []
    try:
        resp = fut.result()
        content = ((((resp or {}).get("choices") or [{}])[0].get("message")) or {}).get("content") or ""
        parsed = khai_mon.parse_items(content)
        if parsed is None:
            print(f"[J3] itemize: unreadable answer {sid} {pcode}", flush=True)
            return []
        return khai_mon.ground(parsed, utts, texts, mine)
    except Exception as ex:  # noqa: BLE001
        print(f"[J3] itemize error {sid} {pcode}: {ex}", flush=True)
        return []
    finally:
        pool.shutdown(wait=False)


def _match_catalog(gate, ca, card_info: dict[str, Any], lines: list[str], rows: list[dict], pinned: list[str],
                   sid: str) -> dict[str, Any]:
    """The card's product in the shop's list (danh_muc.match), asked on the card's account and model."""
    la = copy.copy(ca)
    la.thinking = danh_muc.THINKING

    def ask(messages: list[dict]) -> str:
        resp = gate.call(la, None, providers.make_body(la, messages), job="catalog", stream_id=sid)
        return ((((resp or {}).get("choices") or [{}])[0].get("message")) or {}).get("content") or ""
    return danh_muc.match(card_info, lines, rows, ask, pinned)


def _pin_times_from_events(shop_events: list[dict]) -> list[float]:
    """Compute pin change timestamps from raw shop_events (mirrors tien_ich.pin_changes_g)."""
    out, last = [], None
    for ev in sorted(shop_events, key=lambda r: float(r.get("t", 0.0))):
        pid = ev.get("pop_product_id")
        if pid is None:
            continue
        pid_s = str(pid)
        if pid_s != last:
            last = pid_s
            out.append(float(ev["t"]))
    return out


def refine_phase_lgb(lgb_model, utts: list[dict], texts: dict[str, str],
                     pb_probs: dict[str, list[float]], lab: list,
                     sid: str, comments_tv: list[tuple[float, str]],
                     pin_times: list[float], read: dict[str, str] | None = None
                     ) -> tuple[list[list[float]], dict[str, tuple[str, list[float]]]]:
    """Run LightGBM stacking over sentences that have PhoBERT probs, using in-memory signals. `read` (25/12): phases
    read by Gemini, needed by the model of get_gem_model(); only the sentences it has are returned as updated."""
    import numpy as np

    _ensure_g3()
    booster, meta = lgb_model
    phases = meta.get("phases") or common.phase_labels_g3()
    sg = stack.seg_info(utts, lab)
    rs, idx_with_pb = [], []
    for i, u in enumerate(utts):
        uid = f"{sid}/{u['utt_id']}"
        if uid in pb_probs:
            rs.append({
                "id": uid, "utt_id": u["utt_id"],
                "start": float(u["start"]), "end": float(u["end"]),
                "text": stack.phase.clean_text(texts.get(u["utt_id"], "")),
            })
            idx_with_pb.append(i)
    uniform = [1.0 / len(phases)] * len(phases)
    probs_out = [pb_probs.get(f"{sid}/{u['utt_id']}", uniform) for u in utts]
    updated: dict[str, tuple[str, list[float]]] = {}
    if rs:
        feats = stack.unit_features(rs, pb_probs, comments_tv, pin_times, sg)
        if read is not None:
            doc_pha.add_features(feats, {f"{sid}/{uid}": p for uid, p in read.items()})
        x = np.array([[f[c] for c in meta["features"]] for f in feats], dtype=float)
        preds = booster.predict(x).tolist()
        for i, r, pr in zip(idx_with_pb, rs, preds):
            if read is not None and r["utt_id"] not in read:
                continue
            probs_out[i] = pr
            lbl = phases[max(range(len(pr)), key=pr.__getitem__)]
            updated[r["utt_id"]] = (lbl, [round(float(v), 5) for v in pr])
    return probs_out, updated


def card_still_fits(old: dict[str, Any], uids: list[str], texts: dict[str, str], lines: list[str]) -> bool:
    """29/12: when a room ends, J2 merges runs shorter than min_run into the product next to them, so a product that
    already has a card gets a segment a few sentences longer or shorter, and the card was asked again for that (8 of 30
    card calls in one 30-minute room). Keep the card when at least 2/3 of the sentences are the same, no sentence added
    or taken out talks about money (the card also lists every price the host said, so one that left with its sentence
    must not stay), and the sentence its price was quoted from is still there."""
    a, b = set(old["uids"]), set(uids)
    if 3 * len(a & b) < 2 * len(a | b) or any(MONEY.search(texts.get(x, "")) for x in a ^ b):
        return False
    raw = old["raw"]
    return raw.get("sale_price") is None or card.quote_line(lines, raw.get("sale_quote") or "") is not None


def process_product_event(
    ev: dict[str, Any],
    ctx: dict[str, Any],
    *,
    lgb_model=None,
    gate: llm_gate.LLMGate | None = None,
    card_cfg: dict[str, Any] | None = None,
    clip_cfg: dict[str, Any] | None = None,
    itemize_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Process one `close` or `final` product event and return card, clips, phase updates, and Kafka messages.

    `ctx` carries session data loaded from Postgres (or fixtures in tests):
        utts:         list[{utt_id, start, end}] sorted by start
        text:         dict[utt_id -> str]
        pb_probs:     dict["<sid>/<utt_id>" -> [p0, p1, p2]]
        prod_labels:  list[str|None] per utt (current product code like "m01" or None)
        comments_tv:  list[(t, text)] sorted by t
        pin_times:    list[float] sorted by t
        viewers:      list[(t, viewers_int)] sorted by t
        shop:         str
        prod_names:   dict[product code -> name] (optional; the itemize pass lists the products sold before)
        catalog, pinned_ids, pin_spans: the shop's product list and what was pinned (optional, stream/shop_catalog.py)
        features:     what the room chose when it was opened (optional, stream/features.py)
    """
    w = _ensure_g3()
    sid = ev["stream_id"]
    pcode = ev["product"]
    version = int(ev.get("version") or 1)
    utts = ctx["utts"]
    texts = ctx["text"]
    uid_to_idx = {u["utt_id"]: i for i, u in enumerate(utts)}

    # Build contiguous sentence-index segments for this product
    segs: list[tuple[int, int]] = []
    for a_id, b_id in ev.get("segments") or []:
        if a_id in uid_to_idx and b_id in uid_to_idx and uid_to_idx[a_id] <= uid_to_idx[b_id]:
            segs.append((uid_to_idx[a_id], uid_to_idx[b_id]))
    if not segs:
        return {"stream_id": sid, "product": pcode, "version": version, "card": {}, "clips": [], "clip_msgs": [],
                "phase_updates": {}, "items": []}

    # Ensure current product's segments are reflected in `lab` for LightGBM feature F
    lab = list(ctx.get("prod_labels") or [None] * len(utts))
    for a_i, b_i in segs:
        for i in range(a_i, b_i + 1):
            lab[i] = pcode

    # Step 1: LightGBM phase refinement
    if lgb_model is not None:
        probs, phase_updates = refine_phase_lgb(
            lgb_model, utts, texts, ctx["pb_probs"], lab, sid,
            ctx.get("comments_tv") or [], ctx.get("pin_times") or [],
        )
    else:
        phases = common.phase_labels_g3()
        uniform = [1.0 / len(phases)] * len(phases)
        probs = [ctx["pb_probs"].get(f"{sid}/{u['utt_id']}", uniform) for u in utts]
        phase_updates = {}

    u = {
        "unit": f"{sid}__{int(utts[0]['start'])}-{int(utts[-1]['end'])}",
        "stream_id": sid,
        "shop": ctx.get("shop") or common.resolve_shop(sid),
        "utts": utts,
        "text": texts,
        "doc": {"window": [utts[0]["start"], utts[-1]["end"]], "products": []},
    }

    # Parse 0-based product index `k` from code like "m03" -> 2
    try:
        k_idx = max(0, int(pcode.lstrip("mM")) - 1)
    except ValueError:
        k_idx = 0

    # Step 2: Product card extraction via LLM
    c_cfg = card_cfg or common.get_active_model("prompt", "card")["params"]
    prompt_ver = c_cfg.get("prompt") or "v4"
    card.PROMPT_VERSION = prompt_ver
    card.SYSTEM = card.PROMPTS[prompt_ver]
    ca = _card_args(c_cfg)

    line_utts = [i for a_i, b_i in segs for i in range(a_i, b_i + 1)]
    prod_lines = [f"[{card.mmss(utts[i]['start'])}] {texts.get(utts[i]['utt_id'], '')}" for i in line_utts]
    item = {"key": pcode, "stream_id": sid, "unit": u["unit"], "side": "online",
            "shop": u["shop"], "lines": prod_lines}
    card_body = card.body_for(item, ca)

    # Step 2b (18/12): itemize the segment (prompt khai_v6), in its own thread while the card and clips run
    it_fut, it_pool, it_model = None, None, ""
    if gate is not None and itemize_enabled(ctx.get("features")):
        i_cfg = itemize_cfg or common.get_active_model("prompt", "itemize")["params"]
        ia = _itemize_args(i_cfg)
        it_model = ia.model
        it_lines = [khai_mon.line(utts[i]["utt_id"], utts[i]["start"], texts.get(utts[i]["utt_id"], ""))
                    for i in line_utts]
        prev = khai_mon.prev_names(lab, pcode, ctx.get("prod_names") or {}) if i_cfg.get("with_prev", True) else []
        it_body = providers.make_body(ia, khai_mon.messages(it_lines, prev, i_cfg.get("prompt") or
                                                            khai_mon.PROMPT_VERSION))
        it_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        it_fut = it_pool.submit(gate.call, ia, None, it_body, job="itemize", stream_id=sid)

    # Step 2c (25/12): Gemini reads the phase of the session's sentences up to this product's last one, meanwhile
    ph_fut, ph_pool = None, None
    if gate is not None and lgb_model is not None and phase_llm_enabled():
        ph_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        ph_fut = ph_pool.submit(read_phase_llm, gate, c_cfg, sid, u["shop"], utts, texts, max(b for _, b in segs))

    card_info: dict[str, Any] = {}
    made: dict[str, Any] = {}  # what _LAST_CARDS keeps of this card
    catalog: dict[str, Any] | None = None  # None = not asked yet
    line_ids = [utts[i]["utt_id"] for i in line_utts]
    old = _LAST_CARDS.pop((sid, pcode), None) if ev.get("event") == "final" else None
    if old and old["version"] == version and card_still_fits(old, line_ids, texts, prod_lines):
        card_info, catalog = copy.deepcopy(old["raw"]), old.get("catalog")
        print(f"[J3] kept the card of {sid} {pcode} v{version} at the end of the room", flush=True)
    elif gate is not None:
        try:
            resp = gate.call(ca, None, card_body, job="card", stream_id=sid)
            content = resp["choices"][0]["message"].get("content", "")
            parsed = card.parse_card(content)
            card_info = {} if "raw" in parsed else parsed
            if card_info and ev.get("event") != "final":
                made = {"version": version, "uids": line_ids, "raw": copy.deepcopy(card_info)}
                _LAST_CARDS[sid, pcode] = made
        except Exception as ex:  # noqa: BLE001
            print(f"[J3] card error {sid} {pcode}: {ex}", flush=True)

    # Step 2d (26/12, as its own question since 2/1): the product in the shop's list, while the clips are judged. The card
    # and the clip prompts never see the list, so they are the same with the switch on or off.
    cat_rows = ctx.get("catalog") or []
    cat_fut, cat_pool = None, None
    if gate is not None and cat_rows and card_info.get("name") and catalog is None:
        cat_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        cat_fut = cat_pool.submit(_match_catalog, gate, ca, copy.deepcopy(card_info), prod_lines, cat_rows,
                                  ctx.get("pinned_ids") or [], sid)

    # harness layers 2 and 3 (code only): price quote really in the host's words, a source sentence for each claim
    card_info = product_result.check_card(card_info, prod_lines, [utts[i]["start"] for i in line_utts])

    # Step 3: Candidate clips
    cmts_t = [t for t, _ in (ctx.get("comments_tv") or [])]
    cands = chon_hl.top_clips(utts, probs, cmts_t, segs, w, 99, 0.3)

    # Step 4: LLM clip judging (clip_j2, thinking=minimal; clip_j4 or clip_j5 when LIVECLIP_CLIP_PROMPT says so)
    j_cfg = clip_cfg or common.get_active_model("prompt", "clip_judge")["params"]
    cham_clip.PROMPT_VERSION = j_cfg.get("prompt") or "clip_j2"
    cham_clip.THINKING = j_cfg.get("thinking") or "minimal"
    if cham_clip.PROMPT_VERSION in cham_clip.PHASE_CHECKED:
        u["khac"] = cham_clip.off_topic_ids(utts, probs)
    la = cham_clip.steady(_clip_args(j_cfg))
    judge_name = ev.get("name") or card_info.get("name") or ""
    judged: dict[str, dict] = {}
    if gate is not None and cands:
        def _judge_one(pair: tuple[int, int]):
            a_, b_ = pair
            cid = f"m{k_idx + 1:02d}__{a_}-{b_}"
            prompt_txt = cham_clip.clip_prompt(u, {"a": a_, "b": b_, "name": judge_name})
            body = providers.make_body(la, [{"role": "user", "content": prompt_txt}], max_tokens=8192)
            resp = gate.call(la, None, body, job="clip_judge", stream_id=sid)
            content = ((((resp or {}).get("choices") or [{}])[0].get("message")) or {}).get("content") or ""
            ans = llm_hl.parse(content)
            sc = cham_clip.derive(ans, u, {"a": a_, "b": b_}) if "raw" not in ans else {}
            return cid, sc

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(cands))) as pool:
            for fut in concurrent.futures.as_completed([pool.submit(_judge_one, p) for p in cands]):
                try:
                    cid, sc = fut.result()
                    if sc:
                        judged[cid] = sc
                except Exception as ex:  # noqa: BLE001
                    print(f"[J3] clip judge error {sid} {pcode}: {ex}", flush=True)

    items = _itemize_result(it_fut, it_pool, utts, texts, line_utts, sid, pcode)
    if cat_fut is not None:
        try:
            catalog = made["catalog"] = cat_fut.result()
        except Exception as ex:  # noqa: BLE001
            print(f"[J3] catalog error {sid} {pcode}: {ex}", flush=True)
        finally:
            cat_pool.shutdown(wait=False)
    catalog = dict(catalog or {})
    if cat_rows and card_info.get("name"):  # what TikTok had pinned meanwhile: shown to the shop, never renames the card
        pin = danh_muc.pin_note(catalog, cat_rows, shop_catalog.pinned_during(
            ctx.get("pin_spans") or [], [(utts[a]["start"], utts[b]["end"]) for a, b in segs]))
        if pin:
            catalog = {"host_name": card_info["name"], **catalog, "pinned": pin}

    # 25/12: sentence phases also use what Gemini read. Clips keep the probs above: the clip formula was set on them and
    # did not get better with these phases (train + dev).
    if ph_fut is not None:
        try:
            _, better = refine_phase_lgb(get_gem_model(), utts, texts, ctx["pb_probs"], lab, sid,
                                         ctx.get("comments_tv") or [], ctx.get("pin_times") or [], ph_fut.result())
            phase_updates = {**phase_updates, **better}
        except Exception as ex:  # noqa: BLE001
            print(f"[J3] phase read error {sid} {pcode}: {ex}", flush=True)
        finally:
            ph_pool.shutdown(wait=False)

    # Step 5 & 6: Shop clip selection & build_product
    viewers = ctx.get("viewers") or []
    built = product_result.build_product(
        u, k_idx, segs, probs, cmts_t, card_info, judged, w, viewers,
        product_name=ev.get("name") or "", g3=True, clips_mode="judged", hl_mode="formula",
    )

    clip_msgs = []
    for seq_i, cm in enumerate(built["clip_meta"], 1):
        clip_msgs.append(common.make_envelope(sid, cm["end"], seq_i, {
            "product": pcode,
            "version": version,
            "clip_id": cm["clip_id"],
            "start": round(float(cm["start"]), 3),
            "end": round(float(cm["end"]), 3),
            "status": cm["status"],
            "rank": cm["rank"],
            "seg_no": cm["seg_no"],
            "intro": cm["intro"],
            "deal": cm["deal"],
            "scores": cm["scores"],
            "why": cm["why"],
        }))

    return {
        "stream_id": sid,
        "product": pcode,
        "version": version,
        "card": {**card_info, "name": catalog["name"]} if catalog.get("name") else card_info,
        "catalog": catalog,
        "card_model": ca.model,
        "row": built["row"],
        "clips": built["clips"],
        "clip_meta": built["clip_meta"],
        "clip_msgs": clip_msgs,
        "phase_updates": phase_updates,
        "items": items,
        "items_model": it_model,
    }


def wait_for_phase(conn, ev: dict[str, Any], timeout: float = 900.0, poll: float = 5.0) -> bool:
    """J1 (PhoBERT on CPU) can lag behind J2 when a session is replayed fast, so a product may close before its
    sentences have phase probs in Postgres. Wait until every sentence up to the product's last one has probs."""
    ends = [b for _, b in (ev.get("segments") or [])]
    if not ends:
        return True
    deadline = time.time() + timeout
    while True:
        with conn.cursor() as cur:
            cur.execute('SELECT MAX("end") FROM sentences WHERE stream_id = %s AND utt_id = ANY(%s)',
                        (ev["stream_id"], ends))
            last_end = cur.fetchone()[0]
            if last_end is not None:
                cur.execute('SELECT COUNT(*) FROM sentences WHERE stream_id = %s AND "end" <= %s AND probs IS NULL',
                            (ev["stream_id"], last_end))
                if cur.fetchone()[0] == 0:
                    return True
        conn.commit()
        if time.time() > deadline:
            print(f"[J3] timeout waiting for phase of {ev['stream_id']} {ev.get('product')}", flush=True)
            return False
        time.sleep(poll)


def load_session_ctx_pg(conn, sid: str) -> dict[str, Any]:
    """Load session sentences, PhoBERT probs, comments, pins, viewers from Postgres."""
    with conn.cursor() as cur:
        cur.execute("SELECT shop, features FROM sessions WHERE stream_id = %s", (sid,))
        row = cur.fetchone()
        shop = row[0] if row else common.resolve_shop(sid)
        room = row[1] if row else None  # steps chosen when the room was opened; None = docker/.env

        cur.execute(
            'SELECT utt_id, "start", "end", text, probs, product FROM sentences '
            'WHERE stream_id = %s ORDER BY "start" ASC',
            (sid,),
        )
        utts, texts, pb_probs, prod_labels = [], {}, {}, []
        for uid, s, e, txt, pr, pcode in cur.fetchall():
            utts.append({"utt_id": uid, "start": float(s), "end": float(e)})
            texts[uid] = txt or ""
            if pr:
                pb_probs[f"{sid}/{uid}"] = [float(x) for x in pr]
            prod_labels.append(pcode)

        # 18/12: names of the products of the room (latest version), for the itemize prompt
        cur.execute(
            "SELECT DISTINCT ON (product) product, name, status FROM products WHERE stream_id = %s "
            "ORDER BY product, version DESC",
            (sid,),
        )
        prod_names = {p: (n or "") for p, n, st in cur.fetchall() if st != "dropped"}

        cur.execute(
            "SELECT kind, t, payload FROM raw_events WHERE stream_id = %s ORDER BY t ASC",
            (sid,),
        )
        comments_tv, shop_events, viewers = [], [], []
        for kind, t, payload in cur.fetchall():
            d = payload if isinstance(payload, dict) else json.loads(payload)
            if kind == "comment":
                txt = (d.get("text") or "").strip()
                if txt:
                    comments_tv.append((float(t), txt))
            elif kind == "shop_event":
                shop_events.append(d)
            elif kind == "viewer" and d.get("viewers") is not None:
                viewers.append((float(t), int(d["viewers"])))

    return {
        "shop": shop,
        "utts": utts,
        "text": texts,
        "pb_probs": pb_probs,
        "prod_labels": prod_labels,
        "comments_tv": comments_tv,
        "pin_times": _pin_times_from_events(shop_events),
        "viewers": viewers,
        "prod_names": prod_names,
        "features": room,
        "catalog": shop_catalog.for_room(conn, sid, room),
        "pinned_ids": shop_catalog.pinned_ids(shop_events),
        "pin_spans": shop_catalog.pin_spans(shop_events),
    }


with_claim_sources = product_result.with_claim_sources  # 8/12: moved to pipeline/product_result.py (shared offline)


def persist_product_result_pg(conn, result: dict[str, Any]) -> None:
    """Upsert phase_final, card, and clips in Postgres for one processed product."""
    sid, pcode, version = result["stream_id"], result["product"], int(result["version"])
    ci = result.get("card") or {}
    common.ensure_schema_updates(conn)
    with conn.cursor() as cur:
        for uid, (lbl, pr) in (result.get("phase_updates") or {}).items():
            cur.execute(
                "UPDATE sentences SET phase_final = %s, probs_final = %s, updated_at = NOW() "
                "WHERE stream_id = %s AND utt_id = %s",
                (lbl, pr, sid, uid),
            )
        cur.execute(
            "INSERT INTO cards (stream_id, product, version, name, brand, category, sale_price, list_price, "
            "claims, claim_sources, price_hint, price_time, sale_quote, sale_quote_ok, sale_quote_t, prices, items, "
            "catalog, model) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s, %s, %s, %s, %s::jsonb, "
            "%s::jsonb, %s::jsonb, %s) "
            "ON CONFLICT (stream_id, product, version) DO UPDATE SET "
            "name=EXCLUDED.name, brand=EXCLUDED.brand, category=EXCLUDED.category, "
            "sale_price=EXCLUDED.sale_price, list_price=EXCLUDED.list_price, claims=EXCLUDED.claims, "
            "claim_sources=EXCLUDED.claim_sources, "
            "price_hint=EXCLUDED.price_hint, price_time=EXCLUDED.price_time, "
            "sale_quote=EXCLUDED.sale_quote, sale_quote_ok=EXCLUDED.sale_quote_ok, "
            "sale_quote_t=EXCLUDED.sale_quote_t, prices=EXCLUDED.prices, items=EXCLUDED.items, "
            "catalog=EXCLUDED.catalog, model=EXCLUDED.model",
            (sid, pcode, version, ci.get("name") or "", ci.get("brand") or "", ci.get("category") or "",
             ci.get("sale_price"), ci.get("list_price"), json.dumps(ci.get("claims") or [], ensure_ascii=False),
             json.dumps(ci.get("claim_sources") or [], ensure_ascii=False), ci.get("price_hint") or "",
             ci.get("price_time") or "", ci.get("sale_quote") or "", ci.get("sale_quote_ok"), ci.get("sale_quote_t"),
             json.dumps(ci.get("prices") or [], ensure_ascii=False),
             json.dumps(result.get("items") or [], ensure_ascii=False),
             json.dumps(result.get("catalog") or {}, ensure_ascii=False), result.get("card_model") or ""),
        )
        for cm in result.get("clip_msgs") or []:
            cur.execute(
                'INSERT INTO clips (stream_id, clip_id, version, product, "start", "end", seg_no, rank, '
                "status, intro, deal, scores, why) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s) "
                "ON CONFLICT (stream_id, clip_id, version) DO UPDATE SET "
                "status=EXCLUDED.status, intro=EXCLUDED.intro, deal=EXCLUDED.deal, "
                "scores=EXCLUDED.scores, why=EXCLUDED.why",
                (sid, cm["clip_id"], version, pcode, float(cm["start"]), float(cm["end"]),
                 int(cm["seg_no"]), int(cm["rank"]), cm["status"], cm.get("intro") or "",
                 cm.get("deal") or "", json.dumps(cm.get("scores") or {}, ensure_ascii=False),
                 cm.get("why") or ""),
            )


def product_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The close/final events of one micro-batch that need a card. An event is left out when a later event of the same
    product sits in the same batch: J2 has already replaced that version (or dropped the product), so its card and
    clips would never be shown."""
    last: dict[tuple[str, str], int] = {}
    for i, ev in enumerate(events):
        if ev.get("event") in ("close", "final", "dropped"):
            last[ev["stream_id"], ev["product"]] = i
    return [ev for i, ev in enumerate(events)
            if ev.get("event") in ("close", "final") and last[ev["stream_id"], ev["product"]] == i]


def run_products(events: list[dict[str, Any]], handle: Callable[[dict[str, Any]], int], workers: int) -> int:
    """Run handle(event) for up to `workers` products at once and return how many got a card. Each product mostly
    waits for the LLM, and the LLM gate still limits the calls in flight (cards before clips). An error is raised only
    after the other products are saved; Spark then replays the batch, and saving twice is harmless (upserts)."""
    if not events:
        return 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(workers, len(events)))) as pool:
        futs = [pool.submit(handle, ev) for ev in events]
    return sum(f.result() for f in futs)


def run_spark(args) -> None:
    """Start Spark Structured Streaming job J3."""
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F

    spark = (
        SparkSession.builder
        .appName("liveclip-j3-product")
        .master(args.master)
        .config("spark.sql.shuffle.partitions", str(args.partitions))
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    lgb_model = get_lgb_model()
    _ensure_g3()  # sets module-wide phase groups: do it before several products run at once
    cache_dir = (common.STREAM_DIR / "llm_cache") if args.cache else None
    gate = get_gate(args.pg_dsn, cache_dir=cache_dir)

    def handle_batch(batch_df, batch_id: int) -> None:
        rows = batch_df.collect()
        if not rows:
            return
        from kafka import KafkaProducer  # type: ignore
        prod = KafkaProducer(bootstrap_servers=args.bootstrap,
                             key_serializer=lambda k: k.encode("utf-8"),
                             value_serializer=common.encode_json)
        t0 = time.time()

        def handle(ev: dict[str, Any]) -> int:
            with common.get_pg_conn_retry(args.pg_dsn, label="J3") as conn:  # one connection per thread
                wait_for_phase(conn, ev)
                ctx = load_session_ctx_pg(conn, ev["stream_id"])
                if not ctx["utts"]:
                    return 0
                res = process_product_event(ev, ctx, lgb_model=lgb_model, gate=gate)
                persist_product_result_pg(conn, res)
            for cm in res["clip_msgs"]:
                prod.send(common.TOPIC_CLIPS, key=ev["stream_id"], value=cm)
            return 1

        try:
            events = []
            with common.get_pg_conn_retry(args.pg_dsn, label="J3") as conn:
                common.ensure_schema_updates(conn)  # before the threads: two ALTER TABLE at once can fail
                for r in rows:
                    ev = json.loads(r.value)
                    if r.topic != common.TOPIC_VIEWERS:
                        events.append(ev)
                        continue
                    with conn.cursor() as cur:
                        cur.execute(
                            "INSERT INTO raw_events (stream_id, kind, seq, t, payload) "
                            "VALUES (%s, 'viewer', %s, %s, %s::jsonb) ON CONFLICT DO NOTHING",
                            (ev["stream_id"], int(ev["seq"]), float(ev["t"]), r.value),
                        )
            todo = product_events(events)
            processed = run_products(todo, handle, args.workers)
            prod.flush()
        finally:
            prod.close()
        print(f"[J3] batch={batch_id} products_processed={processed} in {time.time() - t0:.1f}s", flush=True)

    raw_df = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", args.bootstrap)
        .option("subscribe", ",".join([common.TOPIC_PRODUCTS, common.TOPIC_VIEWERS]))
        .option("startingOffsets", args.starting_offsets)
        .option("failOnDataLoss", "false")
        .load()
        .select(
            F.col("key").cast("string").alias("stream_id"),
            F.col("topic").cast("string").alias("topic"),
            F.col("value").cast("string").alias("value"),
        )
    )

    ckpt = str(common.CHECKPOINTS_DIR / "j3_product")
    query = (
        raw_df.writeStream
        .foreachBatch(handle_batch)
        .option("checkpointLocation", ckpt)
        .trigger(processingTime=f"{args.trigger_seconds} seconds")
        .start()
    )
    print(f"[J3] Started product job (bootstrap={args.bootstrap}, checkpoint={ckpt})", flush=True)
    query.awaitTermination()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bootstrap", default=common.KAFKA_BOOTSTRAP)
    ap.add_argument("--pg-dsn", default=common.POSTGRES_DSN)
    ap.add_argument("--master", default="local[*]")
    ap.add_argument("--partitions", type=int, default=common.TOPIC_PARTITIONS)
    ap.add_argument("--trigger-seconds", type=int, default=10)
    ap.add_argument("--starting-offsets", default="latest", choices=["earliest", "latest"])
    ap.add_argument("--cache", action="store_true")
    ap.add_argument("--workers", type=int, default=4, help="products handled at the same time (1 = one by one)")
    args = ap.parse_args()
    run_spark(args)


if __name__ == "__main__":
    main()
