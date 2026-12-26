"""Build shop-facing product summary row and clip rows for one detected product.

Shared between offline `pipeline/run_session.py` and online Spark job `stream/jobs/j3_product.py`.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for sub in ("llm", "pipeline", "highlight"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))
import card  # noqa: E402
import cham_clip  # noqa: E402
import chon_hl  # noqa: E402
import claim_source  # noqa: E402
import providers  # noqa: E402

VIEWER_COLS = ["người xem TB lúc bán món", "lúc bán món đông hơn % thời gian phiên",
               "người xem TB trong clip", "clip đông hơn % thời gian phiên"]
VIEWER_NOTE = ("Cách tính người xem: số người đang xem do TikTok gửi về trong lúc quay (RoomUserSeqEvent, khoảng 2–5 giây "
               "một lần), lấy mẫu mỗi 5 giây; 'người xem TB' = trung bình các mẫu trong khoảng đó (món bán nhiều đoạn thì "
               "trung bình theo thời lượng). 'Đông hơn X% thời gian phiên' = phân vị trong chính phiên này: X% số mốc 5 giây "
               "của cả phiên có ít người xem hơn (bằng nhau tính nửa); 50% là mức trung vị của phiên, không so được giữa các "
               "phiên khác nhau về số người tuyệt đối. Tính sau khi phiên kết thúc. Người xem thường tăng dần theo phiên "
               "(món bán cuối phiên dễ có số cao hơn) và phụ thuộc lượng TikTok đẩy người vào, nên chỉ để tham khảo: không "
               "dùng để chọn hay loại clip (đo trên nhãn 24/11: không giúp chọn clip).")
STATUS_VI = {"dat": "đạt", "tam": "tạm", "khong": "chưa đạt"}


def with_claim_sources(card_info: dict, lines: list[str], starts: list[float]) -> dict:
    """2/12: for each claim of the card, the host sentence that says it (llm/claim_source.py, word overlap, no LLM
    call). ok = False -> "not heard in the host's words": the page asks the shop to listen again; about half of these
    are true claims behind garbled ASR, so it is a flag, not "invented". t = second of the source sentence."""
    claims = [c for c in (card_info.get("claims") or []) if isinstance(c, str) and c.strip()]
    if not claims:
        return card_info
    out = []
    for src in claim_source.claim_sources(lines, claims):
        line = src.pop("line")
        src["t"] = round(float(starts[line]), 2) if line is not None and line < len(starts) else None
        out.append(src)
    return {**card_info, "claim_sources": out}


def with_quote_check(card_info: dict, lines: list[str], starts: list[float]) -> dict:
    """8/12: harness layer 2 at run time. Card prompt v7 makes the LLM copy the host sentence it took sale_price from
    (`sale_quote`); card.quote_line looks for that sentence in this product's host lines (no LLM call).
    sale_quote_ok: True = found (sale_quote_t = its second), False = not found or no quote although there is a price
    (the page flags the price "nghe lại"; the price is kept, since a missed match is more often paraphrase or garbled
    ASR than an invented price), None = nothing to check (no price, or a prompt older than v7 without sale_quote)."""
    if card_info.get("sale_price") is None or "sale_quote" not in card_info:
        return {**card_info, "sale_quote_ok": None, "sale_quote_t": None} if card_info else card_info
    i = card.quote_line(lines, card_info.get("sale_quote") or "")
    t = round(float(starts[i]), 2) if i is not None and i < len(starts) else None
    return {**card_info, "sale_quote_ok": i is not None, "sale_quote_t": t}


def check_card(card_info: dict, lines: list[str], starts: list[float]) -> dict:
    """Code-only checks on an LLM card (harness layers 2 and 3), shared by J3 and pipeline/run_session.py."""
    return with_quote_check(with_claim_sources(card_info, lines, starts), lines, starts)


def viewer_cells(vseries: list[tuple[float, int]] | None, vpct, spans: list[tuple[float, float]]) -> tuple[str, str]:
    if vpct is None or not vseries:
        return "", ""
    vals = [(t1 - t0, chon_hl.mean_viewers(vseries, t0, t1)) for t0, t1 in spans]
    vals = [(d, v) for d, v in vals if v is not None and d > 0]
    if not vals:
        return "", ""
    mean = sum(d * v for d, v in vals) / sum(d for d, _ in vals)
    return f"{mean:.0f}", f"{vpct(mean):.0%}"


def build_product(u: dict, k: int, segs: list[tuple[int, int]], probs: list[list[float]], cmts: list[float],
                  card_info: dict | None, judged: dict[str, dict] | None, w: dict,
                  viewers: list[tuple[float, int]] | None = None, *,
                  product_name: str = "", g3: bool = True, clips_mode: str = "judged",
                  hl_mode: str = "formula", hl_ctx: dict | None = None, vpct=None,
                  clip_row_offset: int = 0) -> dict:
    """Assemble summary row, clip rows, and post-processing jobs for product index `k` (0-based -> m01, m02...)."""
    utts = u["utts"]
    sid = u["stream_id"]
    ci = card_info or {}
    judged = judged or {}
    best = chon_hl.pick(utts, probs, cmts, segs, w)
    shown = []
    if clips_mode == "judged":
        cands = []
        for rank, (a_, b_) in enumerate(chon_hl.top_clips(utts, probs, cmts, segs, w, 99, 0.3), 1):
            sc = judged.get(f"m{k + 1:02d}__{a_}-{b_}") or {}
            seg = next(i for i, (s0, e0) in enumerate(segs) if s0 <= a_ <= e0)
            was = (a_, b_)
            if "points" in sc:  # clip_j5
                a_, b_, sc = cham_clip.trim_silence(sc, u, a_, b_)
            cands.append({"a": a_, "b": b_, "trimmed": (a_, b_) != was, "rank": rank, "lv": cham_clip.levels(sc) if sc else {},
                          "why": sc.get("why", ""), "scores": sc,
                          "seg": seg})
        shown = chon_hl.drop_repeats(chon_hl.shop_clips(cands), utts)
        if shown:
            top = (shown[0] if "points" in shown[0]["lv"] else  # clip_j5: đã xếp theo điểm
                   min(shown, key=lambda c: (-chon_hl.LEVEL_RANK[c["status"]], c["rank"])))
            best.update(a=top["a"], b=top["b"])

    wk = False if g3 else chon_hl.weak(best["f"])
    why = None
    if hl_mode != "formula" and hl_ctx:
        import llm_hl  # noqa: E402
        name = ci.get("name") or product_name
        prompt = (llm_hl.explain_prompt(u, segs, probs, best["a"], best["b"], name) if hl_mode == "explain"
                  else llm_hl.pick_prompt(u, segs, probs, name, hl_ctx["cm_text"]))
        try:
            data = providers.call(hl_ctx["la"], hl_ctx["hl_key"],
                                  providers.make_body(hl_ctx["la"], [{"role": "user", "content": prompt}]))
            ans = llm_hl.parse(data["choices"][0]["message"]["content"])
        except RuntimeError as ex:
            print(f"  highlight LLM error m{k + 1:02d}: {ex}", flush=True)
            ans = {}
        if hl_mode == "pick":
            best["a"], best["b"], _ = llm_hl.apply_pick(u, segs, ans, (best["a"], best["b"]))
        why = ans.get("reason") or ""

    if vpct is None and viewers and len(viewers) >= 10:
        vpct = chon_hl.session_pct(viewers)

    t_first = utts[segs[0][0]]["start"]
    clip_rows, post, clip_meta = [], [], []
    for c in shown:
        s0, e0 = segs[c["seg"]]
        cid = f"m{k + 1:02d}_{card.mmss(utts[c['a']]['start']).replace(':', '')}"
        t0, t1 = utts[c["a"]]["start"], utts[c["b"]]["end"]
        post.append({"id": cid, "stream_id": sid, "start": t0, "end": t1,
                     "row": clip_row_offset + len(clip_rows)})
        clip_rows.append({"món": f"m{k + 1:02d}",
                          "đoạn": f"lần {c['seg'] + 1} ({card.mmss(utts[s0]['start'])}–{card.mmss(utts[e0]['end'])})",
                          "mức": STATUS_VI[c["status"]],
                          **({"điểm": c["lv"].get("points", "")} if cham_clip.PROMPT_VERSION == "clip_j5" else {}),
                          "hạng công thức": c["rank"],
                          "giới thiệu": STATUS_VI.get(c["lv"].get("intro"), ""),
                          "chốt deal": STATUS_VI.get(c["lv"].get("deal"), ""),
                          "clip từ": card.mmss(t0), "clip đến": card.mmss(t1),
                          "giây": f"{t1 - t0:.0f}",
                          "nhận xét LLM": c["why"]})
        clip_meta.append({"clip_id": cid, "product": f"m{k + 1:02d}", "start": t0, "end": t1,
                          "seg_no": c["seg"] + 1, "rank": c["rank"], "status": c["status"],
                          "intro": c["lv"].get("intro") or "", "deal": c["lv"].get("deal") or "",
                          "scores": c.get("scores") or {}, "why": c["why"]})

    row = {"món": f"m{k + 1:02d}", "tên (tách món)": product_name,
           "tên": ci.get("name", ""), "brand": ci.get("brand", ""), "ngành": ci.get("category", ""),
           "giá bán": ci.get("sale_price") or "", "giá gốc": ci.get("list_price") or "",
           # 27/11 (thẻ v7): câu host báo giá (nguyên văn, kèm mốc) và mọi mức giá host nói, để shop kiểm lại
           "câu báo giá": ci.get("sale_quote") or "",
           # 8/12: câu báo giá có thật trong lời host không (with_quote_check); trống = không có giá để kiểm
           "câu báo giá có trong lời host": {True: "có", False: "không thấy, nghe lại"}.get(ci.get("sale_quote_ok"), ""),
           "ghi chú giá": ci.get("price_hint") or "",
           "các mức giá": "; ".join(f"{x.get('loai') or '?'} {x.get('gia') or '?'}: {x.get('cau') or ''}"
                                   for x in ci.get("prices") or []),
           "claims": "; ".join(ci.get("claims") or []),
           "công dụng cần nghe lại": "; ".join(c["claim"] for c in ci.get("claim_sources") or []
                                               if c and c.get("ok") is False),
           "bán từ": card.mmss(t_first),
           "các đoạn": ", ".join(f"{card.mmss(utts[s]['start'])}–{card.mmss(utts[e]['end'])}" for s, e in segs),
           "clip từ": card.mmss(utts[best["a"]]["start"]), "clip đến": card.mmss(utts[best["b"]]["end"]),
           "clip giây": [round(utts[best["a"]]["start"], 1), round(utts[best["b"]]["end"], 1)],
           **({"số clip đưa shop": len(shown),
               "clip đạt": sum(c["status"] == "dat" for c in shown),
               "clip tạm": sum(c["status"] == "tam" for c in shown)} if clips_mode == "judged" else {}),
           "weak_hl": int(wk),
           **dict(zip(VIEWER_COLS,
                      viewer_cells(viewers, vpct, [(utts[s]["start"], utts[e]["end"]) for s, e in segs])
                      + viewer_cells(viewers, vpct, [(utts[best["a"]]["start"], utts[best["b"]]["end"])]))),
           "lý do": why if why is not None else
           chon_hl.reason(utts, probs, cmts, u["text"], best["a"], best["b"], wk, ci or None)}
    if g3:
        row.pop("weak_hl", None)
    return {"row": row, "clips": clip_rows, "post": post, "clip_meta": clip_meta, "shown": shown, "best": best}
