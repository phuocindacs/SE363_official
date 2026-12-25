"""One printable HTML report per room for the shop: everything of the room in a single self-contained file.

9/12 (Daniel): the room page's "Bản in" (report.html) was the nicest output but stayed on this machine, and the Drive
folder only had bang.md / bang.csv / clips.csv / llm_cost.txt side by side. This merges them into one file a shop can
open or print: room summary, product table, one section per product (card, price with the host's words and, since
17/12, every price the host said for it, claims with
their time, clips with an embedded still, level and reason), the viewers' comments grouped by the product on sale,
and the cost / pipeline numbers at the end. Stills are embedded (small JPEG, base64), so the file works on its own.

Clip links: next to the room page (`base_url`), relative to the output file (default), or the clips' own Drive links
(`--drive-clips gdrive:LiveClip/online/<room>/clips`, read with `rclone lsjson` after the DAG uploaded them).

Run:
    .venv/Scripts/python.exe stream/report_html.py --stream-id tt_roborockmaylausan_20261209_0036
    .venv/Scripts/python.exe stream/report_html.py --stream-id <room> --drive-clips gdrive:LiveClip/online/<room>/clips
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
import common  # noqa: E402

LEVEL_VN = {"dat": "Đạt", "tam": "Tạm", "khong": "Chưa đạt"}
CHOICE_VN = {"keep": "Giữ", "drop": "Bỏ"}
SOURCE_VN = {"live": "live thật", "replay": "phát lại", "file": "video có sẵn", "upload": "video tải lên"}
JOB_VN = {"segment": "Tách món", "card": "Thẻ món", "clip_judge": "Chấm clip", "itemize": "Khai món trong đoạn",
          "phase_read": "Đọc pha", "questions": "Đọc câu khách hỏi"}
# 17/12: card v7 also lists every price the host said for the product (`prices`: {gia, loai, cau}). The sale price is
# one pick among them, and the pick changes between LLM calls: on the held-out test (whole chain, 18 priced products,
# 5 calls) the labeled price was the sale price on 10-12 products but somewhere on the card (sale price or this list)
# on 13-14. The report lists them under the sale price, as what the host said, not as more final prices.
PRICE_KIND_VN = {"chot": "giá chốt", "goc": "giá gốc", "voucher": "sau voucher / tùy tài khoản",
                 "bac": "theo số lượng mua", "bien_the": "theo phiên bản", "uoc_chung": "ước chừng", "khac": "khác"}
# 18/12: with LIVECLIP_ITEMIZE=1, J3 lists every item the host sold in the product's segment (`cards.items`, prompt
# khai_v6: {ten, loai, ban, utt_id, t, trich, trich_ok}). Segmentation still merges two products into one now and then
# (held-out test: 5/71 labeled products with no predicted product of their own); the list names 4 of those 5 with a
# time inside the product's real span, so a merge shows up on the report instead of hiding in the card.
ITEM_KIND_VN = {"mon_chinh": "món chính", "mon_rieng": "món riêng", "bien_the": "biến thể", "combo": "combo",
                "qua_tang": "quà tặng", "khac": "khác"}
THUMB_W = 160


def tc(t: Any) -> str:
    if t is None or t == "":
        return ""
    t = int(round(float(t)))
    h, m, s = t // 3600, t % 3600 // 60, t % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def money(v: Any) -> str:
    try:
        return f"{int(float(v)):,}đ".replace(",", ".")
    except (TypeError, ValueError):
        return str(v or "")


def _rows(cur) -> list[dict]:
    cols = [d.name for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


def _json(v: Any) -> Any:
    return json.loads(v) if isinstance(v, str) else v


def points_line(p: dict) -> str:
    """clip_j5: the four parts of the clip's score in one line, and what it still needs to pass."""
    parts = [f"{m['ten']} {m['diem']}/{m['toi_da']} ({m['vi']})" for m in p.get("muc") or []]
    return "; ".join(parts) + (f". Để Đạt: {p['thieu']}" if p.get("thieu") else "")


def load(dsn: str | None, sid: str) -> dict:
    """Everything the report shows, read from Postgres in one connection."""
    with common.get_pg_conn(dsn) as conn, conn.cursor() as cur:
        cur.execute("SELECT * FROM sessions WHERE stream_id = %s", (sid,))
        sess = _rows(cur)
        if not sess:
            raise SystemExit(f"unknown room {sid}")
        cur.execute("""
            SELECT DISTINCT ON (p.product) p.product, p.version, p.name AS seg_name, p.status, p.opened_t, p.closed_t,
                   p.viewers_avg, p.viewers_pct, c.name, c.brand, c.category, c.sale_price, c.list_price, c.claims,
                   c.claim_sources, c.price_hint, c.sale_quote, c.sale_quote_ok, c.sale_quote_t, c.prices, c.items
            FROM products p
            LEFT JOIN cards c ON c.stream_id = p.stream_id AND c.product = p.product AND c.version = p.version
            WHERE p.stream_id = %s ORDER BY p.product, p.version DESC""", (sid,))
        prods = [p for p in _rows(cur) if p["status"] != "dropped"]
        cur.execute("""
            SELECT product, version, seg_no, rank, status, "start", "end", why, flags, lufs_before, file, export_error,
                   shop_choice, viewers_avg,
                   COALESCE(jsonb_array_length(scores->'evidence'->'canh_thu'), 0) > 0 AS try_on,
                   scores->'points' AS points
            FROM clips WHERE stream_id = %s
            ORDER BY product, (scores->'points'->>'tong')::numeric DESC NULLS LAST, seg_no,
                     CASE status WHEN 'dat' THEN 0 WHEN 'tam' THEN 1 ELSE 2 END, rank""", (sid,))
        clips = _rows(cur)
        cur.execute('SELECT utt_id, "start", "end", product FROM sentences WHERE stream_id = %s ORDER BY "start"',
                    (sid,))
        sents = _rows(cur)
        cur.execute("""SELECT t, payload FROM raw_events WHERE stream_id = %s AND kind IN ('comment', 'viewer')
                       ORDER BY t""", (sid,))
        events = _rows(cur)
        cur.execute("""SELECT job, COUNT(*) AS calls, COALESCE(SUM(cost_usd), 0) AS usd,
                              COUNT(*) FILTER (WHERE error IS NOT NULL AND error <> '') AS errors
                       FROM llm_calls WHERE stream_id = %s GROUP BY job ORDER BY job""", (sid,))
        llm = _rows(cur)
        cur.execute("SELECT to_regclass('viewer_questions')")  # no table until the switch was on once
        asked = {}
        if cur.fetchone()[0]:
            cur.execute("SELECT data FROM viewer_questions WHERE stream_id = %s AND status = 'done'", (sid,))
            row = cur.fetchone()
            asked = _json(row[0]) if row else {}
    comments, viewers = [], []
    for e in events:
        d = _json(e["payload"]) or {}
        if "viewers" in d:
            if d.get("viewers") is not None:
                viewers.append((float(e["t"]), int(d["viewers"])))
        elif d.get("text"):
            comments.append({"t": float(e["t"]), "text": d["text"]})
    by = {}
    for c in clips:
        by.setdefault((c["product"], c["version"]), []).append(c)
    for p in prods:
        p["clips"] = by.get((p["product"], p["version"]), [])
        mine = [s for s in sents if s["product"] == p["product"]]
        p["first_t"] = mine[0]["start"] if mine else p["opened_t"]
        p["last_t"] = mine[-1]["end"] if mine else p["closed_t"]
        # the times the host sold it: runs of consecutive sentences on this product (a product the host came back to
        # three times is three runs, not one span from its first to its last sentence)
        runs, cur_run = [], None
        for x in sents:
            if x["product"] == p["product"]:
                cur_run = cur_run or [float(x["start"]), float(x["end"])]
                cur_run[1] = float(x["end"])
            elif cur_run:
                runs.append(cur_run)
                cur_run = None
        if cur_run:
            runs.append(cur_run)
        p["runs"] = runs
        p["sold_s"] = sum(b - a for a, b in runs)
    prods.sort(key=lambda p: (p["first_t"] if p["first_t"] is not None else 1e12, p["product"]))
    # comment -> the product of the last sentence that started before it (what the host was selling then)
    starts = [(float(s["start"]), s["product"]) for s in sents]
    j = 0
    for c in comments:
        while j + 1 < len(starts) and starts[j + 1][0] <= c["t"]:
            j += 1
        c["product"] = starts[j][1] if starts and starts[j][0] <= c["t"] else None
    return {"sid": sid, "session": sess[0], "products": prods, "sentences": sents, "comments": comments,
            "viewers": viewers, "llm": llm, "asked": asked}


def thumb_data_uri(mp4_rel: str) -> str:
    """The clip's still (export_worker writes <clip>.jpg next to the mp4), shrunk and embedded."""
    if not mp4_rel:  # clip not cut (export error): Path("").with_suffix raised and the whole report failed (12/12)
        return ""
    jpg = common.DATA_DIR / Path(mp4_rel.replace("\\", "/")).with_suffix(".jpg")
    if not jpg.exists():
        return ""
    try:
        from PIL import Image
        im = Image.open(jpg)
        im.thumbnail((THUMB_W, THUMB_W * 2))
        buf = io.BytesIO()
        im.convert("RGB").save(buf, "JPEG", quality=72)
        data = buf.getvalue()
    except Exception:  # noqa: BLE001  (no Pillow or a broken still: embed the file as it is)
        data = jpg.read_bytes()
    return "data:image/jpeg;base64," + base64.b64encode(data).decode()


def drive_links(remote: str) -> dict[str, str]:
    """file name -> Drive link of every clip already copied to `remote` (rclone lsjson gives the file IDs)."""
    out = subprocess.run(["rclone", "lsjson", remote, "--files-only"], capture_output=True, text=True, check=True)
    return {f["Name"]: f"https://drive.google.com/file/d/{f['ID']}/view" for f in json.loads(out.stdout or "[]")
            if f.get("ID")}


def relative_link(out_file: Path) -> Callable[[str], str]:
    out_dir = out_file.resolve().parent
    # in the containers the repo's data/ is mounted twice (/app/src/data and /app/data): link inside the same one
    repo_data = (ROOT / "data").resolve()
    base = repo_data if out_dir.is_relative_to(repo_data) else common.DATA_DIR.resolve()

    def link(mp4_rel: str) -> str:
        if not mp4_rel:
            return ""
        return Path(os.path.relpath(base / mp4_rel, out_dir)).as_posix()
    return link


def mins(sec: float) -> str:
    sec = float(sec or 0)
    return f"{sec / 60:.0f} phút" if sec >= 90 else f"{sec:.0f} giây"


def strip_t(q: str) -> str:
    """card v7 quotes start with the line's own time stamp ("[1:56:00] giá em..."); the report prints the time itself."""
    return re.sub(r"^\s*\[\d+(:\d+)+\]\s*", "", q or "")


def _amount(v: Any) -> int | None:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def price_levels(p: dict) -> list[dict]:
    """The card's `prices` worth listing: well-formed and without repeats; none when they add nothing to the sale
    price (no list, or a single level that is the sale price itself)."""
    out, seen = [], set()
    for x in _json(p.get("prices")) or []:
        if not isinstance(x, dict) or (_amount(x.get("gia")) is None and not (x.get("cau") or "").strip()):
            continue
        key = (_amount(x.get("gia")), x.get("loai"), strip_t(x.get("cau") or "").strip())
        if key not in seen:
            seen.add(key)
            out.append(x)
    if len(out) == 1 and p.get("sale_price") and _amount(out[0].get("gia")) == _amount(p["sale_price"]):
        return []
    return out


def price_levels_html(levels: list[dict], has_sale: bool = True) -> str:
    """'Các mức giá host nói': one line per level, its time, amount, kind and the host's words."""
    e = html.escape
    items = []
    for x in levels:
        q = x.get("cau") or ""
        m = re.match(r"^\s*\[(\d+(?::\d+)+)\]", q)
        amount = _amount(x.get("gia"))
        kind = PRICE_KIND_VN.get(x.get("loai") or "", x.get("loai") or "")
        items.append("<li>" + (f"<span class='t'>{e(m.group(1))}</span> " if m else "")
                     + (f"<b>{e(money(amount))}</b>" if amount is not None else "<span class='mute'>không rõ số</span>")
                     + (f" <span class='kind'>{e(kind)}</span>" if kind else "")
                     + (f" <span class='quote'>“{e(strip_t(q))}”</span>" if strip_t(q).strip() else "") + "</li>")
    note = "để đối chiếu; giá bán ở trên là giá hệ thống chọn" if has_sale else "để đối chiếu"
    return (f"<div class='levels'><p class='lvh'>Các mức giá host nói <span class='mute'>({note})</span></p>"
            f"<ul>{''.join(items)}</ul></div>")


def segment_items(p: dict) -> list[dict]:
    """The card's `items` worth listing, in the order the host started them: none unless there are at least two or
    one of them is a separate product (a lone main item says nothing the card does not)."""
    out, seen = [], set()
    for x in _json(p.get("items")) or []:
        if not isinstance(x, dict) or not str(x.get("ten") or "").strip():
            continue
        key = (str(x["ten"]).strip().lower(), x.get("loai"))
        if key not in seen:
            seen.add(key)
            out.append(x)
    if not (len(out) >= 2 or any(x.get("loai") == "mon_rieng" for x in out)):
        return []
    return sorted(out, key=lambda x: (x.get("t") is None, float(x.get("t") or 0)))


def segment_items_html(items: list[dict]) -> str:
    """'Đoạn này host còn bán / nhắc': one line per item, its time, name, kind and the host's words."""
    e = html.escape
    rows = []
    for x in items:
        kind = ITEM_KIND_VN.get(x.get("loai") or "", x.get("loai") or "")
        q = str(x.get("trich") or "").strip()
        rows.append("<li>" + (f"<span class='t'>{tc(x['t'])}</span> " if x.get("t") is not None else "")
                    + f"<b>{e(str(x['ten']).strip())}</b>"
                    + (f" <span class='kind'>{e(kind)}</span>" if kind else "")
                    + (f" <span class='quote'>“{e(q)}”</span>" if q else "")
                    + (" <span class='flag'>nghe lại</span>" if x.get("trich_ok") is False else "") + "</li>")
    return ("<div class='items'><h3>Đoạn này host còn bán / nhắc</h3>"
            "<p class='small mute'>LLM đọc lại lời host trong đoạn của món; món riêng ở đây có thể là món hệ thống đã "
            f"gộp vào món này.</p><ul>{''.join(rows)}</ul></div>")


ASKED_ROWS, ASKED_TIMES = 8, 6


def asked_html(q: dict) -> str:
    """26/12: what viewers asked, same questions grouped, the ones the host missed most first."""
    groups = [g for g in (q or {}).get("groups") or [] if g["missed"] or g["users"] > 1]
    if not groups:
        return ""
    e = lambda s: html.escape(str(s or ""))  # noqa: E731
    out = []
    for g in groups[:ASKED_ROWS]:
        miss = [r for r in g["rows"] if r.get("host_t") is None]
        times = ", ".join(tc(r["t"]) for r in miss[:ASKED_TIMES]) + (", …" if len(miss) > ASKED_TIMES else "")
        out.append(f"<tr><td>{e(g['name'])}<div class='mute small'>“{e((miss or g['rows'])[0]['text'])}”</div></td>"
                   f"<td class='num'>{g['users']}</td><td class='num'>{g['missed'] or ''}</td><td class='t'>{times}</td></tr>")
    return (f"<section class='asked'><h2>Khách hỏi gì</h2><p class='mute'>{q['questions']} câu khách hỏi, "
            f"{q['missed']} câu chưa thấy host trả lời trong 4 phút sau đó. Máy đọc nên có thể nhầm: xem lại ở mốc giờ.</p>"
            "<table><tr><th>Khách hỏi</th><th class='num'>Số khách</th><th class='num'>Chưa trả lời</th><th>Lúc chưa trả lời</th></tr>"
            + "".join(out) + "</table></section>")


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def render(d: dict, clip_link: Callable[[str], str], thumbs: bool = True) -> str:
    e = lambda s: html.escape("" if s is None else str(s))  # noqa: E731
    s, prods = d["session"], d["products"]
    started = s["started_at"].astimezone() if s.get("started_at") else None
    length = max([float(x["end"]) for x in d["sentences"]] + [0.0])
    if s.get("started_at") and s.get("ended_at"):  # the room's own length, if it looks sane (same rule as the page)
        wall = (s["ended_at"] - s["started_at"]).total_seconds() * float(s.get("speed") or 1)
        if length < wall < length + 180:
            length = wall
    vs = [v for _, v in d["viewers"]]
    all_clips = [c for p in prods for c in p["clips"]]
    n_lv = {k: sum(c["status"] == k for c in all_clips) for k in LEVEL_VN}
    cost = sum(float(x["usd"] or 0) for x in d["llm"])
    channel = s.get("channel") or s.get("shop") or d["sid"]
    gen = datetime.now().astimezone().strftime("%d/%m/%Y %H:%M")

    kpi = [("Bắt đầu", started.strftime("%d/%m/%Y %H:%M") if started else "–"), ("Thời lượng", tc(length)),
           ("Món đã tách", len(prods)), ("Clip đề xuất", f"{len(all_clips)} ({n_lv['dat']} đạt, {n_lv['tam']} tạm)"),
           ("Người xem", f"TB {round(_mean(vs)):,} · cao nhất {max(vs):,}".replace(",", ".") if vs else "–"),
           ("Comment", len(d["comments"]))]
    kpi_html = "".join(f"<div><dt>{e(k)}</dt><dd>{e(v)}</dd></div>" for k, v in kpi)

    def best(p: dict) -> dict | None:
        return p["clips"][0] if p["clips"] else None

    summary = []
    for p in prods:
        b = best(p)
        summary.append(
            f"<tr><td class='code'>{e(p['product'])}</td><td><a href='#{e(p['product'])}'>"
            f"{e(p.get('name') or p.get('seg_name') or p['product'])}</a></td>"
            f"<td class='num'>{e(money(p['sale_price'])) if p.get('sale_price') else '<span class=mute>chưa chắc</span>'}</td>"
            f"<td class='num'>{tc(p['first_t'])}</td><td class='num'>{len(p['runs'])} lần, {mins(p['sold_s'])}</td>"
            f"<td class='num'>{round(p['viewers_avg']) if p.get('viewers_avg') else ''}</td>"
            f"<td class='num'>{sum(c['status'] == 'dat' for c in p['clips'])} / {sum(c['status'] == 'tam' for c in p['clips'])}</td>"
            f"<td class='num'>{(tc(b['start']) + '–' + tc(b['end'])) if b else ''}</td></tr>")

    sections = []
    any_items = False
    for p in prods:
        name = p.get("name") or p.get("seg_name") or p["product"]
        facts = [x for x in (p.get("brand"), p.get("category")) if x]
        if p.get("sale_price"):
            price = f"<b class='price'>{e(money(p['sale_price']))}</b>"
            if p.get("list_price"):
                price += f" <s>{e(money(p['list_price']))}</s>"
            if p.get("sale_quote"):
                ok = p.get("sale_quote_ok")
                price += (f"<div class='quote'>Host nói ({tc(p.get('sale_quote_t'))}): “{e(strip_t(p['sale_quote']))}”</div>" if ok
                          else f"<div class='quote warn'>Không thấy câu báo giá này trong lời host, nên nghe lại: "
                               f"“{e(strip_t(p['sale_quote']))}”</div>")
        else:
            price = "<span class='mute'>Chưa có giá chắc</span>" + (
                f"<div class='quote'>{e(p['price_hint'])}</div>" if p.get("price_hint") else "")
        levels = price_levels(p)
        if levels:
            price += price_levels_html(levels, has_sale=bool(p.get("sale_price")))
        srcs = {c.get("claim"): c for c in (_json(p.get("claim_sources")) or []) if c}
        claims = []
        for cl in (_json(p.get("claims")) or []):
            src = srcs.get(cl) or {}
            tag = (f" <span class='t'>{tc(src['t'])}</span>" if src.get("t") is not None
                   else " <span class='flag'>nghe lại</span>" if src.get("ok") is False else "")
            claims.append(f"<li>{e(cl)}{tag}</li>")
        seg_items = segment_items(p)
        any_items = any_items or bool(seg_items)
        cards = []
        for rank, c in enumerate(p["clips"], 1):
            pts = _json(c.get("points")) or {}
            img = thumb_data_uri(c.get("file") or "") if thumbs else ""
            href = clip_link(c.get("file") or "")
            pic = f"<img src='{img}' alt=''>" if img else "<div class='noimg'>chưa có ảnh</div>"
            pic = f"<a href='{e(href)}'>{pic}</a>" if href else pic
            flags = ", ".join(x for x in (c.get("flags") or []) if x)
            choice = CHOICE_VN.get(c.get("shop_choice") or "", "")
            cards.append(
                f"<div class='clip'>{pic}<div><div class='lv {e(c['status'])}'>{e(LEVEL_VN.get(c['status'], c['status']))}"
                + (f" · hạng {rank} · {pts['tong']}/100 điểm" if pts else "") +
                f"<span class='mute'> · lần bán {c['seg_no']} · {tc(c['start'])}–{tc(c['end'])}, "
                f"{round(float(c['end']) - float(c['start']))} giây</span>"
                + (" <span class='try'>có cảnh thử món</span>" if c.get("try_on") else "")
                + (f" <span class='pick'>Shop: {e(choice)}</span>" if choice else "") + "</div>"
                + (f"<p class='small'>{e(points_line(pts))}</p>" if pts else "")
                + f"<p>{e(c.get('why') or '')}</p>"
                + (f"<p class='mute small'>Lưu ý kỹ thuật: {e(flags)}</p>" if flags else "")
                + (f"<p class='small'><a href='{e(href)}'>Mở clip</a></p>" if href else
                   f"<p class='mute small'>Chưa xuất file{': ' + e(c['export_error']) if c.get('export_error') else ''}</p>")
                + "</div></div>")
        cmts = [c for c in d["comments"] if c["product"] == p["product"]]
        cmt_html = ("<details><summary>" + f"{len(cmts)} comment lúc bán món này</summary><ul class='cmts'>"
                    + "".join(f"<li><span class='t'>{tc(c['t'])}</span> {e(c['text'])}</li>" for c in cmts)
                    + "</ul></details>") if cmts else ""
        sections.append(
            f"<section class='prod' id='{e(p['product'])}'><h2><span class='code'>{e(p['product'])}</span> {e(name)}</h2>"
            f"<p class='mute'>{e(' · '.join(facts))}{' · ' if facts else ''}bán {len(p['runs'])} lần ("
            f"{', '.join(tc(a) + '–' + tc(b) for a, b in p['runs'][:6])}{', …' if len(p['runs']) > 6 else ''}), "
            f"tổng {mins(p['sold_s'])}"
            f"{', người xem TB ' + str(round(p['viewers_avg'])) if p.get('viewers_avg') else ''}</p>"
            f"<div class='pricebox'>{price}</div>"
            + (f"<h3>Công dụng host nói</h3><ul class='claims'>{''.join(claims)}</ul>" if claims else "")
            + (segment_items_html(seg_items) if seg_items else "")
            + (f"<h3>Clip đề xuất</h3><div class='clips'>{''.join(cards)}</div>" if cards else "<p class='mute'>Chưa có clip.</p>")
            + cmt_html + "</section>")

    loose = [c for c in d["comments"] if c["product"] is None]
    loose_html = ("<section><h2>Comment ngoài lúc bán món</h2><ul class='cmts'>"
                  + "".join(f"<li><span class='t'>{tc(c['t'])}</span> {e(c['text'])}</li>" for c in loose)
                  + "</ul></section>") if loose else ""
    llm_rows = "".join(f"<tr><td>{e(JOB_VN.get(x['job'], x['job']))}</td><td class='num'>{x['calls']}</td>"
                       f"<td class='num'>{float(x['usd'] or 0):.2f}</td><td class='num'>{x['errors']}</td></tr>"
                       for x in d["llm"])
    tail = ("<section class='appendix'><h2>Phụ lục: chi phí và cách tính</h2>"
            + (f"<table><tr><th>Khâu LLM</th><th class='num'>Lượt gọi</th><th class='num'>USD</th>"
               f"<th class='num'>Lỗi</th></tr>{llm_rows}<tr><td><b>Tổng</b></td><td></td>"
               f"<td class='num'><b>{cost:.2f}</b></td><td></td></tr></table>" if llm_rows else "")
            + "<ul class='small mute'><li>Mức clip do LLM chấm theo thang điểm của nhóm: Đạt = đăng được, Tạm = dùng "
              "được nếu cắt sửa, Chưa đạt = clip tốt nhất của món nhưng chưa đạt.</li>"
              "<li>Giá bán lấy từ lời host; có câu báo giá trích nguyên văn kèm mốc giờ để shop nghe lại.</li>"
              "<li>Các mức giá host nói: mọi con số giá host nhắc tới món (giá gốc, giá chốt, giá sau voucher, giá theo "
              "số lượng hay phiên bản), kèm lời host. Khi host nói nhiều giá, giá bán ở trên có thể chưa phải giá đúng: "
              "shop đối chiếu với danh sách này.</li>"
            + ("<li>Đoạn này host còn bán / nhắc: LLM đọc lại lời host trong đoạn của mỗi món và liệt kê những thứ "
               "host bán trong đoạn (món riêng, biến thể, combo, quà tặng), kèm mốc giờ và lời host. Khi hệ thống gộp "
               "hai món vào một, món bị gộp có thể hiện ở đây.</li>" if any_items else "")
            + "<li>Mốc giờ tính từ đầu buổi live. Người xem TB là trung bình số người xem trong lúc bán món.</li>"
              "<li>Comment được xếp vào món host đang nói lúc comment đến.</li></ul></section>")

    css = """
body{font:14px/1.55 "Be Vietnam Pro",system-ui,-apple-system,"Segoe UI",sans-serif;color:#15181d;background:#fff;
max-width:960px;margin:28px auto;padding:0 18px}
h1{font-size:24px;margin:0 0 2px;letter-spacing:-.01em}h2{font-size:18px;margin:0 0 4px}h3{font-size:13px;margin:14px 0 4px;color:#5d6470;
text-transform:uppercase;letter-spacing:.04em}p{margin:4px 0}a{color:#0b7f72}.mute{color:#6b7280}.small{font-size:12.5px}
.kpis{display:grid;grid-template-columns:repeat(3,1fr);gap:10px 24px;margin:18px 0 22px;padding:14px 16px;background:#f3f4f6;border-radius:10px}
.kpis dt{font-size:12px;color:#5d6470}.kpis dd{margin:0;font-size:17px;font-weight:700;font-variant-numeric:tabular-nums}
table{border-collapse:collapse;width:100%}th,td{border-top:1px solid #e2e5ea;padding:6px 8px;text-align:left;vertical-align:top}
th{font-size:12px;color:#5d6470;font-weight:600}.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.code{font-size:12px;font-weight:700;color:#8b929e;font-variant-numeric:tabular-nums}
.prod{border-top:2px solid #15181d;padding:16px 0 8px;margin-top:26px;break-inside:avoid-page}
.pricebox{margin:8px 0}.price{font-size:19px}.pricebox s{color:#8b929e;margin-left:6px}.quote{font-size:13px;color:#5d6470;margin-top:2px}
.warn{color:#a86200}.levels{margin-top:6px;font-size:13px}.levels .lvh{font-weight:600;color:#3b414b}
.levels ul{list-style:none;padding:0;margin:2px 0}.levels li{padding:1px 0}.levels .t{display:inline-block;width:52px}
.kind{font-size:12px;color:#5d6470;border:1px solid #d5d9e0;border-radius:4px;padding:0 4px}.levels .quote{display:inline;margin:0}
.items ul{list-style:none;padding:0;margin:2px 0;font-size:13px}.items li{padding:1px 0}.items .t{display:inline-block;width:52px}
.items .quote{display:inline;margin:0}.claims{margin:0;padding-left:20px}.t{font-size:12px;color:#0b7f72;font-variant-numeric:tabular-nums}
.flag{font-size:11px;font-weight:700;color:#a86200;border:1px solid currentColor;border-radius:4px;padding:0 4px}
.clips{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));column-gap:22px}
.clip{display:grid;grid-template-columns:96px 1fr;gap:14px;padding:10px 0;border-top:1px solid #eef0f3;break-inside:avoid}
.clip img,.noimg{width:96px;aspect-ratio:9/16;object-fit:cover;border-radius:8px;display:block;background:#1d2128}
.noimg{color:#9aa1ad;font-size:11px;display:grid;place-items:center;text-align:center}
.lv{font-weight:700}.lv.dat{color:#157a46}.lv.tam{color:#a86200}.lv.khong{color:#8b929e}.pick{font-size:12px;margin-left:6px}
.try{font-size:12px;margin-left:6px;padding:1px 7px;border-radius:9px;background:#e8f0fe;color:#1a56b0;font-weight:600}
details{margin-top:10px}summary{cursor:pointer;color:#5d6470;font-size:13px}.cmts{list-style:none;padding:0;margin:6px 0;font-size:13px}
.cmts li{padding:2px 0}.cmts .t{display:inline-block;width:52px}.asked{margin-top:26px}.appendix{margin-top:36px;border-top:1px solid #e2e5ea;padding-top:14px}
@media print{body{margin:0;max-width:none}a{color:inherit;text-decoration:none}details{display:block}details>summary{list-style:none}
details:not([open])>ul{display:block}.prod{break-before:auto}}
"""
    return f"""<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Báo cáo {e(channel)} {e(started.strftime('%d/%m/%Y %H:%M') if started else '')}</title><style>{css}</style></head><body>
<h1>Báo cáo buổi live {e(channel)}</h1>
<p class="mute">Phòng {e(d['sid'])} ({e(SOURCE_VN.get(s.get('source'), s.get('source') or ''))}). Báo cáo tạo lúc {e(gen)}
bởi LiveClip: từng món host bán, giá và công dụng theo lời host, các clip đề xuất để đăng lại kèm lý do.</p>
<dl class="kpis">{kpi_html}</dl>
<h2>Tóm tắt các món</h2>
<table><tr><th></th><th>Món</th><th class="num">Giá bán</th><th class="num">Bán từ</th><th class="num">Thời gian bán</th><th class="num">Người xem TB</th>
<th class="num">Clip đạt / tạm</th><th class="num">Clip tốt nhất</th></tr>{''.join(summary) or '<tr><td colspan=8>Phòng chưa có món nào.</td></tr>'}</table>
{asked_html(d.get('asked') or {})}{''.join(sections)}{loose_html}{tail}</body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stream-id", required=True)
    ap.add_argument("--pg-dsn", default=common.POSTGRES_DSN)
    ap.add_argument("--out", type=Path, default=None, help="default data/stream/report/<room>/bao_cao.html")
    ap.add_argument("--drive-clips", default="", help="rclone path of the uploaded clips: link each clip to Drive")
    ap.add_argument("--no-thumbs", action="store_true")
    a = ap.parse_args()
    out = a.out or (common.REPORTS_DIR / a.stream_id / "bao_cao.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    data = load(a.pg_dsn, a.stream_id)
    if a.drive_clips:
        ids = drive_links(a.drive_clips)
        link = lambda f: ids.get(Path(f).name, "") if f else ""  # noqa: E731
        print(f"[report_html] {len(ids)} files on {a.drive_clips}", flush=True)
    else:
        link = relative_link(out)
    out.write_text(render(data, link, thumbs=not a.no_thumbs), encoding="utf-8")
    n_clips = sum(len(p["clips"]) for p in data["products"])
    print(f"[report_html] Wrote {out} ({len(data['products'])} products, {n_clips} clips, "
          f"{out.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
