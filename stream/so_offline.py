"""Compare one session processed by the Docker stream pipeline (Postgres) with the offline run of
`pipeline/run_session.py` (data/pipeline/<folder>/): phase, product split, cards, clips.

    python stream/so_offline.py --session tt_prettyskin.vietnam_20261027_0922 \
        --offline data/pipeline/tt_prettyskin.vietnam_20261027_0922__0-7193_g3_seg-gemini-3-flash-preview

Postgres DSN from POSTGRES_DSN (default postgresql://liveclip:liveclip@localhost:15432/liveclip, the host port in
docker/.env). Writes a short Markdown report to data/stream/so_offline_<session>.md.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def mmss(t: float) -> str:
    t = int(round(t))
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60:02d}:{t % 60:02d}"


def secs(s: str) -> float:
    parts = [int(x) for x in s.strip().split(":")]
    return float(sum(v * 60 ** i for i, v in enumerate(reversed(parts))))


def load_offline(folder: Path) -> dict:
    sid_rows = [json.loads(x) for x in (folder / "phobert.jsonl").read_text(encoding="utf-8").splitlines() if x]
    phase = {r["id"].split("/")[-1]: r["probs"] for r in sid_rows}
    tm = json.loads((folder / "tach_mon.json").read_text(encoding="utf-8"))
    with (folder / "bang.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    with (folder / "clips.csv").open(encoding="utf-8-sig") as f:
        clips = list(csv.DictReader(f))
    return {"phase": phase, "labels": tm["labels"], "rows": rows, "clips": clips}


def load_stream(dsn: str, sid: str) -> dict:
    import psycopg
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute('SELECT utt_id, probs, phase, phase_final, product FROM sentences WHERE stream_id=%s '
                    'ORDER BY "start"', (sid,))
        sents = cur.fetchall()
        cur.execute("SELECT DISTINCT ON (product) product, version, segments FROM products WHERE stream_id=%s "
                    "ORDER BY product, version DESC", (sid,))
        prods = {p: {"version": v, "segments": s} for p, v, s in cur.fetchall()}
        cur.execute("SELECT DISTINCT ON (product) product, version, name, sale_price FROM cards WHERE stream_id=%s "
                    "ORDER BY product, version DESC", (sid,))
        cards = {p: {"name": n, "sale_price": sp} for p, v, n, sp in cur.fetchall()}
        cur.execute('SELECT c.product, c.start, c."end", c.status FROM clips c JOIN '
                    "(SELECT product, MAX(version) v FROM clips WHERE stream_id=%s GROUP BY product) m "
                    "ON c.product=m.product AND c.version=m.v WHERE c.stream_id=%s", (sid, sid))
        clips = cur.fetchall()
        cur.execute("SELECT job, COUNT(*), COALESCE(SUM(cost_usd),0), COUNT(*) FILTER (WHERE error<>'') "
                    "FROM llm_calls WHERE stream_id=%s GROUP BY job", (sid,))
        calls = cur.fetchall()
    return {"sents": sents, "prods": prods, "cards": cards, "clips": clips, "calls": calls}


def argmax(v):
    return max(range(len(v)), key=lambda i: v[i]) if v else None


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True)
    ap.add_argument("--offline", required=True, help="data/pipeline/<folder> of run_session.py")
    ap.add_argument("--dsn", default=os.environ.get("POSTGRES_DSN",
                                                    "postgresql://liveclip:liveclip@localhost:15432/liveclip"))
    ap.add_argument("--tol", type=float, default=5.0, help="clip start/end tolerance in seconds")
    a = ap.parse_args()

    off = load_offline(ROOT / a.offline)
    st = load_stream(a.dsn, a.session)
    out = [f"# Stream vs offline: {a.session}", "", f"Offline: `{a.offline}`", ""]

    # Phase: PhoBERT probs (J1) vs offline phobert.jsonl, and final label after LightGBM (J3) vs offline bang
    diffs, same_lab, n = [], 0, 0
    for uid, probs, _ph, _phf, _pc in st["sents"]:
        o = off["phase"].get(uid)
        if probs is None or o is None:
            continue
        n += 1
        diffs.append(max(abs(float(x) - float(y)) for x, y in zip(probs, o)))
        same_lab += argmax(list(probs)) == argmax(o)
    out += ["## Pha (PhoBERT, J1)", "",
            f"- câu có pha ở cả hai bên: {n}/{len(off['phase'])}",
            f"- lệch xác suất lớn nhất: {max(diffs) if diffs else float('nan'):.6f}; cùng nhãn: {same_lab}/{n}", ""]

    # Product split: map each stream product to the offline product it overlaps most, then sentence agreement
    off_lab = off["labels"]
    st_lab = [pc for *_x, pc in st["sents"]]
    k = min(len(off_lab), len(st_lab))
    pairs = collections.Counter((st_lab[i], off_lab[i]) for i in range(k) if st_lab[i] and off_lab[i] is not None)
    best = {}
    for (sp, op), c in pairs.most_common():
        if sp not in best:
            best[sp] = op
    agree = sum(1 for i in range(k) if (st_lab[i] is None and off_lab[i] is None)
                or (st_lab[i] and best.get(st_lab[i]) == off_lab[i]))
    n_off = len({x for x in off_lab if x is not None})
    out += ["## Tách món (J2)", "",
            f"- số món: stream {len(st['prods'])}, offline {n_off}",
            f"- câu cùng món (ghép món theo phần chồng nhiều nhất): {agree}/{k} ({100 * agree / max(k, 1):.1f}%)", ""]

    # Cards and clips per product (offline rows use m01.. codes in label order)
    off_rows = {r["món"]: r for r in off["rows"]}
    off_clips = collections.defaultdict(list)
    for c in off["clips"]:
        off_clips[c["món"]].append((secs(c["clip từ"]), secs(c["clip đến"]), c["mức"]))
    st_clips = collections.defaultdict(list)
    for p, s, e, status in st["clips"]:
        st_clips[p].append((float(s), float(e), status))
    # tach_mon.json labels are 1-based product ids; bang.csv codes are m01.. in the same order
    off_code = {i: f"m{i:02d}" for i in sorted({x for x in off_lab if x is not None})}

    out += ["## Thẻ món và clip (J3)", "",
            "| món stream | món offline | tên stream | tên offline | giá stream / offline | clip stream / offline | "
            "clip trùng (±%gs) |" % a.tol, "|---|---|---|---|---|---|---|"]
    tot_match = tot_st = 0
    # 17/12: offline total counts each offline clip once. Summing per stream row counted an offline product twice when
    # the stream split it into two (prettyskin_0922 27/11 reported offline 102; clips.csv has 87).
    tot_off = sum(len(v) for v in off_clips.values())
    for p in sorted(st["prods"]):
        oc = off_code.get(best.get(p)) if best.get(p) is not None else ""
        orow = off_rows.get(oc, {})
        card = st["cards"].get(p, {})
        sc, ocl = st_clips.get(p, []), off_clips.get(oc, [])
        match = sum(1 for s, e, _ in sc if any(abs(s - s2) <= a.tol and abs(e - e2) <= a.tol for s2, e2, _ in ocl))
        tot_match, tot_st = tot_match + match, tot_st + len(sc)
        price_st = card.get("sale_price")
        out.append(f"| {p} | {oc or '-'} | {(card.get('name') or '')[:50]} | {(orow.get('tên') or '')[:50]} | "
                   f"{price_st if price_st is not None else ''} / {orow.get('giá bán', '')} | {len(sc)} / {len(ocl)} | "
                   f"{match} |")
    out += ["", f"Tổng clip: stream {tot_st}, offline {tot_off}, trùng {tot_match}.", ""]

    out += ["## Gọi LLM (stream)", "", "| khâu | lượt | USD | lỗi |", "|---|---|---|---|"]
    out += [f"| {j} | {c} | {float(u):.3f} | {e} |" for j, c, u, e in st["calls"]]
    text = "\n".join(out) + "\n"
    dest = Path(os.environ.get("LIVECLIP_DATA", ROOT / "data")) / "stream" / f"so_offline_{a.session}.md"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text, encoding="utf-8")
    print(text)
    print(f"-> {dest}")


if __name__ == "__main__":
    main()
