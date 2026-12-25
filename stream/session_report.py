"""Finalize an online session: wait for completion, recompute viewer percentiles, export bang.md/csv.

Invoked by Airflow DAG `online_session` (plan Section 10) or manually after a replay/live run.

Run:
    .venv/Scripts/python.exe stream/session_report.py --stream-id tt_prettyskin.vietnam_20261027_0922 --wait
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
import common  # noqa: E402

common.ensure_repo_paths()
import card  # noqa: E402
import chon_hl  # noqa: E402
import product_result  # noqa: E402


CARD_WAIT_MIN = 15  # how long a final product may wait for its J3 card before the report stops waiting for it


def _readiness(dsn: str, stream_id: str) -> tuple[bool, int, int]:
    """(session ended, open products, clips still waiting for export) of one room."""
    with common.get_pg_conn(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT status FROM sessions WHERE stream_id = %s", (stream_id,))
            srow = cur.fetchone()
            ended = bool(srow and srow[0] == "ended")
            cur.execute("SELECT COUNT(*) FROM products WHERE stream_id = %s AND status = 'open'", (stream_id,))
            n_open = int(cur.fetchone()[0])
            # Only clips of a product version still in use: export_worker skips clips whose product got a newer version
            # (host came back to it) and leaves them without a file, so counting them waited until the timeout (8/12).
            cur.execute(
                "SELECT COUNT(*) FROM clips c JOIN products p "
                "ON p.stream_id = c.stream_id AND p.product = c.product AND p.version = c.version "
                "WHERE c.stream_id = %s AND p.status <> 'superseded' AND c.file = '' AND c.export_error = ''",
                (stream_id,),
            )
            n_pending_clips = int(cur.fetchone()[0])
            # 9/12: J2 marks a product final before J3 has written its card and clips, so a short room was reported
            # with "0 clips" and an empty card (CeraVe 08/12 23:46). A final product with no card yet counts as
            # pending, but only for CARD_WAIT_MIN after J2 finalized it: J3 skips products it cannot use, and those
            # must not hold the report until the timeout.
            cur.execute(
                "SELECT COUNT(*) FROM products p WHERE p.stream_id = %s AND p.status = 'final' "
                "AND p.updated_at > NOW() - make_interval(mins => %s) "
                "AND NOT EXISTS (SELECT 1 FROM cards c WHERE c.stream_id = p.stream_id AND c.product = p.product "
                "AND c.version = p.version)",
                (stream_id, CARD_WAIT_MIN),
            )
            n_pending_clips += int(cur.fetchone()[0])
            # 26/12: the viewers' questions are being read (stream/viewer_questions.py). A row stuck on "running" (J3
            # restarted in the middle) must not hold the report, hence the same time limit.
            cur.execute("SELECT to_regclass('viewer_questions')")
            if cur.fetchone()[0]:
                cur.execute("SELECT COUNT(*) FROM viewer_questions WHERE stream_id = %s AND status = 'running' "
                            "AND updated_at > NOW() - make_interval(mins => %s)", (stream_id, CARD_WAIT_MIN))
                n_pending_clips += int(cur.fetchone()[0])
    return ended, n_open, n_pending_clips


def wait_until_ready(dsn: str, stream_id: str, timeout_s: float = 1800.0, poll_s: float = 5.0) -> None:
    """Block until session ended, all active products are final, and all clips finished export."""
    deadline = time.time() + timeout_s
    while time.time() <= deadline:
        try:
            ended, n_open, n_pending_clips = _readiness(dsn, stream_id)
        except Exception as ex:  # noqa: BLE001
            # 8/12: one poll hit "Temporary failure in name resolution" while the Docker VM was out of memory and the
            # whole wait (and the DAG run) failed after 80 minutes. A failed poll is not a verdict: wait and ask again.
            print(f"[report] Postgres poll failed, retrying: {type(ex).__name__}: {ex}", flush=True)
            time.sleep(poll_s)
            continue
        if ended and n_open == 0 and n_pending_clips == 0:
            print(f"[report] Session {stream_id} finalized (0 open products, 0 pending clips)", flush=True)
            return
        print(f"[report] Waiting {stream_id}: ended={ended}, open_products={n_open}, pending_clips={n_pending_clips}",
              flush=True)
        time.sleep(poll_s)
    raise TimeoutError(f"Timed out waiting for session {stream_id} to finalize")


def export_report(dsn: str, stream_id: str, out_dir: Path | None = None) -> Path:
    """Recompute whole-session viewer percentiles and write bang.md, bang.csv, clips.csv."""
    dest = out_dir or (common.REPORTS_DIR / stream_id)
    dest.mkdir(parents=True, exist_ok=True)
    with common.get_pg_conn(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT t, (payload->>'viewers')::int FROM raw_events "
                "WHERE stream_id = %s AND kind = 'viewer' AND payload ? 'viewers' ORDER BY t ASC",
                (stream_id,),
            )
            vseries = [(float(t), int(v)) for t, v in cur.fetchall() if v is not None]
            vpct = chon_hl.session_pct(vseries) if len(vseries) >= 10 else None

            cur.execute("""
                SELECT p.product, p.version, p.name, p.segments, p.opened_t, p.closed_t,
                       c.name, c.brand, c.category, c.sale_price, c.list_price, c.claims
                FROM products p
                LEFT JOIN cards c
                  ON c.stream_id = p.stream_id AND c.product = p.product AND c.version = p.version
                WHERE p.stream_id = %s AND p.status != 'superseded'
                ORDER BY COALESCE(p.opened_t, 0) ASC, p.product ASC
            """, (stream_id,))
            prods = cur.fetchall()

            cur.execute("""
                SELECT clip_id, version, product, "start", "end", seg_no, rank, status, intro, deal,
                       why, flags, lufs_before, file, export_error
                FROM clips WHERE stream_id = %s
                ORDER BY product ASC, seg_no ASC,
                         CASE status WHEN 'dat' THEN 0 WHEN 'tam' THEN 1 ELSE 2 END, rank ASC
            """, (stream_id,))
            clips = cur.fetchall()

            # Recompute viewer stats on clips and persist back
            for cl in clips:
                cid, ver, _, c_start, c_end = cl[0], cl[1], cl[2], float(cl[3]), float(cl[4])
                mv = chon_hl.mean_viewers(vseries, c_start, c_end) if vseries else None
                pct = vpct(mv) if (vpct and mv is not None) else None
                if mv is not None:
                    cur.execute(
                        "UPDATE clips SET viewers_avg = %s, viewers_pct = %s "
                        "WHERE stream_id = %s AND clip_id = %s AND version = %s",
                        (round(mv, 1), round(pct, 4) if pct is not None else None, stream_id, cid, ver),
                    )

    status_vi = product_result.STATUS_VI
    rows, clip_rows = [], []
    md = [f"# {stream_id} (online report)", "", f"{len(prods)} products, {len(clips)} clips", ""]
    for p in prods:
        pcode, ver, seg_name, segs_json, t0, t1, cname, brand, cat, sale, lst, claims_json = p
        claims = claims_json if isinstance(claims_json, list) else (json.loads(claims_json) if claims_json else [])
        mine = [c for c in clips if c[2] == pcode and c[1] == ver]
        top_c = mine[0] if mine else None
        rows.append({
            "món": pcode, "tên (tách món)": seg_name or "", "tên": cname or "",
            "brand": brand or "", "ngành": cat or "", "giá bán": sale or "", "giá gốc": lst or "",
            "claims": "; ".join(claims),
            "clip từ": card.mmss(top_c[3]) if top_c else "", "clip đến": card.mmss(top_c[4]) if top_c else "",
            "số clip đưa shop": len(mine),
            "clip đạt": sum(c[7] == "dat" for c in mine),
            "clip tạm": sum(c[7] == "tam" for c in mine),
        })
        md.append(f"## {pcode} {cname or seg_name}")
        md.append(f"- brand {brand or '-'}, category {cat or '-'}, sale_price {sale or '-'}")
        for c in mine:
            cid, _, _, cs, ce, seg_no, rk, st_c, intro, deal, why, flags, lufs0, fpath, err = c
            clip_rows.append({
                "món": pcode, "đoạn": f"lần {seg_no}", "mức": status_vi.get(st_c, st_c),
                "hạng công thức": rk, "giới thiệu": status_vi.get(intro, ""),
                "chốt deal": status_vi.get(deal, ""), "clip từ": card.mmss(cs), "clip đến": card.mmss(ce),
                "giây": f"{ce - cs:.0f}", "nhận xét LLM": why or "",
                "cờ kỹ thuật": "; ".join(flags or []), "độ to gốc LUFS": lufs0 or "", "file": fpath or err or "",
            })
            md.append(f"  - [{status_vi.get(st_c, st_c)}] {card.mmss(cs)}-{card.mmss(ce)} `{fpath}`: {why}")
        md.append("")

    if rows:
        with (dest / "bang.csv").open("w", encoding="utf-8-sig", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    if clip_rows:
        with (dest / "clips.csv").open("w", encoding="utf-8-sig", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(clip_rows[0]))
            wr.writeheader()
            wr.writerows(clip_rows)
    (dest / "bang.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[report] Wrote {dest / 'bang.md'} ({len(rows)} products, {len(clip_rows)} clips)", flush=True)
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stream-id", required=True)
    ap.add_argument("--pg-dsn", default=common.POSTGRES_DSN)
    ap.add_argument("--wait", action="store_true", help="Wait until session ends and all clips are exported")
    ap.add_argument("--timeout", type=float, default=1800.0)
    args = ap.parse_args()
    if args.wait:
        wait_until_ready(args.pg_dsn, args.stream_id, timeout_s=args.timeout)
    export_report(args.pg_dsn, args.stream_id)


if __name__ == "__main__":
    main()
