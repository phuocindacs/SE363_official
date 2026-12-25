"""26/12: what viewers asked in a room and which questions the host never answered, for the report after the room.

Runs once per room, after it ended, inside the J3 process (it already holds the LLM keys): `watch` polls Postgres for
rooms that just ended, `run_room` reads the room's comments and the host's sentences with `llm/hoi_dap.py` and stores
one row in `viewer_questions`. Nothing here runs during the live, and a failure only leaves the section out of the report.

Off by default, LIVECLIP_QUESTIONS=1 turns it on. LIVECLIP_QUESTIONS_THINKING: thinking level of the reading call.

    python stream/viewer_questions.py --stream-id <room>    # by hand, also for a room that ended long ago
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
import common  # noqa: E402

common.ensure_repo_paths()
import hoi_dap  # noqa: E402
import llm_gate  # noqa: E402
import providers  # noqa: E402

POLL_S = 20.0
RECENT = "3 hours"     # rooms that ended before this are left alone (turning the switch on must not read old rooms)
MIN_COMMENTS = 5       # fewer comments than this: nothing to report
CALL_TIMEOUT_S = 180   # reading 60 comments with thinking takes longer than the 60 s of the product calls
RUNNING, DONE, FAILED = "running", "done", "failed"


def enabled() -> bool:
    return os.environ.get("LIVECLIP_QUESTIONS", "0").strip().lower() in ("1", "true", "yes", "on")


def llm_args(thinking: str) -> argparse.Namespace:
    env = lambda *names: next((v for n in names if (v := os.environ.get(n, "").strip())), "")  # noqa: E731
    a = argparse.Namespace(
        provider=env("LIVECLIP_QUESTIONS_PROVIDER", "LIVECLIP_CARD_PROVIDER") or "kaggle",
        model=env("LIVECLIP_QUESTIONS_MODEL", "LIVECLIP_CARD_MODEL") or "google/gemini-3-flash-preview",
        thinking=thinking, json="auto", temperature=None, top_p=None, top_k=None, base_url=None, key_file=None,
        workers=4, max_tokens=20000)
    providers.resolve(a)
    return a


def load(conn, sid: str) -> tuple[list[tuple], list[tuple]]:
    with conn.cursor() as cur:
        cur.execute("SELECT t, payload FROM raw_events WHERE stream_id = %s AND kind = 'comment' ORDER BY t, seq", (sid,))
        comments = []
        for t, p in cur.fetchall():
            d = p if isinstance(p, dict) else json.loads(p)
            if (d.get("text") or "").strip():
                comments.append((float(t), d["text"].strip(), str(d.get("user_hash") or "")))
        cur.execute('SELECT "start", "end", text FROM sentences WHERE stream_id = %s ORDER BY "start"', (sid,))
        lines = [(float(a), float(b), x or "") for a, b, x in cur.fetchall()]
    return comments, lines


def save(conn, sid: str, status: str, data: dict[str, Any]) -> None:
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO viewer_questions (stream_id, status, data) VALUES (%s, %s, %s::jsonb) ON CONFLICT (stream_id) "
            "DO UPDATE SET status = EXCLUDED.status, data = EXCLUDED.data, updated_at = NOW()",
            (sid, status, json.dumps(data, ensure_ascii=False)))


def slim(groups: list[dict]) -> list[dict]:
    """What the report shows. No user hash: the count of viewers is enough."""
    keep = ("t", "text", "ask", "kind", "host_t", "host_text")
    return [{**{k: g[k] for k in ("name", "n", "users", "missed")}, "rows": [{k: r[k] for k in keep} for r in g["rows"]]}
            for g in groups]


def read_room(comments: list[tuple], lines: list[tuple], gate, sid: str) -> dict[str, Any]:
    call = lambda args, key, body: gate.call(args, key, body, job="questions", stream_id=sid)  # noqa: E731
    args = llm_args(os.environ.get("LIVECLIP_QUESTIONS_THINKING", "").strip() or hoi_dap.THINKING)
    ds = hoi_dap.read(comments, lines, args, None, call=call)
    groups = hoi_dap.group(ds, llm_args("low"), None, call=call) if ds else []
    return {"questions": len(ds), "missed": sum(r["host_t"] is None for r in ds), "groups": slim(groups)}


def run_room(dsn: str | None, sid: str, gate) -> dict[str, Any] | None:
    with common.get_pg_conn_retry(dsn, label="questions") as conn:
        common.ensure_schema_updates(conn)
        comments, lines = load(conn, sid)
        if len(comments) < MIN_COMMENTS or not lines:
            save(conn, sid, DONE, {})
            return None
        save(conn, sid, RUNNING, {})
    status, data, t0 = FAILED, {}, time.time()
    try:
        data = read_room(comments, lines, gate, sid)
        status = DONE
    except Exception as ex:  # noqa: BLE001
        print(f"[questions] {sid} failed: {type(ex).__name__}: {str(ex)[:300]}", flush=True)
    with common.get_pg_conn_retry(dsn, label="questions") as conn:
        save(conn, sid, status, data)
    if status == DONE:
        print(f"[questions] {sid}: {len(comments)} comments, {data['questions']} questions, {data['missed']} not answered, "
              f"{time.time() - t0:.0f}s", flush=True)
    return data or None


def due_rooms(conn, seen: dict[str, int]) -> list[str]:
    """Rooms that ended and whose sentences stopped growing between two polls (ASR may still be writing the last ones)."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT s.stream_id, (SELECT COUNT(*) FROM sentences x WHERE x.stream_id = s.stream_id) FROM sessions s "
            "WHERE s.status = 'ended' AND s.ended_at > NOW() - %s::interval "
            "AND NOT EXISTS (SELECT 1 FROM viewer_questions q WHERE q.stream_id = s.stream_id)", (RECENT,))
        rows = [(r[0], int(r[1])) for r in cur.fetchall()]
    ready = [sid for sid, n in rows if seen.get(sid) == n]
    seen.clear()
    seen.update(rows)
    return ready


def watch(dsn: str | None, poll_s: float = POLL_S, gate=None, stop: threading.Event | None = None) -> None:
    gate, seen, stop = gate or make_gate(dsn), {}, stop or threading.Event()
    while not stop.wait(poll_s):
        try:
            with common.get_pg_conn(dsn) as conn:
                common.ensure_schema_updates(conn)
                ready = due_rooms(conn, seen)
            for sid in ready:
                run_room(dsn, sid, gate)
        except Exception as ex:  # noqa: BLE001
            print(f"[questions] poll failed, retrying: {type(ex).__name__}: {str(ex)[:200]}", flush=True)


def make_gate(dsn: str | None) -> llm_gate.LLMGate:
    """Its own gate: a slow reading call must not hold a slot, or trip the breaker, of the product calls."""
    return llm_gate.LLMGate(max_concurrent=4, timeout_s=CALL_TIMEOUT_S, dsn=dsn)


def start(dsn: str | None) -> threading.Thread | None:
    if not enabled():
        return None
    t = threading.Thread(target=watch, args=(dsn,), name="viewer-questions", daemon=True)
    t.start()
    print("[questions] on: reads the viewers' questions once after each room", flush=True)
    return t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stream-id", required=True)
    ap.add_argument("--pg-dsn", default=common.POSTGRES_DSN)
    a = ap.parse_args()
    run_room(a.pg_dsn, a.stream_id, make_gate(a.pg_dsn))


if __name__ == "__main__":
    main()
