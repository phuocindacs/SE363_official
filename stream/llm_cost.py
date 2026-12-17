"""Check and correct the LLM cost logged in Postgres `llm_calls` (8/12).

Before 8/12 `llm_gate.py` priced Gemini 3 Flash at 0.15/0.60 USD per 1M tokens (in/out) and Sonnet 5 at 3/15, while the
Kaggle proxy bills 0.50/3.00 and 2/10. So every `llm_calls.cost_usd` logged before then is about 4x too low, and so is
the "chi phí LLM" the web page (`stream/api/server.py` health) and the Streamlit dashboard sum from it. Since 8/12 the
gate logs the cost the proxy reports (usage.cost).

The exact billed cost is still on disk: J2/J3 run with `--cache` (stream/run_spark_jobs.sh), so every call that was
really sent left `data/stream/llm_cache/<job>_<hash>.json` with the full answer, usage.cost included. A cached answer is
matched to its `llm_calls` row by (job, tokens in, tokens out): a cache hit is never logged, so one file = one row.

  check  per job: calls, tokens, logged cost, how many rows carry the old-table price, the cost at today's table, and
         the billed cost of the matched cache files. Input: an llm_calls export (CSV) and/or the cache (folder or .zip).
         With only the cache (llm_calls was emptied by stream/reset.sh), --from/--to pick the files by write time.
         --pg-dsn reads llm_calls straight from Postgres (the Airflow DAG online_session does this for its stream).
  fix    rewrite cost_usd in Postgres for rows whose cost is the old-table price: billed cost of the matching cache
         file, else today's table (llm_gate.estimate_cost). Dry run unless --apply.

Export llm_calls from the Docker Postgres (PowerShell, from the repo folder):
    docker exec liveclip-postgres psql -U liveclip -d liveclip -c "\\copy (SELECT * FROM llm_calls ORDER BY id) TO '/tmp/llm_calls.csv' WITH CSV HEADER"
    docker cp liveclip-postgres:/tmp/llm_calls.csv llm_calls.csv
    Compress-Archive -Path data\\stream\\llm_cache -DestinationPath llm_cache.zip

Run:
    .venv/Scripts/python.exe stream/llm_cost.py check --calls llm_calls.csv --cache llm_cache.zip [--stream-id ID]
    .venv/Scripts/python.exe stream/llm_cost.py check --cache llm_cache.zip --from "2026-11-29 18:49" --to "2026-11-30 01:14"
    .venv/Scripts/python.exe stream/llm_cost.py check --pg-dsn postgresql://liveclip:liveclip@localhost:15432/liveclip \\
        --cache data/stream/llm_cache --stream-id <stream_id> --out data/stream/report/<stream_id>/llm_cost.txt
    .venv/Scripts/python.exe stream/llm_cost.py fix --pg-dsn postgresql://liveclip:liveclip@localhost:15432/liveclip \\
        --cache data/stream/llm_cache [--apply]
--from/--to are compared with the file write time as the machine that made the folder/zip saw it (Vietnam time for
a zip made in Vietnam).
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import json
import os
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
import common  # noqa: E402
import llm_gate  # noqa: E402

# llm_gate.COST_PER_M before 8/12 (only the rows that changed); a logged cost equal to this price is an old-table cost
OLD_COST_PER_M: dict[str, tuple[float, float]] = {
    "gemini-3-flash-preview": (0.15, 0.60),
    "claude-sonnet-5": (3.00, 15.00),
}


def old_cost(model: str, tokens_in: int, tokens_out: int) -> float | None:
    m = (model or "").lower()
    for pat, (cin, cout) in OLD_COST_PER_M.items():
        if pat in m:
            return round((tokens_in * cin + tokens_out * cout) / 1_000_000.0, 6)
    return None


def is_old_price(row: dict) -> bool:
    oc = old_cost(row["model"], row["tokens_in"], row["tokens_out"])
    return oc is not None and row["cost_usd"] is not None and abs(row["cost_usd"] - oc) < 2e-6


def _num(v, cast):
    return cast(v) if v not in (None, "") else None


def load_calls(path: Path) -> list[dict]:
    """llm_calls rows from a CSV export (psql \\copy ... WITH CSV HEADER)."""
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows.append({"id": _num(r.get("id"), int), "stream_id": r.get("stream_id") or "", "job": r["job"],
                         "provider": r.get("provider") or "", "model": r.get("model") or "",
                         "tokens_in": _num(r.get("tokens_in"), int) or 0,
                         "tokens_out": _num(r.get("tokens_out"), int) or 0,
                         "cost_usd": _num(r.get("cost_usd"), float), "seconds": _num(r.get("seconds"), float) or 0.0,
                         "error": r.get("error") or "", "at": r.get("at") or ""})
    return rows


def _cache_entry(name: str, raw: bytes, when: dt.datetime) -> dict | None:
    try:
        data = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None
    u = data.get("usage") or {}
    base = name.replace("\\", "/").rsplit("/", 1)[-1]  # Compress-Archive (PowerShell 5.1) may write "llm_cache\x.json"
    return {"file": name, "job": base.rsplit("_", 1)[0], "model": data.get("model") or "",
            "tokens_in": int(u.get("prompt_tokens") or 0), "tokens_out": int(u.get("completion_tokens") or 0),
            "billed": llm_gate.reported_cost(u), "time": when}


def load_cache(path: Path) -> list[dict]:
    """Cached answers from a data/stream/llm_cache folder or a .zip of it; time = file write time (local, naive)."""
    out = []
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            for zi in zf.infolist():
                if zi.filename.endswith(".json") and not zi.is_dir():
                    e = _cache_entry(zi.filename, zf.read(zi), dt.datetime(*zi.date_time))
                    if e:
                        out.append(e)
    else:
        for p in sorted(path.glob("*.json")):
            e = _cache_entry(p.name, p.read_bytes(), dt.datetime.fromtimestamp(p.stat().st_mtime))
            if e:
                out.append(e)
    return out


def match_cache(rows: list[dict], cache: list[dict]) -> dict[int, dict]:
    """Row index -> its cache file, matched by (job, tokens in, tokens out); each file used once."""
    pool: dict[tuple, list[dict]] = collections.defaultdict(list)
    for e in cache:
        pool[e["job"], e["tokens_in"], e["tokens_out"]].append(e)
    out = {}
    for i, r in enumerate(rows):
        if r["error"]:
            continue
        cand = pool.get((r["job"], r["tokens_in"], r["tokens_out"]))
        if cand:
            out[i] = cand.pop(0)
    return out


def corrected_cost(row: dict, hit: dict | None) -> float:
    """Billed cost of the matched cache file if any, else today's table."""
    if hit and hit["billed"] is not None:
        return hit["billed"]
    return llm_gate.estimate_cost(row["model"], row["tokens_in"], row["tokens_out"])


def report_calls(rows: list[dict], cache: list[dict]) -> dict[str, dict]:
    hits = match_cache(rows, cache)
    by_job: dict[str, dict] = collections.defaultdict(lambda: collections.Counter())
    for i, r in enumerate(rows):
        a = by_job[r["job"]]
        a["calls"] += 1
        if r["error"]:
            a["errors"] += 1
            continue
        a["tokens_in"] += r["tokens_in"]
        a["tokens_out"] += r["tokens_out"]
        a["logged"] += r["cost_usd"] or 0.0
        a["old_rows"] += is_old_price(r)
        a["table"] += llm_gate.estimate_cost(r["model"], r["tokens_in"], r["tokens_out"])
        if i in hits:
            a["matched"] += 1
            a["billed"] += hits[i]["billed"] or 0.0
        a["best"] += corrected_cost(r, hits.get(i))
    tot = collections.Counter()
    print(f"{'job':11s} {'calls':>5s} {'err':>3s} {'tok in':>10s} {'tok out':>9s} {'logged':>8s} {'old-price':>9s} "
          f"{'table now':>9s} {'cache':>9s} {'billed':>8s} {'corrected':>9s}")
    for job in sorted(by_job):
        a = by_job[job]
        tot.update(a)
        ok = a["calls"] - a["errors"]
        print(f"{job:11s} {a['calls']:5d} {a['errors']:3d} {a['tokens_in']:10,d} {a['tokens_out']:9,d} "
              f"{a['logged']:8.3f} {a['old_rows']:4d}/{ok:<4d} {a['table']:9.3f} {a['matched']:4d}/{ok:<4d} "
              f"{a['billed']:8.3f} {a['best']:9.3f}")
    ok = tot["calls"] - tot["errors"]
    print(f"{'total':11s} {tot['calls']:5d} {tot['errors']:3d} {tot['tokens_in']:10,d} {tot['tokens_out']:9,d} "
          f"{tot['logged']:8.3f} {tot['old_rows']:4d}/{ok:<4d} {tot['table']:9.3f} {tot['matched']:4d}/{ok:<4d} "
          f"{tot['billed']:8.3f} {tot['best']:9.3f}")
    print("USD. logged = cost_usd in llm_calls (what the web shows); old-price = rows whose cost is the pre-8/12 table; "
          "table now = tokens x llm_gate.COST_PER_M; cache = rows matched to a cache file; billed = usage.cost of "
          "those files; corrected = billed when matched, else table now.")
    return by_job


def report_cache(cache: list[dict]) -> None:
    by_job: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for e in cache:
        a = by_job[e["job"]]
        a["files"] += 1
        a["tokens_in"] += e["tokens_in"]
        a["tokens_out"] += e["tokens_out"]
        a["with_cost"] += e["billed"] is not None
        a["billed"] += e["billed"] or 0.0
        a["old"] += old_cost(e["model"], e["tokens_in"], e["tokens_out"]) or 0.0
    tot = collections.Counter()
    print(f"{'job':11s} {'files':>5s} {'tok in':>10s} {'tok out':>9s} {'billed':>8s} {'old table':>9s}")
    for job in sorted(by_job):
        a = by_job[job]
        tot.update(a)
        print(f"{job:11s} {a['files']:5d} {a['tokens_in']:10,d} {a['tokens_out']:9,d} {a['billed']:8.3f} {a['old']:9.3f}")
    print(f"{'total':11s} {tot['files']:5d} {tot['tokens_in']:10,d} {tot['tokens_out']:9,d} {tot['billed']:8.3f} "
          f"{tot['old']:9.3f}")
    if tot["files"] != tot["with_cost"]:
        print(f"{tot['files'] - tot['with_cost']} files carry no usage.cost (not the Kaggle proxy): billed counts 0")
    print("USD. billed = usage.cost the proxy returned; old table = what llm_calls logged for the same tokens before 8/12.")


def _when(s: str | None) -> dt.datetime | None:
    return dt.datetime.fromisoformat(s) if s else None


PG_COLS = ["id", "stream_id", "job", "provider", "model", "tokens_in", "tokens_out", "cost_usd", "seconds", "error",
           "at"]


def pg_rows(conn) -> list[dict]:
    with conn.cursor() as cur:
        cur.execute("SELECT id, stream_id, job, provider, model, tokens_in, tokens_out, cost_usd, seconds, "
                    "COALESCE(error, ''), at FROM llm_calls ORDER BY id")
        return [dict(zip(PG_COLS, r)) for r in cur.fetchall()]


class _Tee:
    """Print to the console and keep a copy (check --out)."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def cmd_check(args) -> None:
    if getattr(args, "out", None):
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            real, sys.stdout = sys.stdout, _Tee(sys.stdout, f)
            try:
                _check(args)
            finally:
                sys.stdout = real
        print(f"-> {out}")
        return
    _check(args)


def _check(args) -> None:
    cache = load_cache(Path(args.cache)) if args.cache else []
    if args.calls and getattr(args, "pg_dsn", None):
        sys.exit("give --calls or --pg-dsn, not both")
    if args.calls or getattr(args, "pg_dsn", None):
        if args.calls:
            rows = load_calls(Path(args.calls))
        else:  # 8/12: straight from Postgres (Airflow online_session, one stream)
            conn = common.get_pg_conn(args.pg_dsn)
            try:
                rows = pg_rows(conn)
            finally:
                conn.close()
        if args.stream_id:
            rows = [r for r in rows if args.stream_id in r["stream_id"]]
        streams = collections.Counter(r["stream_id"] for r in rows)
        print(f"{len(rows)} llm_calls rows in {len(streams)} stream(s)"
              + (f" matching '{args.stream_id}'" if args.stream_id else "")
              + (f", {len(cache)} cache files" if args.cache else ""))
        for sid, n in streams.most_common(10):
            print(f"  {n:5d}  {sid}")
        if not rows:
            print("No LLM call was sent for this stream. With --cache (J2/J3 in run_spark_jobs.sh) an answer already "
                  "in data/stream/llm_cache is reused and never logged, so a replay of a session that ran before "
                  "costs 0 USD here.")
            return
        report_calls(rows, cache)
        return
    if not args.cache:
        sys.exit("give --calls, --pg-dsn and/or --cache")
    t0, t1 = _when(args.time_from), _when(args.time_to)
    sel = [e for e in cache if (t0 is None or e["time"] >= t0) and (t1 is None or e["time"] <= t1)]
    if sel:
        print(f"{len(sel)}/{len(cache)} cache files written {min(e['time'] for e in sel)} .. "
              f"{max(e['time'] for e in sel)}")
    else:
        print(f"0/{len(cache)} cache files in that time range")
    report_cache(sel)


def cmd_fix(args) -> None:
    cache = load_cache(Path(args.cache)) if args.cache else []
    conn = common.get_pg_conn(args.pg_dsn, autocommit=False)
    rows = pg_rows(conn)
    hits = match_cache(rows, cache)
    todo = [(i, r) for i, r in enumerate(rows) if not r["error"] and is_old_price(r)]
    per_stream: dict[str, list[float]] = collections.defaultdict(lambda: [0.0, 0.0, 0])
    updates = []
    for i, r in todo:
        new = corrected_cost(r, hits.get(i))
        s = per_stream[r["stream_id"]]
        s[0] += r["cost_usd"] or 0.0
        s[1] += new
        s[2] += 1
        updates.append((round(new, 6), r["id"]))
    print(f"{len(rows)} llm_calls rows, {len(todo)} carry the old-table price, {sum(i in hits for i, _ in todo)} of "
          f"them matched to a cache file ({len(cache)} files)")
    for sid, (old, new, n) in sorted(per_stream.items(), key=lambda kv: -kv[1][1]):
        print(f"  {sid[:70]:70s} {n:4d} rows  {old:7.3f} -> {new:7.3f} USD")
    if not args.apply:
        print("dry run: add --apply to write these costs")
        conn.rollback()
        conn.close()
        return
    with conn.cursor() as cur:
        cur.executemany("UPDATE llm_calls SET cost_usd = %s WHERE id = %s", updates)
    conn.commit()
    conn.close()
    print(f"updated {len(updates)} rows")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="report logged vs billed LLM cost from an llm_calls CSV and/or the LLM cache")
    c.add_argument("--calls", help="llm_calls CSV export")
    c.add_argument("--cache", help="data/stream/llm_cache folder or a .zip of it")
    c.add_argument("--stream-id", help="keep llm_calls rows whose stream_id contains this text")
    c.add_argument("--from", dest="time_from", help='cache-only: first file write time, e.g. "2026-11-29 18:49"')
    c.add_argument("--to", dest="time_to", help="cache-only: last file write time")
    c.add_argument("--pg-dsn", help="read llm_calls from this Postgres instead of --calls (e.g. inside Docker: "
                   "postgresql://liveclip:liveclip@postgres:5432/liveclip)")
    c.add_argument("--out", help="also write the report to this file")
    c.set_defaults(fn=cmd_check)
    f = sub.add_parser("fix", help="rewrite old-table costs in Postgres llm_calls (dry run unless --apply)")
    f.add_argument("--pg-dsn", default=common.POSTGRES_DSN)
    f.add_argument("--cache", help="data/stream/llm_cache folder or a .zip of it (exact billed cost)")
    f.add_argument("--apply", action="store_true")
    f.set_defaults(fn=cmd_fix)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args.fn(args)


if __name__ == "__main__":
    main()
