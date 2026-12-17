"""stream/llm_cost.py without Postgres or network (8/12).

Checks:
  - a logged cost equal to the pre-8/12 table is recognised (Gemini 3 Flash 0.15/0.60), a billed cost is not
  - llm_calls rows are matched to cache files by (job, tokens in, tokens out), each file once; error rows never match
  - corrected cost = usage.cost of the matched file, else today's llm_gate table; the cache reads the same from a
    folder and from a .zip of it
  - fix: dry run writes nothing; --apply rewrites only old-table rows, with the billed cost when a file matches

Run:
    .venv/Scripts/python.exe stream/test_llm_cost.py
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
import llm_cost  # noqa: E402
import llm_gate  # noqa: E402

GEM = "google/gemini-3-flash-preview"


def answer(tin: int, tout: int, nano_in: int, nano_out: int) -> dict:
    return {"model": GEM, "choices": [{"message": {"content": "{}"}}],
            "usage": {"prompt_tokens": tin, "completion_tokens": tout,
                      "cost": {"input_tokens_cost_nanodollars": nano_in, "output_tokens_cost_nanodollars": nano_out}}}


def make_cache(folder: Path) -> None:
    folder.mkdir(parents=True)
    # card: billed exactly 0.50/3.00; segment: proxy billed less on input (repeated prompt), so table != billed
    (folder / "card_aaaa.json").write_text(json.dumps(answer(2301, 1964, 1150500, 5892000)), encoding="utf-8")
    (folder / "segment_bbbb.json").write_text(json.dumps(answer(6000, 900, 1200000, 2700000)), encoding="utf-8")
    (folder / "clip_judge_cccc.json").write_text(json.dumps(answer(1400, 250, 700000, 750000)), encoding="utf-8")


def rows() -> list[dict]:
    def row(i, job, tin, tout, err=""):
        return {"id": i, "stream_id": "room_1", "job": job, "provider": "kaggle5", "model": "gemini-3-flash-preview",
                "tokens_in": tin, "tokens_out": tout, "cost_usd": 0.0 if err else llm_cost.old_cost(GEM, tin, tout),
                "seconds": 1.0, "error": err, "at": "2026-11-29 12:00:00+00"}
    return [row(1, "card", 2301, 1964), row(2, "segment", 6000, 900), row(3, "segment", 5000, 1000),
            row(4, "clip_judge", 1400, 250, err="HTTP 503"), row(5, "clip_judge", 1400, 250)]


def test_old_price_and_match() -> None:
    rs = rows()
    assert llm_cost.is_old_price(rs[0])
    assert not llm_cost.is_old_price({**rs[0], "cost_usd": 0.007042}), "billed cost taken for old-table cost"
    with tempfile.TemporaryDirectory() as td:
        make_cache(Path(td) / "llm_cache")
        cache = llm_cost.load_cache(Path(td) / "llm_cache")
        hits = llm_cost.match_cache(rs, cache)
        assert sorted(hits) == [0, 1, 4], hits  # row 3 has no file, row 4 is an error (its file goes to row 5)
        with redirect_stdout(io.StringIO()):
            by_job = llm_cost.report_calls(rs, cache)
        assert abs(by_job["card"]["billed"] - 0.0070425) < 1e-6, by_job["card"]
        seg_best = 0.0039 + llm_gate.estimate_cost(GEM, 5000, 1000)
        assert abs(by_job["segment"]["best"] - seg_best) < 1e-6, by_job["segment"]
        assert by_job["segment"]["matched"] == 1 and by_job["clip_judge"]["errors"] == 1
        assert by_job["card"]["old_rows"] == 1 and by_job["segment"]["old_rows"] == 2

        zpath = Path(shutil.make_archive(str(Path(td) / "llm_cache"), "zip", Path(td) / "llm_cache"))
        zc = llm_cost.load_cache(zpath)
        key = lambda e: (e["job"], e["tokens_in"], e["tokens_out"], e["billed"])  # noqa: E731
        assert sorted(map(key, zc)) == sorted(map(key, cache)), (zc, cache)
        assert all(e["time"].year >= 2026 for e in zc)
    print("  [PASS] old-table cost recognised; rows matched to cache by job + tokens; folder and zip read the same")


def test_csv_roundtrip() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "llm_calls.csv"
        with open(p, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows()[0]))
            w.writeheader()
            for r in rows():
                w.writerow({**r, "error": r["error"] or ""})
        back = llm_cost.load_calls(p)
        assert [(r["job"], r["tokens_in"], r["tokens_out"], r["error"]) for r in back] == \
               [(r["job"], r["tokens_in"], r["tokens_out"], r["error"]) for r in rows()]
        assert llm_cost.is_old_price(back[0])
    print("  [PASS] llm_calls CSV export read back")


class FakeCursor:
    def __init__(self, conn):
        self.conn = conn

    def execute(self, sql, params=None):
        self.conn.sql.append(sql)

    def fetchall(self):
        cols = ["id", "stream_id", "job", "provider", "model", "tokens_in", "tokens_out", "cost_usd", "seconds",
                "error", "at"]
        return [tuple(r[c] for c in cols) for r in rows()]

    def executemany(self, sql, params):
        self.conn.updates.extend(params)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeConn:
    def __init__(self):
        self.sql, self.updates, self.committed = [], [], False

    def cursor(self):
        return FakeCursor(self)

    def commit(self):
        self.committed = True

    def rollback(self):
        pass

    def close(self):
        pass


def test_fix() -> None:
    with tempfile.TemporaryDirectory() as td:
        make_cache(Path(td) / "llm_cache")
        for apply in (False, True):
            conn = FakeConn()
            llm_cost.common.get_pg_conn = lambda *_a, **_k: conn
            args = argparse.Namespace(pg_dsn="x", cache=str(Path(td) / "llm_cache"), apply=apply)
            with redirect_stdout(io.StringIO()):
                llm_cost.cmd_fix(args)
            if not apply:
                assert conn.updates == [] and not conn.committed
                continue
            got = dict((i, c) for c, i in conn.updates)
            assert sorted(got) == [1, 2, 3, 5], got  # row 4 is an error row
            assert abs(got[1] - 0.0070425) < 1e-6, got
            assert abs(got[2] - 0.0039) < 1e-6 and abs(got[5] - 0.00145) < 1e-6, got
            assert abs(got[3] - llm_gate.estimate_cost(GEM, 5000, 1000)) < 1e-6, got
            assert conn.committed
    print("  [PASS] fix: dry run writes nothing; --apply rewrites old-table rows with billed or table cost")


def test_check_pg_out() -> None:
    """check --pg-dsn reads llm_calls from Postgres, keeps one stream, and --out writes the same report to a file;
    a stream with no rows (every answer from the replay cache) says so instead of an empty table."""
    with tempfile.TemporaryDirectory() as td:
        make_cache(Path(td) / "llm_cache")
        llm_cost.common.get_pg_conn = lambda *_a, **_k: FakeConn()
        out = Path(td) / "report" / "llm_cost.txt"
        args = argparse.Namespace(calls=None, pg_dsn="x", cache=str(Path(td) / "llm_cache"), stream_id="room_1",
                                  time_from=None, time_to=None, out=str(out))
        buf = io.StringIO()
        with redirect_stdout(buf):
            llm_cost.cmd_check(args)
        text = out.read_text(encoding="utf-8")
        assert "5 llm_calls rows in 1 stream(s)" in text and "card" in text, text
        assert text in buf.getvalue(), "console and file differ"
        args.stream_id, args.out = "room_2__af120000", None
        buf = io.StringIO()
        with redirect_stdout(buf):
            llm_cost.cmd_check(args)
        assert "0 llm_calls rows" in buf.getvalue() and "costs 0 USD" in buf.getvalue(), buf.getvalue()
    print("  [PASS] check --pg-dsn: rows of one stream from Postgres, report also written by --out; "
          "no rows -> cache note")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    test_old_price_and_match()
    test_csv_roundtrip()
    test_fix()
    test_check_pg_out()
    print("ALL LLM COST TESTS PASSED")
