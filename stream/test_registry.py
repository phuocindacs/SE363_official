"""stream/registry.py without Postgres (8/12).

Checks:
  - cv_metrics reads the F/50 row that `model/stack.py cv` writes (same f-strings as cmd_cv)
  - add: inserts inactive, copies params from the active row of the same name when --params is not given, refuses a
    path that does not exist
  - activate: one UPDATE that leaves only the chosen version active; an unknown version exits without writing

Run:
    .venv/Scripts/python.exe stream/test_registry.py
"""
from __future__ import annotations

import io
import json
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
import registry  # noqa: E402

ROWS = [
    ("stack_g3", "stackF50@20261125_0105", "lightgbm", "model/stack_g3.json", {"set": "F", "rounds": 50},
     {"test_macro_f1": 0.815}, True, "2026-11-27 12:00:00+00"),
    ("stack_g3", "stackF50@af_old", "lightgbm", "data/x.json", {}, {}, False, "2026-12-01 12:00:00+00"),
]


class FakeCursor:
    def __init__(self, conn):
        self.conn = conn

    def execute(self, sql, params=None):
        self.conn.sql.append((" ".join(sql.split()), params))

    def fetchall(self):
        return [r for r in ROWS if self.conn.sql[-1][1] in ((), (r[0],))]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeConn:
    def __init__(self):
        self.sql, self.committed, self.rolled_back = [], False, False

    def cursor(self):
        return FakeCursor(self)

    def commit(self):
        self.committed = True

    def rollback(self):
        self.rolled_back = True

    def close(self):
        pass


def cv_text() -> str:
    m, base, lo, hi = 0.8123, 0.7991, 0.005, 0.022
    return "\n".join([
        "== Stacking CV (leave one shop out, 12 shops, 12345 sentences train + dev), run af_x",
        f"PhoBERT out-of-fold argmax: macro-F1 {base:.3f} | BAN 0.80",
        "", "| set | rounds | features | macro-F1 | minus PhoBERT [95% CI by session] | per class |", "|---|---|---|---|---|---|",
        f"| A | 50 | 3 | {0.8:.3f} | {0.8 - base:+.3f} [{-0.01:+.3f}, {0.01:+.3f}] | x |",
        f"| F | 50 | 37 | {m:.3f} | {m - base:+.3f} [{lo:+.3f}, {hi:+.3f}] | x |",
        "", "Best on train CV: set F, 50 rounds, macro-F1 0.812"]) + "\n"


def run(argv, conn) -> str:
    registry.common.get_pg_conn = lambda *_a, **_k: conn
    buf = io.StringIO()
    with redirect_stdout(buf):
        registry.main(argv)
    return buf.getvalue()


def test_cv_metrics() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "cv.md"
        p.write_text(cv_text(), encoding="utf-8")
        got = registry.cv_metrics(p)
        assert got["cv_macro_f1"] == 0.812 and got["cv_minus_phobert"] == 0.013, got
        assert got["cv_minus_phobert_ci"] == [0.005, 0.022] and got["cv_phobert_oof_macro_f1"] == 0.799, got
    print(f"  [PASS] cv_metrics: {got['cv_macro_f1']} ({got['cv_minus_phobert']:+} vs PhoBERT)")


def test_add_and_activate() -> None:
    with tempfile.TemporaryDirectory() as td:
        cv = Path(td) / "cv.md"
        cv.write_text(cv_text(), encoding="utf-8")
        conn = FakeConn()
        run(["add", "--name", "stack_g3", "--kind", "lightgbm", "--version", "stackF50@af_new",
             "--path", "model/stack_g3.json", "--metrics-from-cv", str(cv)], conn)
        ins = [p for s, p in conn.sql if s.startswith("INSERT INTO model_registry")]
        assert len(ins) == 1 and conn.committed, conn.sql
        name, ver, kind, path, params, metrics = ins[0]
        assert (name, ver, kind, path) == ("stack_g3", "stackF50@af_new", "lightgbm", "model/stack_g3.json")
        assert json.loads(params) == {"set": "F", "rounds": 50}, "params not copied from the active row"
        assert json.loads(metrics)["cv_macro_f1"] == 0.812
        assert "FALSE" in [s for s, _ in conn.sql if s.startswith("INSERT")][0]

        try:
            run(["add", "--name", "stack_g3", "--kind", "lightgbm", "--version", "v", "--path", "no/such.json"],
                FakeConn())
            raise AssertionError("missing path accepted")
        except SystemExit:
            pass

    conn = FakeConn()
    run(["activate", "--name", "stack_g3", "--version", "stackF50@af_old"], conn)
    upd = [(s, p) for s, p in conn.sql if s.startswith("UPDATE model_registry")]
    assert upd == [("UPDATE model_registry SET active = (version = %s) WHERE name = %s",
                    ("stackF50@af_old", "stack_g3"))] and conn.committed, conn.sql
    conn = FakeConn()
    try:
        run(["activate", "--name", "stack_g3", "--version", "nope"], conn)
        raise AssertionError("unknown version activated")
    except SystemExit:
        pass
    assert not any(s.startswith("UPDATE") for s, _ in conn.sql) and not conn.committed
    print("  [PASS] add: inactive, params from the active row, CV metrics; activate: one row left active")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    test_cv_metrics()
    test_add_and_activate()
    print("ALL REGISTRY TESTS PASSED")
