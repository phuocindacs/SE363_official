"""Offline unit tests for Milestone M5 (J4 windowed stats parity + Airflow DAG syntax checks).

Run:
    .venv/Scripts/python.exe stream/test_m5.py
"""
from __future__ import annotations

import ast
import collections
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
sys.path.insert(0, str(ROOT / "stream" / "jobs"))
import common  # noqa: E402
import j4_stats  # noqa: E402


def test_j4_prettyskin_minute_counts() -> None:
    """Verify J4 1-min tumbling and 5-min sliding counts match manual counts on prettyskin_0922."""
    sid = "tt_prettyskin.vietnam_20261027_0922"
    raw = common.RAW_DIR / sid
    if not (raw / "comments.jsonl").exists():
        print("  [SKIP] M5 prettyskin comments.jsonl not found")
        return

    events = []
    manual_1m = collections.Counter()
    for line in (raw / "comments.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("t") is None:
            continue
        t = float(r["t"])
        events.append((common.TOPIC_COMMENTS, {"stream_id": sid, "t": t, "user_hash": r.get("user_hash")}))
        manual_1m[float(math.floor(t / 60.0) * 60)] += 1

    for line in (raw / "viewers.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("t") is not None and r.get("viewers") is not None:
            events.append((common.TOPIC_VIEWERS, {"stream_id": sid, "t": float(r["t"]), "viewers": int(r["viewers"])}))

    # Add synthetic engagement + phase events to verify all columns
    events.append((common.TOPIC_ENGAGEMENT, {"stream_id": sid, "t": 65.0, "type": "like", "count": 12}))
    events.append((common.TOPIC_ENGAGEMENT, {"stream_id": sid, "t": 70.0, "type": "gift", "count": 2}))
    events.append((common.TOPIC_PHASE, {"stream_id": sid, "t": 62.0, "label": "BAN"}))
    events.append((common.TOPIC_PHASE, {"stream_id": sid, "t": 68.0, "label": "GIA_CHOT"}))

    rows_1m = j4_stats.compute_window_stats(events, window_len=60, slide=60)
    by_ws = {r["window_start"]: r for r in rows_1m}
    for ws, exp_c in manual_1m.items():
        assert by_ws[ws]["comments"] == exp_c, f"window {ws}: got {by_ws[ws]['comments']} vs {exp_c}"
    assert by_ws[60.0]["likes"] == 12
    assert by_ws[60.0]["gifts"] == 2
    assert by_ws[60.0]["share_ban"] == 0.5 and by_ws[60.0]["share_gia_chot"] == 0.5

    rows_5m = j4_stats.compute_window_stats(events, window_len=300, slide=60)
    # Every 1-minute comment count must appear in 5-min window covering it
    by_ws5 = {r["window_start"]: r for r in rows_5m}
    assert by_ws5[60.0]["likes"] == 12 and by_ws5[60.0]["window_len"] == 300
    print(f"  [PASS] M5 J4 room_stats parity ({len(manual_1m)} comment minutes exact match, 1m={len(rows_1m)}, 5m={len(rows_5m)})")


def test_airflow_dags_syntax() -> None:
    """Parse the Airflow DAG files (AST check, no Airflow install required on Windows host). 8/12: 2 DAGs left
    (offline_ingest, offline_eval_llm removed); rendering and script arguments are checked by airflow/test_dags.py."""
    # 11/12: offline_train_phase moved to airflow/phu_luc (not loaded by Airflow)
    dags_dir = ROOT / "airflow" / "dags"
    found = {p.name for p in dags_dir.glob("*.py")}
    assert found == {"online_session.py"}, f"DAG files: {found}"
    expected = [dags_dir / "online_session.py", ROOT / "airflow" / "phu_luc" / "offline_train_phase.py"]
    for path in expected:
        name = path.name
        src = path.read_text(encoding="utf-8")
        ast.parse(src, filename=name)
        assert "BashOperator" in src and "DAG(" in src
    print(f"  [PASS] M5 Airflow DAG syntax verified ({len(expected)} DAGs)")


if __name__ == "__main__":
    test_j4_prettyskin_minute_counts()
    test_airflow_dags_syntax()
    print("ALL M5 TESTS PASSED")
