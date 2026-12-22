"""v2 alerts (22/12): one place that builds and stores `alerts` rows, shared by every service that raises one.

A service calls `make_alert`, then `upsert_alerts` (Postgres first, the page reads it there), then sends the same
row to `live.alerts`. Calling again with the same `alert_id` updates the alert; `emitted_at` keeps its first value.
"""
from __future__ import annotations

import json
from typing import Any

KINDS = ("tu_cam", "cau_hoi", "xem_tut", "hinh_tinh", "thieu_sang", "nhip")
STATES = ("nghi_ngo", "xac_nhan", "huy", "xong")
COLS = ["stream_id", "alert_id", "kind", "state", "severity", "t", "t_end", "title", "suggest", "evidence", "source",
        "ts_wall"]


def make_alert(stream_id: str, kind: str, key: str, t: float, title: str, source: str, *, state: str = "xac_nhan",
               severity: int = 2, t_end: float | None = None, suggest: str = "", evidence: dict | None = None,
               ts_wall: float | None = None) -> dict[str, Any]:
    """`key` names the thing the alert is about; with `t` it gives the same alert_id after a service restart."""
    if kind not in KINDS or state not in STATES or severity not in (1, 2, 3):
        raise ValueError(f"bad alert: kind={kind} state={state} severity={severity}")
    return {"stream_id": stream_id, "alert_id": f"{kind}:{key}:{int(t)}", "kind": kind, "state": state,
            "severity": severity, "t": round(float(t), 3), "t_end": t_end, "title": title, "suggest": suggest,
            "evidence": evidence or {}, "source": source, "ts_wall": ts_wall}


UPSERT = (
    f"INSERT INTO alerts ({', '.join(COLS)}) VALUES ({', '.join('%s::jsonb' if c == 'evidence' else '%s' for c in COLS)}) "
    "ON CONFLICT (stream_id, alert_id) DO UPDATE SET "
    + ", ".join(f"{c} = EXCLUDED.{c}" for c in COLS if c not in ("stream_id", "alert_id", "kind", "ts_wall"))
    + ", updated_at = NOW()"
)


def upsert_alerts(conn, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with conn.cursor() as cur:
        cur.executemany(UPSERT, [tuple(json.dumps(r[c], ensure_ascii=False) if c == "evidence" else r[c] for c in COLS)
                                 for r in rows])
