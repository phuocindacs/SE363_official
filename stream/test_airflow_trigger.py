"""Offline test of stream/airflow_trigger.py (8/12): no Kafka, no Airflow; the CLI call is a fake.

  - an end event triggers online_session once, with replay=false, the room's stream id and a fixed run id
  - start events, rooms the DAG replays itself (__af) and repeated end events trigger nothing more
  - "already exists" from Airflow counts as done; another failure is tried again after RETRY_S, at most MAX_TRIES

    .venv/Scripts/python.exe stream/test_airflow_trigger.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import airflow_trigger as at  # noqa: E402


class FakeCli:
    def __init__(self, answers):
        self.answers, self.calls = list(answers), []

    def __call__(self, cmd):
        self.calls.append(cmd)
        return self.answers.pop(0) if self.answers else (0, "ok")


def conf_of(cmd):
    return json.loads(cmd[cmd.index("--conf") + 1])


def test_end_triggers_once():
    cli = FakeCli([(0, "Created <DagRun online_session")])
    t = at.Trigger(push_drive=True, timeout_min=180, run=cli, clock=lambda: 0.0)
    sid = "tt_cerave.vietnam_official_20261208_2030"
    t.on_event({"event": "start"}, sid)
    assert not cli.calls, "start must not trigger"
    t.on_event({"event": "end"}, sid)
    t.on_event({"event": "end"}, sid)  # read twice
    assert len(cli.calls) == 1, cli.calls
    cmd = cli.calls[0]
    assert cmd[:4] == ["airflow", "dags", "trigger", "online_session"], cmd
    assert cmd[cmd.index("--run-id") + 1] == "room_end__" + sid
    assert conf_of(cmd) == {"stream_id": sid, "replay": False, "timeout_min": 180, "push_drive": True,
                            "push_video": True}
    assert t.done == [sid] and not t.pending
    print("  [PASS] end event -> one trigger, replay=false, fixed run id")


def test_skips_dag_replays_and_bad_ids():
    cli = FakeCli([])
    t = at.Trigger(push_drive=False, timeout_min=60, run=cli, clock=lambda: 0.0)
    t.on_event({"event": "end"}, "tt_prettyskin.vietnam_20261027_0922__af20261208t120000")
    t.on_event({"event": "end"}, "")
    assert not cli.calls
    assert at.run_id_for("tt_x y/z") == "room_end__tt_x-y-z"
    print("  [PASS] DAG's own replays and empty ids skipped; run id sanitized")


def test_already_exists_and_retry():
    now = {"t": 0.0}
    cli = FakeCli([(1, "DagRun with run_id room_end__a already exists"),
                   (1, "OperationalError: no such table: dag"), (0, "ok")])
    t = at.Trigger(push_drive=False, timeout_min=60, run=cli, clock=lambda: now["t"])
    t.on_event({"event": "end"}, "a")
    assert t.done == ["a"], "already exists counts as done"
    t.on_event({"event": "end"}, "b")
    assert "b" in t.pending and len(cli.calls) == 2
    t.tick()
    assert len(cli.calls) == 2, "no retry before RETRY_S"
    now["t"] = at.RETRY_S + 1
    t.tick()
    assert len(cli.calls) == 3 and t.done == ["a", "b"] and not t.pending
    cli2 = FakeCli([(1, "boom")] * (at.MAX_TRIES + 5))
    t2 = at.Trigger(push_drive=False, timeout_min=60, run=cli2, clock=lambda: now["t"])
    t2.on_event({"event": "end"}, "c")
    for _ in range(at.MAX_TRIES + 3):
        now["t"] += at.RETRY_S + 1
        t2.tick()
    assert len(cli2.calls) == at.MAX_TRIES and not t2.pending and not t2.done
    print("  [PASS] 'already exists' = done; failures retried after RETRY_S, give up after MAX_TRIES")


if __name__ == "__main__":
    test_end_triggers_once()
    test_skips_dag_replays_and_bad_ids()
    test_already_exists_and_retry()
    print("ALL AIRFLOW TRIGGER TESTS PASSED")
