"""Start the Airflow DAG `online_session` by itself when a room ends (8/12).

Runs inside the airflow container next to `airflow standalone` (docker/compose.yml starts both; log in
data/stream/logs/airflow_trigger.log). It listens to `live.sessions` and, for every {"event": "end"} of a room
(live link, video file opened from the web page, or a replay started by hand), runs

    airflow dags trigger online_session --run-id room_end__<stream_id> \
        --conf '{"stream_id": "<stream_id>", "replay": false, "timeout_min": 180, "push_drive": <...>,
                "push_video": <...>}'

so the report (bang.md/csv, clips.csv), the LLM cost check and, with LIVECLIP_AUTO_PUSH_DRIVE=1, the copy of the report
and the exported clips to gdrive:LiveClip/online/<stream_id>/ (plus the full video, LIVECLIP_AUTO_PUSH_VIDEO) happen without anyone pressing a button. The DAG waits
until every product is final and every clip is exported, then writes the report.

The run id is fixed per room, so Airflow itself refuses a second run for the same room (an end event read twice, a
restart of this watcher): "already exists" counts as done. Skipped: rooms the DAG replays itself (stream id with
"__af": their run is already going) and every room when LIVECLIP_AUTO_REPORT=0. A trigger that fails for another
reason (Airflow still starting) is tried again every 15 s, 20 times.

Env: LIVECLIP_AUTO_REPORT (default 1), LIVECLIP_AUTO_PUSH_DRIVE (default 0), LIVECLIP_AUTO_PUSH_VIDEO (default 1,
needs LIVECLIP_AUTO_PUSH_DRIVE), LIVECLIP_AUTO_TIMEOUT_MIN (default 180).

    $LC_PY stream/airflow_trigger.py                 # inside the airflow container (compose does this)
    $LC_PY stream/airflow_trigger.py --dry-run       # print what would be triggered, trigger nothing
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
import common  # noqa: E402

DAG_ID = "online_session"
RETRY_S = 15.0
MAX_TRIES = 20


def env_flag(name: str, default: str) -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def run_id_for(stream_id: str) -> str:
    """Airflow 2.10 run ids allow [A-Za-z0-9_.~:+-] (scheduler.allowed_run_id_pattern)."""
    return "room_end__" + re.sub(r"[^A-Za-z0-9_.~:+-]", "-", stream_id)


def airflow_cli(cmd: list[str]) -> tuple[int, str]:
    """Run the airflow CLI with Airflow's own Python: drop PYTHONPATH so it does not see the repo."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


class Trigger:
    """`on_event` for each live.sessions message, `tick` every loop (retries). `run` is replaceable for tests."""

    def __init__(self, push_drive: bool, timeout_min: int, dry_run: bool = False,
                 run: Callable[[list[str]], tuple[int, str]] = airflow_cli, clock: Callable[[], float] = time.time,
                 push_video: bool = True):
        self.push_video = push_video
        self.push_drive, self.timeout_min, self.dry_run = push_drive, timeout_min, dry_run
        self.run, self.clock = run, clock
        self.pending: dict[str, dict] = {}  # stream_id -> {"tries": n, "next": time}
        self.done: list[str] = []

    def command(self, stream_id: str) -> list[str]:
        conf = {"stream_id": stream_id, "replay": False, "timeout_min": self.timeout_min,
                "push_drive": self.push_drive, "push_video": self.push_video}
        return ["airflow", "dags", "trigger", DAG_ID, "--run-id", run_id_for(stream_id),
                "--conf", json.dumps(conf)]

    def on_event(self, ev: dict, stream_id: str) -> None:
        if ev.get("event") != "end" or not stream_id:
            return
        if "__af" in stream_id:
            print(f"[airflow_trigger] {stream_id}: replayed by the DAG itself, its run is already going", flush=True)
            return
        if stream_id in self.done or stream_id in self.pending:
            return
        self.pending[stream_id] = {"tries": 0, "next": self.clock()}
        self.tick()

    def tick(self) -> None:
        now = self.clock()
        for sid in [s for s, st in self.pending.items() if st["next"] <= now]:
            st = self.pending[sid]
            cmd = self.command(sid)
            if self.dry_run:
                print("[airflow_trigger] would run: " + " ".join(cmd), flush=True)
                self.pending.pop(sid)
                self.done.append(sid)
                continue
            st["tries"] += 1
            code, out = self.run(cmd)
            if code == 0 or "already exists" in out.lower():
                state = "triggered" if code == 0 else "already has a run"
                print(f"[airflow_trigger] {sid}: {state} ({run_id_for(sid)})", flush=True)
                self.pending.pop(sid)
                self.done.append(sid)
            elif st["tries"] >= MAX_TRIES:
                print(f"[airflow_trigger] {sid}: gave up after {st['tries']} tries: {out.strip()[-300:]}", flush=True)
                self.pending.pop(sid)
            else:
                print(f"[airflow_trigger] {sid}: try {st['tries']} failed, again in {RETRY_S:.0f} s: "
                      f"{out.strip()[-200:]}", flush=True)
                st["next"] = now + RETRY_S


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bootstrap", default=common.KAFKA_BOOTSTRAP)
    ap.add_argument("--dry-run", action="store_true", help="print the trigger commands, run nothing")
    args = ap.parse_args()
    if not env_flag("LIVECLIP_AUTO_REPORT", "1"):
        print("[airflow_trigger] LIVECLIP_AUTO_REPORT=0: not watching rooms", flush=True)
        return
    trig = Trigger(push_drive=env_flag("LIVECLIP_AUTO_PUSH_DRIVE", "0"),
                   timeout_min=int(os.environ.get("LIVECLIP_AUTO_TIMEOUT_MIN", "180")), dry_run=args.dry_run,
                   push_video=env_flag("LIVECLIP_AUTO_PUSH_VIDEO", "1"))

    from kafka import KafkaConsumer  # type: ignore
    consumer = None
    while consumer is None:  # Kafka may still be starting with the stack
        try:
            # own group: offsets are kept, so an end event that came while this watcher was down is still handled;
            # the first start reads only new events (no report for every room in the topic's history)
            consumer = KafkaConsumer(
                common.TOPIC_SESSIONS, bootstrap_servers=args.bootstrap, group_id="airflow-trigger",
                auto_offset_reset="latest", enable_auto_commit=True,
                value_deserializer=lambda b: json.loads(b.decode("utf-8")))
        except Exception as e:  # noqa: BLE001
            print(f"[airflow_trigger] Kafka not ready ({e}), again in 10 s", flush=True)
            time.sleep(10)
    print(f"[airflow_trigger] listening on {common.TOPIC_SESSIONS} at {args.bootstrap}; push_drive="
          f"{trig.push_drive}, timeout_min={trig.timeout_min}", flush=True)

    stopping = {"flag": False}

    def on_signal(*_):
        stopping["flag"] = True

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    try:
        while not stopping["flag"]:
            for records in consumer.poll(timeout_ms=1000).values():
                for rec in records:
                    ev = rec.value or {}
                    trig.on_event(ev, ev.get("stream_id") or (rec.key.decode() if rec.key else ""))
            trig.tick()
    finally:
        consumer.close()


if __name__ == "__main__":
    main()
