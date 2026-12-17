"""Start one ASR worker per live room (plan M7 glue, 28/11).

`collect/collect_live.py --kafka <bootstrap>` publishes a `live.sessions` message `{"event": "start", "stream_url": ...,
"video_t0_wall": ...}` when it starts recording a room, and `{"event": "end"}` when the room stops. This launcher
listens to `live.sessions` and, for every live start, runs

    stream/asr_worker.py --stream-id <sid> --url <stream_url> --t0 <video_t0_wall>

as a subprocess (its log in data/stream/logs/asr_<sid>.log), and stops it on the matching end event. Replay sessions
(`source` != "live") are ignored: they already carry sentences.

It also starts an ffmpeg that copies the same stream into HLS (2-second segments, last 30) under
data/stream/hls/<sid>/index.m3u8, so the web page (stream/api/server.py) plays the room a few seconds behind TikTok
(`--no-hls` to skip).

2/12: either child that exits before the room's end event is started again (5 s, then 10, 20, 40, 60 s between tries;
the launcher gives up after 10 runs in a row that each lasted under 30 s). The ASR worker goes on numbering sentences
from data/stream/logs/asr_<sid>.seq.json; the HLS copy appends to its playlist after a discontinuity tag.

    .venv/Scripts/python.exe stream/asr_launcher.py --bootstrap localhost:9094
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
import common  # noqa: E402

DATA = Path(os.environ.get("LIVECLIP_DATA", ROOT / "data"))
LOG_DIR = DATA / "stream" / "logs"
HLS_DIR = DATA / "stream" / "hls"


QUICK_S = 30.0  # a child that dies sooner than this counts as a failed start
RESTART_S = 5.0  # delay before the first restart; doubles after each failed start, up to RESTART_MAX_S
RESTART_MAX_S = 60.0
GIVE_UP = 10  # failed starts in a row before the launcher stops (collect_live opens a new _pN room if the room lives)


def hls_cmd(url: str, out_dir: Path, append: bool = False) -> list[str]:
    sys.path.insert(0, str(ROOT / "video"))
    import frames  # noqa: E402
    # append_list on a restart: segment numbers go on from the old playlist, with #EXT-X-DISCONTINUITY in between,
    # so the page keeps playing instead of re-fetching seg_00000 that now holds other video
    flags = "delete_segments+omit_endlist" + ("+append_list" if append else "")
    # only the first video and audio: TikTok's FLV also carries a data/subtitle stream that HLS cannot mux
    return [frames.find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-i", url, "-map", "0:v:0", "-map", "0:a:0?", "-sn", "-dn",
            # video copied as is; audio re-encoded with the same loudness normalisation as ASR (quiet rooms at night)
            "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-af", "dynaudnorm=f=250:g=15:p=0.9:m=30", "-f", "hls",
            "-hls_time", "2", "-hls_list_size", "30", "-hls_flags", flags,
            "-hls_segment_filename", str(out_dir / "seg_%05d.ts"), str(out_dir / "index.m3u8")]


def seq_path(sid: str) -> Path:
    return LOG_DIR / f"asr_{sid}.seq.json"


def worker_cmd(sid: str, url: str, t0: float, args) -> list[str]:
    return [sys.executable, str(ROOT / "stream" / "asr_worker.py"), "--stream-id", sid, "--url", url,
            "--t0", str(t0), "--bootstrap", args.bootstrap, "--threads", str(args.threads),
            "--seq-file", str(seq_path(sid))]


def stop(proc: subprocess.Popen, sid: str, grace: float = 20.0) -> None:
    """Let the worker flush its last sentences: ffmpeg ends when the stream ends; otherwise terminate."""
    if proc.poll() is not None:
        return
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    print(f"[asr_launcher] stopped ASR for {sid} (exit {proc.returncode})", flush=True)


def stop_hls(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


class Keeper:
    """Keeps one child of a live room (its ASR worker or its HLS copy) running until the room's end event.

    29/11 (Tân, room Olay 18:07): TikTok closed the ASR worker's own connection while the room was still live; the
    worker flushed, exited 0 and nothing started it again, so the room had comments but no host speech, products or
    clips until the recorder itself reconnected as _p2. Restarting the process (rather than ffmpeg -reconnect) keeps
    the clock right: a new worker reads the wall clock against the recorder's t0, while a reconnecting ffmpeg drops
    the gap from its sample count and would date every later sentence too early."""

    def __init__(self, kind: str, sid: str, cmd_fn, log, *, quick_s: float = QUICK_S, restart_s: float = RESTART_S,
                 restart_max_s: float = RESTART_MAX_S, give_up: int = GIVE_UP, say=None, **popen_kw):
        self.kind, self.sid, self.cmd_fn, self.log = kind, sid, cmd_fn, log
        self.quick_s, self.restart_s, self.restart_max_s, self.give_up = quick_s, restart_s, restart_max_s, give_up
        self.say = say or (lambda msg: print(f"[asr_launcher] {msg}", flush=True))
        self.popen_kw = popen_kw
        self.proc: subprocess.Popen | None = None
        self.runs = 0  # processes started so far
        self.failed = 0  # runs in a row that lasted under quick_s
        self.started = 0.0
        self.next_at: float | None = None  # pending restart time
        self.done = False  # gave up

    def start(self, now: float | None = None) -> subprocess.Popen:
        self.proc = subprocess.Popen(self.cmd_fn(self.runs > 0), stdout=self.log, stderr=subprocess.STDOUT,
                                     **self.popen_kw)
        self.runs += 1
        self.started = time.monotonic() if now is None else now
        self.next_at = None
        return self.proc

    def tick(self, now: float | None = None) -> None:
        """Called every loop: notice an early exit and start the child again once its back-off has passed."""
        now = time.monotonic() if now is None else now
        if self.done or self.proc is None:
            return
        if self.next_at is not None:
            if now >= self.next_at:
                self.start(now)
                self.say(f"restarted {self.kind} for {self.sid} (run {self.runs}, pid {self.proc.pid})")
            return
        code = self.proc.poll()
        if code is None:
            return
        lived = now - self.started
        self.failed = self.failed + 1 if lived < self.quick_s else 0
        where = getattr(self.log, "name", "log")
        if self.failed >= self.give_up:
            self.done = True
            self.say(f"{self.kind} for {self.sid} exited (code {code}) {self.failed} times in a row within "
                     f"{self.quick_s:.0f}s of starting; giving up (see {where})")
            return
        delay = min(self.restart_max_s, self.restart_s * 2 ** self.failed)
        self.next_at = now + delay
        self.say(f"{self.kind} for {self.sid} exited early (code {code}) after {lived:.0f}s; "
                 f"restarting in {delay:.0f}s (see {where})")


class Launcher:
    """Room bookkeeping for main(): `on_event` for each live.sessions message, `tick` every loop, `close` at exit."""

    def __init__(self, args, *, worker_fn=worker_cmd, hls_fn=hls_cmd, keeper_kw: dict | None = None):
        self.args = args
        self.worker_fn, self.hls_fn = worker_fn, hls_fn
        self.keeper_kw = keeper_kw or {}
        self.rooms: dict[str, dict] = {}  # sid -> {"asr": Keeper, "hls": Keeper | None, "log": file}

    def on_event(self, ev: dict, sid: str) -> None:
        if ev.get("source") != "live" or not sid:
            return
        if ev.get("event") == "start" and ev.get("stream_url") and sid not in self.rooms:
            # the link lives in a dict: a "stream_url" event (recorder reopened the stream, 12/12) swaps it, and the
            # next restart of ASR/HLS uses the new one
            link, t0 = {"url": ev["stream_url"]}, float(ev.get("video_t0_wall") or 0)
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            log = open(LOG_DIR / f"asr_{sid}.log", "a", encoding="utf-8")
            asr = Keeper("ASR", sid, lambda _restart: self.worker_fn(sid, link["url"], t0, self.args), log, cwd=str(ROOT),
                         env={**os.environ, "PYTHONIOENCODING": "utf-8"}, **self.keeper_kw)
            proc = asr.start()
            print(f"[asr_launcher] started ASR for {sid} (pid {proc.pid}), log {log.name}", flush=True)
            hls = None
            if not self.args.no_hls:
                out = HLS_DIR / sid
                out.mkdir(parents=True, exist_ok=True)
                hls = Keeper("HLS", sid, lambda restart: self.hls_fn(link["url"], out, append=restart), log,
                             stdin=subprocess.DEVNULL, **self.keeper_kw)
                hls.start()
                print(f"[asr_launcher] HLS copy for {sid} -> {out / 'index.m3u8'}", flush=True)
            self.rooms[sid] = {"asr": asr, "hls": hls, "log": log, "link": link}
        elif ev.get("event") == "stream_url" and ev.get("stream_url") and sid in self.rooms:
            self.rooms[sid]["link"]["url"] = ev["stream_url"]
            print(f"[asr_launcher] new stream link for {sid}, used on the next ASR/HLS restart", flush=True)
        elif ev.get("event") == "end" and sid in self.rooms:
            room = self.rooms.pop(sid)
            if room["hls"] is not None:
                stop_hls(room["hls"].proc)
            stop(room["asr"].proc, sid)
            room["log"].close()

    def tick(self, now: float | None = None) -> None:
        for room in self.rooms.values():
            room["asr"].tick(now)
            if room["hls"] is not None:
                room["hls"].tick(now)

    def close(self) -> None:
        for sid, room in self.rooms.items():
            if room["hls"] is not None:
                stop_hls(room["hls"].proc)
            stop(room["asr"].proc, sid, grace=0)
            room["log"].close()
        self.rooms.clear()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bootstrap", default=common.KAFKA_BOOTSTRAP)
    ap.add_argument("--threads", type=int, default=4, help="Gipformer threads per room")
    ap.add_argument("--no-hls", action="store_true", help="do not write the HLS copy for the web page")
    ap.add_argument("--from-beginning", action="store_true",
                    help="also act on start events already in the topic (default: only new ones)")
    args = ap.parse_args()

    from kafka import KafkaConsumer  # type: ignore
    consumer = KafkaConsumer(
        common.TOPIC_SESSIONS, bootstrap_servers=args.bootstrap,
        auto_offset_reset="earliest" if args.from_beginning else "latest",
        enable_auto_commit=False, value_deserializer=lambda b: json.loads(b.decode("utf-8")),
    )
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    launcher = Launcher(args)
    print(f"[asr_launcher] listening on {common.TOPIC_SESSIONS} at {args.bootstrap}", flush=True)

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
                    launcher.on_event(ev, ev.get("stream_id") or (rec.key.decode() if rec.key else ""))
            launcher.tick()
    finally:
        launcher.close()
        consumer.close()


if __name__ == "__main__":
    main()
