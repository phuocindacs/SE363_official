"""Run a video file through the online pipeline as if it were a live room (28/11).

For a video that has no transcript yet (an uploaded file, a chain recording): Gipformer transcribes it while
ffmpeg reads it at the chosen pace (`--speed 1` = real time, 5 = x5), and, when the session folder also has
comments / viewers / pins (`--events-dir`), those are replayed at the same pace. Everything goes to the same Kafka
topics as a live room, so J1-J4, the export worker and the web page work unchanged.

    # a recorded chain session, x5, with its comments and viewers
    python stream/file_room.py --video data/.cache/gdrive_LiveClip_raw_chain/<sid>/video.mp4 \
        --events-dir data/.cache/gdrive_LiveClip_raw_chain/<sid> --stream-id <sid>__r1 --speed 5
    # an uploaded file (no comments)
    python stream/file_room.py --video data/uploads/<room>/video.mp4 --stream-id <room> --speed 1

The web page starts these through stream/api/manager.py; the room's video must be findable by the API (same file).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import signal
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
import common  # noqa: E402
import replay  # noqa: E402
import asr_worker  # noqa: E402


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="video file (or http(s) URL ffmpeg can read)")
    ap.add_argument("--stream-id", required=True)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--events-dir", default="", help="session folder with comments/viewers/shop_events jsonl")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--source", default="upload", help="sessions.source shown on the page (upload, local)")
    ap.add_argument("--shop", default="")
    ap.add_argument("--channel", default="")
    ap.add_argument("--bootstrap", default=common.KAFKA_BOOTSTRAP)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--features", type=json.loads, default=None,
                    help="JSON: optional steps of this room (stream/features.py); none = docker/.env")
    args = ap.parse_args()

    send, close = replay.make_kafka_sender(args.bootstrap)
    sid, speed = args.stream_id, max(0.1, args.speed)
    seq = {"n": 0}
    lock = threading.Lock()

    def emit(topic: str, payload: dict, t: float) -> None:
        with lock:
            seq["n"] += 1
            send(topic, sid, common.make_envelope(sid, t, seq["n"], payload))

    # Load the ASR model before the room starts (first run downloads it), so comments and speech start together.
    common.ensure_repo_paths()
    from thu_gipformer import recognizer  # noqa: E402
    print(f"[file_room] {sid}: loading ASR model", flush=True)
    rec = recognizer("1.5", "fp32", args.threads, "modified_beam_search")

    shop = args.shop or common.resolve_shop(sid)
    emit(common.TOPIC_SESSIONS, {"event": "start", "shop": shop, "channel": args.channel or shop,
                                 "source": args.source, "speed": speed, "video": args.video,
                                 "start_offset": args.start,
                                 **({"features": args.features} if args.features else {})}, args.start)
    print(f"[file_room] {sid}: start, speed x{speed:g}, video {args.video}", flush=True)

    stop = threading.Event()

    def on_signal(*_):
        stop.set()
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, on_signal)

    def run_events() -> None:
        if not args.events_dir:
            return
        d = Path(args.events_dir)
        try:
            _, events = replay.load_session_events(d.name, d.parent, start=args.start, end=args.end,
                                                   speed=speed, with_sentences=False)
        except Exception as ex:  # noqa: BLE001
            print(f"[file_room] no events replayed: {ex}", flush=True)
            return
        events = [(t, topic, msg) for t, topic, msg in events if topic != common.TOPIC_SESSIONS]

        def sink(topic: str, _key: str, msg: dict) -> None:
            if stop.is_set():
                raise KeyboardInterrupt
            body = {k: v for k, v in msg.items() if k not in ("stream_id", "seq", "t")}
            emit(topic, body, float(msg.get("t", 0.0)))

        try:
            res = asyncio.run(replay.replay_one(sid, events, speed, sink))
            print(f"[file_room] events replayed: {res['counts']}", flush=True)
        except KeyboardInterrupt:
            pass

    ev_thread = threading.Thread(target=run_events, daemon=True)
    ev_thread.start()
    t_end = args.start
    try:
        asr_args = argparse.Namespace(stream_id=sid, url=args.video, t0=0.0, bootstrap=args.bootstrap,
                                      version="1.5", quant="fp32", method="modified_beam_search",
                                      threads=args.threads, dry_run=False, readrate=speed,
                                      start=args.start, end=args.end)

        def asr_send(topic: str, _key: str, msg: dict) -> None:
            body = {k: v for k, v in msg.items() if k not in ("stream_id", "seq", "t")}
            emit(topic, body, float(msg.get("t", msg.get("end", 0.0))))

        msgs = asr_worker.run_worker(asr_args, send_fn=asr_send, rec=rec)
        if msgs:
            t_end = max(float(m.get("end", 0.0)) for m in msgs)
        ev_thread.join(timeout=5)
    except KeyboardInterrupt:
        print(f"[file_room] {sid}: stopped by request", flush=True)
    finally:
        emit(common.TOPIC_SESSIONS, {"event": "end", "shop": shop, "channel": args.channel or shop,
                                     "source": args.source, "speed": speed}, t_end)
        close()
        print(f"[file_room] {sid}: end", flush=True)


if __name__ == "__main__":
    main()
