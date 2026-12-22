"""Replay recorded TikTok Live sessions into Kafka topics in event-time order.

Reads sentences.json (or sentences_gip.json), comments.jsonl, viewers.jsonl,
shop_events.jsonl, engagement.jsonl, and meta.json from data/.cache/gdrive_LiveClip_raw/<sid>/,
merges all events by event time `t` (sentences use t = end), and emits them at `--speed`
into Kafka topics with key = stream_id.

Run:
    .venv/Scripts/python.exe stream/replay.py --sessions tt_prettyskin.vietnam_20261027_0922 --speed 60
    .venv/Scripts/python.exe stream/replay.py --sessions tt_prettyskin.vietnam_20261027_0922 --speed 0 --dry-run
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import json
import sys
import time
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

TEXT_FILES = {"pw": ("sentences.json", "phowhisper"), "gip": ("sentences_gip.json", "gipformer")}


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_session_events(sid: str, raw_dir: Path | None = None, text_mode: str = "pw",
                        start: float | None = None, end: float | None = None,
                        stream_suffix: str = "", speed: float = 60.0,
                        with_sentences: bool = True) -> tuple[str, list[tuple[float, str, dict]]]:
    """Load and merge all session files into chronological (t, topic, message) tuples.

    Returns (emitted_stream_id, events). Sentences use t = end per plan section 2/6.7.
    """
    base_dir = (raw_dir or common.RAW_DIR) / sid
    if not base_dir.exists():
        raise FileNotFoundError(f"Session directory not found: {base_dir}")

    sent_name, asr_name = TEXT_FILES[text_mode]
    sent_path = base_dir / sent_name
    meta = json.loads((base_dir / "meta.json").read_text(encoding="utf-8")) if (base_dir / "meta.json").exists() else {}
    if with_sentences:
        if not sent_path.exists():
            raise FileNotFoundError(f"Sentence file not found: {sent_path}")
        sent_raw = json.loads(sent_path.read_text(encoding="utf-8"))
        sents = sorted(sent_raw["utterances"] if isinstance(sent_raw, dict) else sent_raw, key=lambda u: u["start"])
        if not sents:
            raise ValueError(f"No sentences in {sent_path}")
        w0 = float(start) if start is not None else float(sents[0]["start"])
        w1 = float(end) if end is not None else float(sents[-1]["end"])
    else:  # 28/11: sentences come from a paced ASR run (stream/file_room.py); replay only comments, viewers, pins
        sents = []
        w0 = float(start) if start is not None else 0.0
        w1 = float(end) if end is not None else float("inf")

    stream_id = f"{sid}{stream_suffix}" if stream_suffix else sid
    shop = common.resolve_shop(sid)
    channel = meta.get("unique_id") or sid.split("_", 1)[1].rsplit("_", 2)[0]

    # Collect (sort_t, priority, topic, payload) so ties keep deterministic order
    raw_events: list[tuple[float, int, str, dict]] = []

    for u in sents:
        txt = (u.get("text") or "").strip()
        mid = (float(u["start"]) + float(u["end"])) / 2.0
        if not txt or mid < w0 or mid > w1:
            continue
        t_ev = float(u["end"])
        raw_events.append((t_ev, 1, common.TOPIC_SENTENCES, {
            "utt_id": u["utt_id"],
            "start": float(u["start"]),
            "end": float(u["end"]),
            "text": txt,
            "asr": asr_name,
        }))

    jsonl_specs = [
        ("comments.jsonl", common.TOPIC_COMMENTS, 2),
        ("viewers.jsonl", common.TOPIC_VIEWERS, 3),
        ("shop_events.jsonl", common.TOPIC_SHOP_EVENTS, 4),
        ("engagement.jsonl", common.TOPIC_ENGAGEMENT, 5),
    ]
    for fname, topic, prio in jsonl_specs:
        for row in _read_jsonl(base_dir / fname):
            t_val = row.get("t")
            if t_val is None:
                continue
            t_f = float(t_val)
            if t_f < w0 or t_f > w1:
                continue
            raw_events.append((t_f, prio, topic, dict(row)))

    raw_events.sort(key=lambda item: (item[0], item[1]))

    t_first = raw_events[0][0] if raw_events else w0
    t_last = raw_events[-1][0] if raw_events else w1

    out: list[tuple[float, str, dict]] = []
    seq = 1
    out.append((t_first, common.TOPIC_SESSIONS, common.make_envelope(stream_id, t_first, seq, {
        "event": "start",
        "shop": shop,
        "channel": channel,
        "source": "replay",
        "source_stream_id": sid,
        "speed": float(speed),
    })))
    for t_ev, _, topic, payload in raw_events:
        seq += 1
        out.append((t_ev, topic, common.make_envelope(stream_id, t_ev, seq, payload)))
    seq += 1
    out.append((t_last, common.TOPIC_SESSIONS, common.make_envelope(stream_id, t_last, seq, {
        "event": "end",
        "shop": shop,
        "channel": channel,
        "source": "replay",
        "source_stream_id": sid,
        "speed": float(speed),
    })))
    return stream_id, out


async def replay_one(stream_id: str, events: list[tuple[float, str, dict]], speed: float,
                     send_fn: Callable[[str, str, dict], None]) -> dict:
    """Emit events for one stream at `speed` (0 = no sleep). Returns summary counts.

    `ts_wall` of every message is set to its send time: the recorded files carry the wall clock of the recording day,
    which would turn end-to-end latency into weeks. With speed 0 there is no pace to measure, so it is None."""
    counts = collections.Counter()
    t_prev = events[0][0] if events else 0.0
    t0_wall = time.time()
    for t_ev, topic, msg in events:
        if speed > 0 and t_ev > t_prev:
            await asyncio.sleep((t_ev - t_prev) / speed)
        t_prev = t_ev
        send_fn(topic, stream_id, {**msg, "ts_wall": round(time.time(), 3) if speed > 0 else None})
        counts[topic] += 1
    elapsed = round(time.time() - t0_wall, 2)
    return {"stream_id": stream_id, "total": sum(counts.values()), "counts": dict(counts), "seconds": elapsed}


def make_kafka_sender(bootstrap: str):
    """Create a synchronous KafkaProducer wrapper (send_fn, flush_and_close_fn)."""
    from kafka import KafkaProducer  # type: ignore

    producer = KafkaProducer(
        bootstrap_servers=bootstrap,
        key_serializer=lambda k: k.encode("utf-8"),
        value_serializer=common.encode_json,
        linger_ms=5,
        acks="all",
    )

    def send(topic: str, key: str, value: dict) -> None:
        producer.send(topic, key=key, value=value)

    def close() -> None:
        producer.flush()
        producer.close()

    return send, close


async def run_replay(args) -> list[dict]:
    jobs = []
    for idx, sid in enumerate(args.sessions):
        suffix = args.stream_suffix
        if args.copies > 1:
            for c in range(1, args.copies + 1):
                suf = f"{suffix}__r{c:02d}" if suffix else f"__r{c:02d}"
                jobs.append(load_session_events(sid, Path(args.raw), args.text, args.start, args.end, suf, args.speed))
        else:
            jobs.append(load_session_events(sid, Path(args.raw), args.text, args.start, args.end, suffix, args.speed))

    if args.dry_run:
        sent_counts = collections.Counter()

        def dry_send(topic: str, _key: str, _val: dict) -> None:
            sent_counts[topic] += 1

        results = await asyncio.gather(*(replay_one(sid, evs, 0.0, dry_send) for sid, evs in jobs))
        for r in results:
            print(f"[DRY-RUN] {r['stream_id']}: {r['total']} messages | {r['counts']}", flush=True)
        return results

    send_fn, close_fn = make_kafka_sender(args.bootstrap)
    try:
        print(f"Replaying {len(jobs)} stream(s) to {args.bootstrap} at speed={args.speed}x ...", flush=True)
        results = await asyncio.gather(*(replay_one(sid, evs, args.speed, send_fn) for sid, evs in jobs))
        for r in results:
            print(f"Done {r['stream_id']}: {r['total']} msgs in {r['seconds']}s | {r['counts']}", flush=True)
        return results
    finally:
        close_fn()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", nargs="+", required=True, help="One or more stream_ids in raw cache")
    ap.add_argument("--speed", type=float, default=60.0, help="Replay speed multiplier (0 = max burst)")
    ap.add_argument("--text", default="pw", choices=list(TEXT_FILES), help="pw = PhoWhisper, gip = Gipformer")
    ap.add_argument("--start", type=float, default=None, help="Optional start second")
    ap.add_argument("--end", type=float, default=None, help="Optional end second")
    ap.add_argument("--stream-suffix", default="", help="Optional suffix appended to emitted stream_id")
    ap.add_argument("--copies", type=int, default=1, help="Replay N parallel copies per session (adds __r01..)")
    ap.add_argument("--raw", default=str(common.RAW_DIR), help="Directory containing cached raw sessions")
    ap.add_argument("--bootstrap", default=common.KAFKA_BOOTSTRAP, help="Kafka bootstrap servers")
    ap.add_argument("--dry-run", action="store_true", help="Load and count events without sending to Kafka")
    args = ap.parse_args()
    asyncio.run(run_replay(args))


if __name__ == "__main__":
    main()
