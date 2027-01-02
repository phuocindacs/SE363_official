"""Spark Structured Streaming Job J1: online 3-group phase classification with PhoBERT ensemble.

Reads `live.sentences`, `live.comments`, and `live.sessions` from Kafka.
Buffers sentences per `stream_id` until 2 following sentences arrive (ctx2), a 20-second
inactivity timeout fires, or `live.sessions` emits `end`. Runs the preloaded 5-fold PhoBERT
ensemble once per Python worker via `model/phase.py` (`load_models` + `predict_rows`).
Emits predictions to `live.phase` and upserts Postgres tables `sessions`, `sentences`, `raw_events`.

Run inside Spark container:
    spark-submit --packages org.apache.spark:spark-sql-kafka-0-10_2.13:3.5.4 /app/src/stream/jobs/j1_phase.py
"""
from __future__ import annotations

import argparse
import bisect
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "stream"))
import common  # noqa: E402

common.ensure_repo_paths()
import phase  # noqa: E402

FLUSH_TIMEOUT_S = 20.0
MAX_BATCH = 64
# Sentences per PhoBERT forward pass. One long sentence pads the whole pass, so small passes are faster on CPU: 48
# Midora sentences, 5 models, 8 threads: 64 -> 2.0 sentences/s, 8 -> 2.9 (25/12). Same labels, probs within 3e-7.
INFER_BATCH = 8

# Process-wide singleton so Spark worker loads the 5 PhoBERT models once per worker process
_MODELS: phase.PhaseModels | None = None
_MODEL_VERSION: str = ""


def get_models(run_name: str | None = None, threads: int = 4) -> tuple[phase.PhaseModels, str]:
    global _MODELS, _MODEL_VERSION
    if _MODELS is None:
        reg = common.get_active_model("phobert", "phase_g3")
        runs_dir = Path(reg["path"])
        if not runs_dir.is_absolute():
            runs_dir = ROOT / runs_dir
        if run_name:
            runs = common.phobert_run_dirs(run_name)
            ver = f"phobert_g3x5@{run_name}"
        else:
            runs = sorted(d for d in runs_dir.glob("g3oof_f*") if (d / "model").exists())
            ver = reg.get("version") or f"phobert_g3x5@{common.PHOBERT_RUN}"
        if not runs:
            raise FileNotFoundError(f"No PhoBERT fold models found in {runs_dir}")
        print(f"[J1] Loading {len(runs)} PhoBERT models ({ver}) ...", flush=True)
        _MODELS = phase.load_models(runs, device="cpu", threads=threads)
        _MODEL_VERSION = ver
        print(f"[J1] Loaded PhoBERT models, labels={_MODELS.labels}", flush=True)
    return _MODELS, _MODEL_VERSION


@dataclass
class PhaseStreamState:
    """Per-stream stateful buffer for ctx2 PhoBERT inference (n_prev=2, n_next=2)."""
    stream_id: str
    n_prev: int = 2
    n_next: int = 2
    n_cmt: int = 0
    model_version: str = f"phobert_g3x5@{common.PHOBERT_RUN}"
    labels: list[str] = field(default_factory=common.phase_labels_g3)
    buffer: list[dict[str, Any]] = field(default_factory=list)
    history_texts: list[str] = field(default_factory=list)
    comments: list[tuple[float, str]] = field(default_factory=list)
    seq_out: int = 0
    ended: bool = False
    last_wall: float = field(default_factory=time.time)

    def add_comment(self, t: float, text: str) -> None:
        txt = phase.clean_text(text)
        if txt:
            bisect.insort(self.comments, (float(t), txt))
            if len(self.comments) > 2000:
                self.comments = self.comments[-2000:]

    def add_sentence(self, msg: dict[str, Any], wall_now: float | None = None) -> None:
        now = wall_now if wall_now is not None else time.time()
        entry = {
            "utt_id": msg["utt_id"],
            "start": float(msg["start"]),
            "end": float(msg["end"]),
            "text": phase.clean_text(msg.get("text") or ""),
            "asr": msg.get("asr") or "phowhisper",
            "t": float(msg.get("t", msg["end"])),
            "ingested_at": now,
        }
        self.buffer.append(entry)
        self.buffer.sort(key=lambda x: x["start"])
        self.last_wall = now

    def mark_ended(self) -> None:
        self.ended = True

    def ready_count(self, flush_all: bool = False) -> int:
        if flush_all or self.ended:
            return len(self.buffer)
        return max(0, len(self.buffer) - self.n_next)

    def step(self, predict_fn: Callable[[list[dict]], list[list[float]]],
             flush_all: bool = False, wall_now: float | None = None) -> list[dict[str, Any]]:
        """Run inference on ready sentences (in batches up to MAX_BATCH) and return emitted records."""
        n_ready = self.ready_count(flush_all=flush_all)
        if n_ready <= 0:
            return []
        now = wall_now if wall_now is not None else time.time()
        out: list[dict[str, Any]] = []
        offset = 0
        while offset < n_ready:
            chunk_n = min(MAX_BATCH, n_ready - offset)
            rows = []
            for k in range(chunk_n):
                i = offset + k
                cur = self.buffer[i]
                prev_pool = self.history_texts + [b["text"] for b in self.buffer[:i]]
                prev_texts = prev_pool[-self.n_prev:] if self.n_prev else []
                next_texts = [b["text"] for b in self.buffer[i + 1 : i + 1 + self.n_next]] if self.n_next else []
                cmts = (phase.comments_near(self.comments, cur["start"], cur["end"], phase.CMT_WINDOW, self.n_cmt)
                        if self.n_cmt else [])
                rows.append({
                    "id": f"{self.stream_id}/{cur['utt_id']}",
                    "text": cur["text"],
                    "prev": prev_texts,
                    "next": next_texts,
                    "comments": cmts,
                })
            probs_list = predict_fn(rows)
            for k, probs in enumerate(probs_list):
                cur = self.buffer[offset + k]
                self.seq_out += 1
                lbl = self.labels[max(range(len(probs)), key=probs.__getitem__)]
                lag_s = round(max(0.0, now - cur["ingested_at"]), 3)
                out.append(common.make_envelope(self.stream_id, cur["t"], self.seq_out, {
                    "utt_id": cur["utt_id"],
                    "start": cur["start"],
                    "end": cur["end"],
                    "text": cur["text"],
                    "asr": cur["asr"],
                    "probs": [round(float(v), 5) for v in probs],
                    "label": lbl,
                    "model": self.model_version,
                    "lag_s": lag_s,
                }))
            offset += chunk_n

        emitted_texts = [b["text"] for b in self.buffer[:n_ready]]
        self.history_texts = (self.history_texts + emitted_texts)[-max(self.n_prev, 2):]
        self.buffer = self.buffer[n_ready:]
        return out

    def to_json(self) -> str:
        return json.dumps({
            "stream_id": self.stream_id,
            "n_prev": self.n_prev,
            "n_next": self.n_next,
            "n_cmt": self.n_cmt,
            "model_version": self.model_version,
            "labels": self.labels,
            "buffer": self.buffer,
            "history_texts": self.history_texts,
            "comments": self.comments[-200:],
            "seq_out": self.seq_out,
            "ended": self.ended,
            "last_wall": self.last_wall,
        }, ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str) -> "PhaseStreamState":
        d = json.loads(raw)
        d["comments"] = [(float(t), str(txt)) for t, txt in d.get("comments") or []]
        return cls(**d)


def upsert_postgres(rows: list[dict[str, Any]], session_events: list[dict[str, Any]],
                    comment_events: list[dict[str, Any]], dsn: str | None = None) -> None:
    """Persist J1 outputs (sentences + phase probs), session lifecycle, and raw comments."""
    if not rows and not session_events and not comment_events:
        return
    with common.get_pg_conn_retry(dsn, label="J1") as conn:
        if session_events:
            common.ensure_schema_updates(conn)  # sessions.features on a database made before 2/1
        with conn.cursor() as cur:
            for ev in session_events:
                # 9/12: started_at/ended_at were NOW() when this batch ran (~15 s after the recording started), so the
                # page clock of a live room ran 15 s behind and a 15-minute room looked like it stopped at 14:40.
                # A live start carries the recording's wall clock (video_t0_wall); an end carries the room length t.
                t0_wall = float(ev.get("video_t0_wall") or 0)
                if ev.get("event") == "start":
                    cur.execute(
                        "INSERT INTO sessions (stream_id, shop, channel, source, speed, features, status, started_at) "
                        "VALUES (%s, %s, %s, %s, %s, %s::jsonb, 'running', "
                        "CASE WHEN %s > 0 THEN to_timestamp(%s) ELSE NOW() END) "
                        "ON CONFLICT (stream_id) DO UPDATE SET status='running', shop=EXCLUDED.shop, "
                        "channel=EXCLUDED.channel, source=EXCLUDED.source, speed=EXCLUDED.speed, "
                        "features=EXCLUDED.features",
                        (ev["stream_id"], ev.get("shop") or "", ev.get("channel") or "",
                         ev.get("source") or "replay", float(ev.get("speed") or 1.0),
                         json.dumps(ev["features"], ensure_ascii=False) if ev.get("features") else None, t0_wall, t0_wall),
                    )
                elif ev.get("event") == "end":
                    length = float(ev.get("t") or 0) / max(float(ev.get("speed") or 1.0), 1e-6)
                    cur.execute(
                        "UPDATE sessions SET status = 'ended', ended_at = CASE WHEN %s > 0 AND started_at IS NOT NULL "
                        "AND started_at + make_interval(secs => %s) <= NOW() "
                        "THEN started_at + make_interval(secs => %s) ELSE NOW() END WHERE stream_id = %s",
                        (length, length, length, ev["stream_id"]),
                    )
            for cm in comment_events:
                cur.execute(
                    "INSERT INTO raw_events (stream_id, kind, seq, t, payload) "
                    "VALUES (%s, 'comment', %s, %s, %s::jsonb) ON CONFLICT DO NOTHING",
                    (cm["stream_id"], int(cm["seq"]), float(cm["t"]), json.dumps(cm, ensure_ascii=False)),
                )
            for r in rows:
                cur.execute(
                    'INSERT INTO sentences (stream_id, utt_id, "start", "end", text, asr, probs, phase, lag_s, updated_at) '
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, NOW()) "
                    "ON CONFLICT (stream_id, utt_id) DO UPDATE SET "
                    "probs = EXCLUDED.probs, phase = EXCLUDED.phase, lag_s = EXCLUDED.lag_s, updated_at = NOW()",
                    (r["stream_id"], r["utt_id"], float(r["start"]), float(r["end"]), r["text"],
                     r["asr"], r["probs"], r["label"], float(r["lag_s"])),
                )


def run_spark(args) -> None:
    """Start Spark Structured Streaming job J1."""
    import pandas as pd
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F
    from pyspark.sql.streaming.state import GroupStateTimeout
    from pyspark.sql.types import DoubleType, StringType, StructField, StructType

    spark = (
        SparkSession.builder
        .appName("liveclip-j1-phase")
        .master(args.master)
        .config("spark.sql.shuffle.partitions", str(args.partitions))
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    out_schema = StructType([
        StructField("stream_id", StringType(), False),
        StructField("kind", StringType(), False),
        StructField("payload", StringType(), False),
        StructField("t", DoubleType(), True),
    ])
    state_schema = StructType([StructField("state_json", StringType(), False)])

    # PhoBERT runs in this driver process (write_batch below), not inside applyInPandasWithState: Spark does not keep
    # that Python worker between micro-batches, so the 5 models (~2.7 GB) were reloaded every batch (27/11).
    # The stateful step only buffers sentences per room and builds the +-2 sentence context ("pending" rows).
    reg_params = common.get_active_model("phobert", "phase_g3").get("params") or {}
    n_prev, n_next, n_cmt = int(reg_params.get("prev", 2)), int(reg_params.get("next", 2)), int(reg_params.get("cmt", 0))
    labels = common.phase_labels_g3()
    model_ver = common.get_active_model("phobert", "phase_g3").get("version") or f"phobert_g3x5@{common.PHOBERT_RUN}"

    def pending_step(st, flush_all: bool, now: float) -> list[dict[str, Any]]:
        captured: list[dict] = []

        def capture(rows):
            captured.extend(rows)
            return [[0.0] * len(labels) for _ in rows]

        emitted = st.step(capture, flush_all=flush_all, wall_now=now)
        out = []
        for e, row in zip(emitted, captured):
            out.append({**e, "_row": row, "_step_wall": now})
        return out

    def process_stream(key, pdfs, state):
        sid = key[0]
        if state.exists:
            st = PhaseStreamState.from_json(state.get[0])
        else:
            st = PhaseStreamState(stream_id=sid, n_prev=n_prev, n_next=n_next, n_cmt=n_cmt,
                                  model_version=model_ver, labels=list(labels))
        passthrough: list[dict[str, Any]] = []
        now = time.time()

        if state.hasTimedOut:
            emitted = pending_step(st, True, now)
            out_rows = [{"stream_id": sid, "kind": "pending", "payload": json.dumps(e, ensure_ascii=False),
                         "t": e["t"]} for e in emitted]
            state.update((st.to_json(),))
            if out_rows:
                yield pd.DataFrame(out_rows)
            return

        for pdf in pdfs:
            for row in pdf.itertuples(index=False):
                topic = row.topic
                msg = json.loads(row.value)
                if topic == common.TOPIC_SENTENCES:
                    st.add_sentence(msg, wall_now=now)
                elif topic == common.TOPIC_COMMENTS:
                    st.add_comment(float(msg.get("t", 0.0)), msg.get("text") or "")
                    passthrough.append({"stream_id": sid, "kind": "comment", "payload": row.value,
                                        "t": float(msg.get("t", 0.0))})
                elif topic == common.TOPIC_SESSIONS:
                    passthrough.append({"stream_id": sid, "kind": "session", "payload": row.value,
                                        "t": float(msg.get("t", 0.0))})
                    if msg.get("event") == "end":
                        st.mark_ended()

        emitted = pending_step(st, st.ended, time.time())
        out_rows = passthrough + [
            {"stream_id": sid, "kind": "pending", "payload": json.dumps(e, ensure_ascii=False), "t": e["t"]}
            for e in emitted
        ]
        state.update((st.to_json(),))
        state.setTimeoutDuration(int(FLUSH_TIMEOUT_S * 1000))
        if out_rows:
            yield pd.DataFrame(out_rows)

    def predict_pending(pending: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Fill probs/label/lag of pending rows with the driver-held models (loaded once per J1 process)."""
        if not pending:
            return []
        models, _ = get_models(args.phobert_run or None, threads=args.threads)
        t_infer = time.time()
        probs_list = phase.predict_rows(models, [d["_row"] for d in pending], batch_size=INFER_BATCH)
        done = time.time()
        print(f"[J1] phase inference: {len(pending)} sentences in {done - t_infer:.1f}s", flush=True)
        out = []
        for d, probs in zip(pending, probs_list):
            m = {k: v for k, v in d.items() if not k.startswith("_")}
            m["probs"] = [round(float(v), 5) for v in probs]
            m["label"] = labels[max(range(len(probs)), key=probs.__getitem__)]
            m["lag_s"] = round(float(m.get("lag_s") or 0.0) + max(0.0, done - float(d["_step_wall"])), 3)
            out.append(m)
        return out

    def write_batch(batch_df, batch_id: int) -> None:
        rows = batch_df.collect()
        if not rows:
            return
        phase_msgs, sess_msgs, cmt_msgs, pending = [], [], [], []
        for r in rows:
            d = json.loads(r.payload)
            if r.kind == "pending":
                pending.append(d)
            elif r.kind == "phase":
                phase_msgs.append(d)
            elif r.kind == "session":
                sess_msgs.append(d)
            elif r.kind == "comment":
                cmt_msgs.append(d)
        phase_msgs += predict_pending(pending)
        upsert_postgres(phase_msgs, sess_msgs, cmt_msgs, args.pg_dsn)
        if phase_msgs:
            from kafka import KafkaProducer  # type: ignore
            prod = KafkaProducer(bootstrap_servers=args.bootstrap,
                                 key_serializer=lambda k: k.encode("utf-8"),
                                 value_serializer=common.encode_json)
            try:
                for m in phase_msgs:
                    prod.send(common.TOPIC_PHASE, key=m["stream_id"], value={
                        "stream_id": m["stream_id"], "t": m["t"], "seq": m["seq"],
                        "utt_id": m["utt_id"], "probs": m["probs"], "label": m["label"],
                        "model": m["model"], "lag_s": m["lag_s"],
                    })
                prod.flush()
            finally:
                prod.close()
        print(f"[J1] batch={batch_id} phases={len(phase_msgs)} sessions={len(sess_msgs)} comments={len(cmt_msgs)}",
              flush=True)

    raw_df = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", args.bootstrap)
        .option("subscribe", ",".join([common.TOPIC_SENTENCES, common.TOPIC_COMMENTS, common.TOPIC_SESSIONS]))
        .option("startingOffsets", args.starting_offsets)
        .option("failOnDataLoss", "false")
        # Small micro-batches: PhoBERT x5 on CPU does ~1 sentence/s, so a fast replay would otherwise put hundreds of
        # sentences in one batch and nothing reaches Postgres until the whole batch is done.
        .option("maxOffsetsPerTrigger", str(args.max_offsets))
        .load()
        .select(
            F.col("key").cast("string").alias("stream_id"),
            F.col("topic").cast("string").alias("topic"),
            F.col("value").cast("string").alias("value"),
        )
    )

    stateful = raw_df.groupBy("stream_id").applyInPandasWithState(
        process_stream,
        outputStructType=out_schema,
        stateStructType=state_schema,
        outputMode="append",
        timeoutConf=GroupStateTimeout.ProcessingTimeTimeout,
    )

    ckpt = str(common.CHECKPOINTS_DIR / "j1_phase")
    query = (
        stateful.writeStream
        .foreachBatch(write_batch)
        .option("checkpointLocation", ckpt)
        .trigger(processingTime=f"{args.trigger_seconds} seconds")
        .start()
    )
    print(f"[J1] Started phase job (bootstrap={args.bootstrap}, checkpoint={ckpt})", flush=True)
    query.awaitTermination()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bootstrap", default=common.KAFKA_BOOTSTRAP)
    ap.add_argument("--pg-dsn", default=common.POSTGRES_DSN)
    ap.add_argument("--master", default="local[*]")
    ap.add_argument("--partitions", type=int, default=common.TOPIC_PARTITIONS)
    ap.add_argument("--trigger-seconds", type=int, default=5)
    ap.add_argument("--starting-offsets", default="latest", choices=["earliest", "latest"])
    ap.add_argument("--phobert-run", default="", help="Override PhoBERT run dir name")
    ap.add_argument("--threads", type=int, default=8, help="torch threads (8 was fastest on a 16-thread laptop, 27/11)")
    ap.add_argument("--max-offsets", type=int, default=120, help="max Kafka messages per micro-batch")
    args = ap.parse_args()
    run_spark(args)


if __name__ == "__main__":
    main()
