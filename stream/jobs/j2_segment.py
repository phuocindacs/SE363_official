"""Spark Structured Streaming Job J2: stateful online product segmentation with LLM.

Reads `live.sentences`, `live.shop_events`, and `live.sessions` from Kafka.
Maintains per-stream `SegState` (from `llm/segment.py`), triggers `run_chunk` every
300 seconds (matching `chunks_of` boundaries) and on session `end`. Re-checks any closing
product with a contiguous run > 240s via `resplit_product`. Emits `open` / `close` /
`return` / `final` events to `live.products` and persists to Postgres `products`, `sentences`,
`raw_events`.

Run inside Spark container:
    spark-submit --packages org.apache.spark:spark-sql-kafka-0-10_2.13:3.5.4 /app/src/stream/jobs/j2_segment.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "stream"))
import common  # noqa: E402
import llm_gate  # noqa: E402

common.ensure_repo_paths()
import providers  # noqa: E402
import segment  # noqa: E402

# Process-wide singletons for few-shot example and LLM gateway
_SHOT: list[dict] | None = None
_GATE: llm_gate.LLMGate | None = None
_SEG_CFG: dict[str, Any] | None = None


def get_shot() -> list[dict]:
    global _SHOT
    if _SHOT is None:
        try:
            shot_unit = next((x for x in segment.load_units("train") if x["unit"] == segment.SHOT), None)
            _SHOT = segment.shot_messages(shot_unit, segment.SHOT_N, "v2c") if shot_unit else []
        except Exception as ex:  # noqa: BLE001
            print(f"[J2] Warning: could not load few-shot unit {segment.SHOT}: {ex}", flush=True)
            _SHOT = []
    return _SHOT


def get_seg_args(provider_override: str = "", model_override: str = "") -> argparse.Namespace:
    global _SEG_CFG
    if _SEG_CFG is None:
        _SEG_CFG = common.get_active_model("prompt", "segment")["params"]
    prov = provider_override or _SEG_CFG.get("provider", "kaggle")
    model = model_override or _SEG_CFG.get("model", "google/gemini-3-flash-preview")
    is_kaggle = bool(providers.PROVIDERS[prov].get("env_file"))
    ns = argparse.Namespace(
        provider=prov,
        model=model,
        thinking="default" if is_kaggle else "disabled",
        json="auto" if is_kaggle else "on",
        temperature=float(_SEG_CFG.get("temperature", 0.0)),
        top_p=None,
        top_k=None,
        base_url=None,
        key_file=None,
        workers=1,
        max_tokens=32768,
        chunk_seconds=float(_SEG_CFG.get("chunk_seconds", 300)),
        split_seconds=float(_SEG_CFG.get("split_seconds", 240)),
        min_run=float(_SEG_CFG.get("min_run", 30.0)),
        run=0,
        method=_SEG_CFG.get("method", "v2c"),
    )
    providers.resolve(ns)
    return ns


def get_gate(dsn: str | None = None, cache_dir: Path | None = None) -> llm_gate.LLMGate:
    global _GATE
    if _GATE is None:
        _GATE = llm_gate.LLMGate(max_concurrent=16, timeout_s=60, dsn=dsn, cache_dir=cache_dir)
    return _GATE


@dataclass
class SegmentStreamState:
    """Stateful per-stream chunked product segmenter mirroring offline v2c + resplit 240s."""
    stream_id: str
    shop: str = ""
    chunk_seconds: float = 300.0
    split_seconds: float = 240.0
    min_run: float = 30.0
    method: str = "v2c"

    utts: list[dict[str, Any]] = field(default_factory=list)
    text: dict[str, str] = field(default_factory=dict)
    pins: list[tuple[float, str]] = field(default_factory=list)
    pin_ids: dict[str, str] = field(default_factory=dict)
    last_pin_id: str | None = None

    seg_state: segment.SegState = field(default_factory=segment.SegState)
    processed_count: int = 0
    chunk_start_t: float | None = None
    ended: bool = False
    finalized: bool = False  # final events already emitted once; later batches/timeouts emit nothing

    # Lifecycle tracking: raw product int id -> state
    prod_status: dict[int, str] = field(default_factory=dict)   # "open" | "closed"
    prod_version: dict[int, int] = field(default_factory=dict)
    prod_code: dict[int, str] = field(default_factory=dict)      # raw id -> "m01", "m02"...
    next_code_num: int = 1
    resplit_runs: set[tuple[int, int]] = field(default_factory=set)
    seq_out: int = 0
    assign_dirty: bool = False  # chunks processed since the last assignment write (not persisted: reset every batch)

    def _code_for(self, k: int) -> str:
        if k not in self.prod_code:
            self.prod_code[k] = f"m{self.next_code_num:02d}"
            self.next_code_num += 1
        return self.prod_code[k]

    def add_sentence(self, msg: dict[str, Any]) -> None:
        uid = msg["utt_id"]
        if uid in self.text:
            return
        u = {"utt_id": uid, "start": float(msg["start"]), "end": float(msg["end"])}
        self.utts.append(u)
        self.text[uid] = (msg.get("text") or "").strip()
        if self.chunk_start_t is None:
            self.chunk_start_t = u["start"]

    def add_shop_event(self, msg: dict[str, Any]) -> None:
        pid = msg.get("pop_product_id")
        t = msg.get("t")
        if pid is None or t is None:
            return
        pid_s = str(pid)
        if pid_s == self.last_pin_id:
            return
        self.last_pin_id = pid_s
        if pid_s not in self.pin_ids:
            self.pin_ids[pid_s] = f"G{len(self.pin_ids) + 1}"
        self.pins.append((float(t), self.pin_ids[pid_s]))

    def mark_ended(self) -> None:
        self.ended = True

    def _unit_dict(self) -> dict[str, Any]:
        w0 = self.utts[0]["start"] if self.utts else 0.0
        w1 = self.utts[-1]["end"] if self.utts else 0.0
        return {
            "unit": f"{self.stream_id}__{int(w0)}-{int(w1)}",
            "stream_id": self.stream_id,
            "shop": self.shop or common.resolve_shop(self.stream_id),
            "utts": self.utts,
            "text": self.text,
            "pins": self.pins,
            "doc": {"window": [w0, w1], "products": []},
        }

    def _segments_for(self, lab: list, k: int) -> list[list[str]]:
        segs, i = [], 0
        while i < len(lab):
            if lab[i] == k:
                j = i
                while j + 1 < len(lab) and lab[j + 1] == k:
                    j += 1
                segs.append([self.utts[i]["utt_id"], self.utts[j]["utt_id"]])
                i = j + 1
            else:
                i += 1
        return segs

    def _emit(self, event: str, k: int, lab: list, t: float) -> dict[str, Any]:
        self.seq_out += 1
        segs = self._segments_for(lab, k)
        # 9/12: when the host started selling this product (first sentence of the first segment, or of the newest one
        # for a return). opened_t used the chunk end, so the page said "bán từ 5:45" for a product sold from 0:42.
        starts = {u["utt_id"]: u["start"] for u in self.utts}
        seg_for_t = segs[-1] if (segs and event == "return") else (segs[0] if segs else None)
        first_t = float(starts.get(seg_for_t[0], t)) if seg_for_t else float(t)
        return common.make_envelope(self.stream_id, t, self.seq_out, {
            "event": event,
            "first_t": first_t,
            "product": self._code_for(k),
            "raw_id": k,
            "name": self.seg_state.known.get(k, ""),
            "segments": segs,
            "version": self.prod_version.get(k, 1),
        })

    def _ready_chunks(self) -> list[list[int]]:
        """Extract exact 300s chunks matching `segment.chunks_of`, plus tail chunk if ended."""
        chunks: list[list[int]] = []
        while self.processed_count < len(self.utts):
            start_i = self.processed_count
            start_t = self.utts[start_i]["start"]
            cut = None
            for i in range(start_i + 1, len(self.utts)):
                if self.utts[i]["start"] - start_t >= self.chunk_seconds:
                    cut = i
                    break
            if cut is not None:
                chunks.append(list(range(start_i, cut)))
                self.processed_count = cut
                self.chunk_start_t = self.utts[cut]["start"]
            elif self.ended:
                chunks.append(list(range(start_i, len(self.utts))))
                self.processed_count = len(self.utts)
            else:
                break
        return chunks

    def _maybe_resplit(self, u: dict, k: int, seg_args, key: str,
                       call_fn: Callable | None) -> list[int]:
        if self.split_seconds <= 0:
            return []
        long_k = [
            (a, b) for a, b in segment.long_runs(self.seg_state.lab, u["utts"], self.split_seconds)
            if self.seg_state.lab[a] == k and (a, b) not in self.resplit_runs
        ]
        if not long_k:
            return []
        for r in long_k:
            self.resplit_runs.add(r)
        try:
            res = segment.resplit_product(u, self.seg_state, k, seg_args, key,
                                          split_seconds=self.split_seconds, call_fn=call_fn)
            return res.get("new_products") or []
        except Exception as ex:  # noqa: BLE001
            print(f"[J2] resplit error stream={self.stream_id} k={k}: {ex}", flush=True)
            return []

    def step(self, seg_args, key: str, shot: list[dict],
             call_fn: Callable | None = None) -> list[dict[str, Any]]:
        """Process any ready 300s chunks (and final flush if ended). Returns `live.products` events."""
        if self.finalized:
            return []
        chunks = self._ready_chunks()
        if not chunks and not self.ended:
            return []

        u = self._unit_dict()
        events: list[dict[str, Any]] = []

        for idx in chunks:
            t_chunk_end = u["utts"][idx[-1]]["end"]
            try:
                chunk_labs = segment.run_chunk(u, idx, self.seg_state, seg_args, key, shot,
                                               method=self.method, call_fn=call_fn)
            except Exception as ex:  # noqa: BLE001
                # Plan 6.2: on hard LLM failure keep current product for this chunk
                print(f"[J2] chunk error stream={self.stream_id}: {ex}", flush=True)
                need = max(idx) + 1
                if len(self.seg_state.lab) < need:
                    self.seg_state.lab.extend([None] * (need - len(self.seg_state.lab)))
                for i in idx:
                    self.seg_state.lab[i] = self.seg_state.last
                self.seg_state.n_chunks += 1
                chunk_labs = [self.seg_state.last for _ in idx]

            # Inspect product transitions within this chunk
            seen_in_chunk = list(dict.fromkeys(v for v in chunk_labs if v is not None))
            last_prod = next((v for v in reversed(chunk_labs) if v is not None), None)

            # Handle products that appeared in this chunk (open or return)
            for k in seen_in_chunk:
                if k not in self.prod_status:
                    self.prod_status[k] = "open"
                    self.prod_version[k] = 1
                    events.append(self._emit("open", k, self.seg_state.lab, t_chunk_end))
                elif self.prod_status[k] == "closed":
                    self.prod_status[k] = "open"
                    self.prod_version[k] = self.prod_version.get(k, 1) + 1
                    events.append(self._emit("return", k, self.seg_state.lab, t_chunk_end))

            # Close any open product that is NOT active at the end of this chunk
            to_close = [k for k, st in list(self.prod_status.items()) if st == "open" and k != last_prod]
            for k in to_close:
                new_ids = self._maybe_resplit(u, k, seg_args, key, call_fn)
                for nk in new_ids:
                    if nk not in self.prod_status and self._segments_for(self.seg_state.lab, nk):
                        self.prod_status[nk] = "open"
                        self.prod_version[nk] = 1
                        events.append(self._emit("open", nk, self.seg_state.lab, t_chunk_end))
                        if nk != last_prod:
                            self.prod_status[nk] = "closed"
                            events.append(self._emit("close", nk, self.seg_state.lab, t_chunk_end))
                if self._segments_for(self.seg_state.lab, k):
                    self.prod_status[k] = "closed"
                    events.append(self._emit("close", k, self.seg_state.lab, t_chunk_end))
                else:
                    self.prod_status[k] = "closed"

        # 9/12: a chunk where the host keeps selling the same product gave no open/close event, and the sentence ->
        # product assignment was only written together with events, so those sentences stayed without a product and
        # the product's segments stopped growing (fashion live: one outfit for 17 minutes, page showed 5 minutes).
        # Mark assignments dirty after every processed chunk and send an "update" for products still open.
        if chunks:
            self.assign_dirty = True
            had_event = {e["raw_id"] for e in events}
            for k, st in self.prod_status.items():
                if st == "open" and k not in had_event and self._segments_for(self.seg_state.lab, k):
                    events.append(self._emit("update", k, self.seg_state.lab, u["utts"][chunks[-1][-1]]["end"]))

        if self.ended and self.utts:
            t_end = u["utts"][-1]["end"]
            # Resplit any remaining open/long products before final merge
            for k in list(self.prod_status):
                new_ids = self._maybe_resplit(u, k, seg_args, key, call_fn)
                for nk in new_ids:
                    if nk not in self.prod_status and self._segments_for(self.seg_state.lab, nk):
                        self.prod_status[nk] = "open"
                        self.prod_version[nk] = 1
                        events.append(self._emit("open", nk, self.seg_state.lab, t_end))

            # Apply 30s min_run merge just like offline run_session.py
            prods_raw = segment.labels_to_products(self.seg_state.lab, self.seg_state.known)
            merged_0based = segment.pred_labels(u, prods_raw, self.min_run)
            # Map merged 0-based indices back to raw product ids
            sorted_raw_ids = sorted({v for v in self.seg_state.lab if v is not None})
            idx_to_raw = {i: raw_id for i, raw_id in enumerate(sorted_raw_ids)}
            final_lab = [idx_to_raw[v] if v is not None and v in idx_to_raw else None for v in merged_0based]
            self.seg_state.lab = final_lab

            final_ids = sorted({v for v in final_lab if v is not None})
            for k in final_ids:
                if k not in self.prod_status:
                    self.prod_status[k] = "open"
                    self.prod_version[k] = 1
                    events.append(self._emit("open", k, final_lab, t_end))
                self.prod_status[k] = "closed"
                events.append(self._emit("final", k, final_lab, t_end))
            # Products opened during the live but merged away by the final < min_run merge would stay "open" forever
            # (shown as "đang bán" after the live ended): close them as dropped.
            for k in sorted(set(self.prod_status) - set(final_ids)):
                self.prod_status[k] = "dropped"
                events.append(self._emit("dropped", k, final_lab, t_end))
            self.finalized = True

        return events

    def sentence_product_assignments(self) -> list[list]:
        """Return [[utt_id, product_code_or_None, start, end, text]] for all labeled sentences so far. Start/end/text
        let Postgres insert the row when J1 has not written it yet (J1 lags on CPU when replaying fast)."""
        out = []
        for i, u in enumerate(self.utts):
            if i < len(self.seg_state.lab):
                v = self.seg_state.lab[i]
                out.append([u["utt_id"], self._code_for(v) if v is not None else None, float(u["start"]),
                            float(u["end"]), self.text.get(u["utt_id"], "")])
        return out

    def to_json(self) -> str:
        return json.dumps({
            "stream_id": self.stream_id, "shop": self.shop,
            "chunk_seconds": self.chunk_seconds, "split_seconds": self.split_seconds,
            "min_run": self.min_run, "method": self.method,
            "utts": self.utts, "text": self.text, "pins": self.pins,
            "pin_ids": self.pin_ids, "last_pin_id": self.last_pin_id,
            "seg_known": {str(k): v for k, v in self.seg_state.known.items()},
            "seg_last": self.seg_state.last,
            "seg_lab": self.seg_state.lab,
            "seg_n_chunks": self.seg_state.n_chunks,
            "processed_count": self.processed_count,
            "chunk_start_t": self.chunk_start_t,
            "ended": self.ended,
            "finalized": self.finalized,
            "prod_status": {str(k): v for k, v in self.prod_status.items()},
            "prod_version": {str(k): v for k, v in self.prod_version.items()},
            "prod_code": {str(k): v for k, v in self.prod_code.items()},
            "next_code_num": self.next_code_num,
            "resplit_runs": [list(r) for r in sorted(self.resplit_runs)],
            "seq_out": self.seq_out,
        }, ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str) -> "SegmentStreamState":
        d = json.loads(raw)
        st = cls(
            stream_id=d["stream_id"], shop=d.get("shop", ""),
            chunk_seconds=d["chunk_seconds"], split_seconds=d["split_seconds"],
            min_run=d["min_run"], method=d["method"],
            utts=d["utts"], text=d["text"],
            pins=[(float(t), g) for t, g in d["pins"]],
            pin_ids=d["pin_ids"], last_pin_id=d["last_pin_id"],
            processed_count=d["processed_count"], chunk_start_t=d["chunk_start_t"],
            ended=d["ended"], finalized=d.get("finalized", False),
            prod_status={int(k): v for k, v in d["prod_status"].items()},
            prod_version={int(k): int(v) for k, v in d["prod_version"].items()},
            prod_code={int(k): v for k, v in d["prod_code"].items()},
            next_code_num=d["next_code_num"],
            resplit_runs={(int(a), int(b)) for a, b in d["resplit_runs"]},
            seq_out=d["seq_out"],
        )
        st.seg_state = segment.SegState(
            known={int(k): v for k, v in d["seg_known"].items()},
            last=d["seg_last"],
            lab=d["seg_lab"],
            n_chunks=d["seg_n_chunks"],
        )
        return st


def upsert_postgres(events: list[dict[str, Any]], assignments: list[tuple],
                    shop_events: list[dict[str, Any]], dsn: str | None = None) -> None:
    if not events and not assignments and not shop_events:
        return
    with common.get_pg_conn_retry(dsn, label="J2") as conn:
        with conn.cursor() as cur:
            for se in shop_events:
                cur.execute(
                    "INSERT INTO raw_events (stream_id, kind, seq, t, payload) "
                    "VALUES (%s, 'shop_event', %s, %s, %s::jsonb) ON CONFLICT DO NOTHING",
                    (se["stream_id"], int(se["seq"]), float(se["t"]), json.dumps(se, ensure_ascii=False)),
                )
            for sid, uid, pcode, start, end, text in assignments:
                cur.execute(
                    'INSERT INTO sentences (stream_id, utt_id, "start", "end", text, product, updated_at) '
                    "VALUES (%s, %s, %s, %s, %s, %s, NOW()) "
                    "ON CONFLICT (stream_id, utt_id) DO UPDATE SET product = EXCLUDED.product, updated_at = NOW()",
                    (sid, uid, start, end, text, pcode),
                )
            for ev in events:
                status_map = {"open": "open", "return": "open", "update": "open", "close": "closed", "final": "final",
                              "dropped": "dropped"}
                st_str = status_map.get(ev["event"], "open")
                ver = int(ev["version"])
                if ver > 1 and ev["event"] in ("close", "final"):
                    cur.execute(
                        "UPDATE products SET status = 'superseded', updated_at = NOW() "
                        "WHERE stream_id = %s AND product = %s AND version < %s AND status != 'superseded'",
                        (ev["stream_id"], ev["product"], ver),
                    )
                cur.execute(
                    "INSERT INTO products (stream_id, product, version, name, segments, status, opened_t, closed_t, updated_at) "
                    "VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s, %s, NOW()) "
                    "ON CONFLICT (stream_id, product, version) DO UPDATE SET "
                    "name = EXCLUDED.name, segments = EXCLUDED.segments, status = EXCLUDED.status, "
                    "closed_t = COALESCE(EXCLUDED.closed_t, products.closed_t), updated_at = NOW()",
                    (ev["stream_id"], ev["product"], ver, ev.get("name") or "",
                     json.dumps(ev.get("segments") or [], ensure_ascii=False), st_str,
                     float(ev.get("first_t", ev["t"])) if ev["event"] in ("open", "return") else None,
                     float(ev["t"]) if ev["event"] in ("close", "final") else None),
                )


def run_spark(args) -> None:
    """Start Spark Structured Streaming job J2."""
    import pandas as pd
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F
    from pyspark.sql.streaming.state import GroupStateTimeout
    from pyspark.sql.types import DoubleType, StringType, StructField, StructType

    spark = (
        SparkSession.builder
        .appName("liveclip-j2-segment")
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

    def process_stream(key, pdfs, state):
        sid = key[0]
        sa = get_seg_args(args.provider, args.model)
        cache_dir = (common.STREAM_DIR / "llm_cache") if args.cache else None
        gate = get_gate(args.pg_dsn, cache_dir=cache_dir)
        shot = get_shot()

        if state.exists:
            st = SegmentStreamState.from_json(state.get[0])
        else:
            st = SegmentStreamState(
                stream_id=sid, shop=common.resolve_shop(sid),
                chunk_seconds=sa.chunk_seconds, split_seconds=sa.split_seconds,
                min_run=sa.min_run, method=sa.method,
            )

        shop_passthrough = []
        if not state.hasTimedOut:
            for pdf in pdfs:
                for row in pdf.itertuples(index=False):
                    msg = json.loads(row.value)
                    if row.topic == common.TOPIC_SENTENCES:
                        st.add_sentence(msg)
                    elif row.topic == common.TOPIC_SHOP_EVENTS:
                        st.add_shop_event(msg)
                        shop_passthrough.append({"stream_id": sid, "kind": "shop_event",
                                                 "payload": row.value, "t": float(msg.get("t", 0.0))})
                    elif row.topic == common.TOPIC_SESSIONS:
                        if msg.get("shop") and not st.shop:
                            st.shop = msg["shop"]
                        if msg.get("event") == "end":
                            st.mark_ended()

        def gated_call(c_args, c_key, c_body):
            return gate.call(c_args, c_key, c_body, job="segment", stream_id=sid)

        events = st.step(sa, "", shot, call_fn=gated_call)
        out_rows = list(shop_passthrough)
        for ev in events:
            out_rows.append({"stream_id": sid, "kind": "product",
                             "payload": json.dumps(ev, ensure_ascii=False), "t": float(ev["t"])})
        if events or st.assign_dirty:
            st.assign_dirty = False
            out_rows.append({"stream_id": sid, "kind": "assign",
                             "payload": json.dumps(st.sentence_product_assignments(), ensure_ascii=False),
                             "t": float(events[-1]["t"]) if events else 0.0})
        state.update((st.to_json(),))
        state.setTimeoutDuration(60_000)
        if out_rows:
            yield pd.DataFrame(out_rows)

    def write_batch(batch_df, batch_id: int) -> None:
        rows = batch_df.collect()
        if not rows:
            return
        prod_events, assignments, shop_evs = [], [], []
        for r in rows:
            if r.kind == "product":
                prod_events.append(json.loads(r.payload))
            elif r.kind == "assign":
                for uid, pcode, start, end, text in json.loads(r.payload):
                    assignments.append((r.stream_id, uid, pcode, start, end, text))
            elif r.kind == "shop_event":
                shop_evs.append(json.loads(r.payload))
        upsert_postgres(prod_events, assignments, shop_evs, args.pg_dsn)
        if prod_events:
            from kafka import KafkaProducer  # type: ignore
            prod = KafkaProducer(bootstrap_servers=args.bootstrap,
                                 key_serializer=lambda k: k.encode("utf-8"),
                                 value_serializer=common.encode_json)
            try:
                for ev in prod_events:
                    prod.send(common.TOPIC_PRODUCTS, key=ev["stream_id"], value={
                        k: v for k, v in ev.items() if k != "raw_id"
                    })
                prod.flush()
            finally:
                prod.close()
        print(f"[J2] batch={batch_id} product_events={len(prod_events)} assigns={len(assignments)}", flush=True)

    raw_df = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", args.bootstrap)
        .option("subscribe", ",".join([common.TOPIC_SENTENCES, common.TOPIC_SHOP_EVENTS, common.TOPIC_SESSIONS]))
        .option("startingOffsets", args.starting_offsets)
        .option("failOnDataLoss", "false")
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

    ckpt = str(common.CHECKPOINTS_DIR / "j2_segment")
    query = (
        stateful.writeStream
        .foreachBatch(write_batch)
        .option("checkpointLocation", ckpt)
        .trigger(processingTime=f"{args.trigger_seconds} seconds")
        .start()
    )
    print(f"[J2] Started segment job (bootstrap={args.bootstrap}, checkpoint={ckpt})", flush=True)
    query.awaitTermination()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bootstrap", default=common.KAFKA_BOOTSTRAP)
    ap.add_argument("--pg-dsn", default=common.POSTGRES_DSN)
    ap.add_argument("--master", default="local[*]")
    ap.add_argument("--partitions", type=int, default=common.TOPIC_PARTITIONS)
    ap.add_argument("--trigger-seconds", type=int, default=10)
    ap.add_argument("--starting-offsets", default="latest", choices=["earliest", "latest"])
    ap.add_argument("--provider", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--cache", action="store_true", help="Enable disk LLM cache under data/stream/llm_cache")
    args = ap.parse_args()
    run_spark(args)


if __name__ == "__main__":
    main()
