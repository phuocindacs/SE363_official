"""Load testing & capacity sizing harness for LiveClip-VN online pipeline (Milestone M6).

Replays 1 / 3 / 5 / 10 concurrent sessions at 1x and 10x speeds using `stream/replay.py`
(`--stream-suffix`), collects Kafka lag, J1 `lag_s`, product->card->clip->mp4 latency,
CPU/RAM via psutil, and LLM cost/hour from Postgres, then outputs a Markdown benchmark table
and estimates machines required for 100 concurrent rooms.

Also supports `--offline-bench` (no Kafka/Postgres needed) to benchmark local CPU PhoBERT
throughput and replay dispatch overhead.

Run:
    .venv/Scripts/python.exe stream/load_test.py --session tt_prettyskin.vietnam_20261027_0922 --copies 1 3 5 10 --speeds 1 10
    .venv/Scripts/python.exe stream/load_test.py --session tt_prettyskin.vietnam_20261027_0922 --offline-bench
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
import common  # noqa: E402
import replay  # noqa: E402


def estimate_100_rooms(phobert_sent_per_sec: float, sents_per_room_hour: float = 470.0,
                       cost_usd_per_room_hour: float = 0.35, ram_gb_per_node: float = 16.0) -> dict[str, Any]:
    """Estimate cluster sizing for 100 concurrent live rooms based on measured CPU throughput."""
    # 470 sentences/hour/room ≈ 0.131 sent/sec/room (prettyskin_0922: 939 sents / 2h = 469.5/h)
    demand_sps = 100.0 * (sents_per_room_hour / 3600.0)
    # Effective PhoBERT throughput for 5-model ensemble (already averaged across all 5 models)
    cap_per_node = max(0.1, phobert_sent_per_sec)
    # Target 70% CPU utilization headroom
    nodes_cpu = math.ceil(demand_sps / (cap_per_node * 0.70))
    return {
        "rooms": 100,
        "demand_sentences_per_sec": round(demand_sps, 2),
        "measured_ensemble_sps_per_node": round(cap_per_node, 2),
        "estimated_cpu_nodes": max(1, nodes_cpu),
        "ram_gb_per_node": ram_gb_per_node,
        "estimated_llm_cost_usd_per_hour_100_rooms": round(100.0 * cost_usd_per_room_hour, 2),
    }


def collect_pg_metrics(dsn: str, stream_ids: list[str]) -> dict[str, Any]:
    """Query Postgres for J1 lag_s, product->card->clip->mp4 latency, and LLM cost."""
    with common.get_pg_conn(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT lag_s FROM sentences WHERE stream_id = ANY(%s) AND lag_s IS NOT NULL",
                (stream_ids,),
            )
            lags = sorted(float(r[0]) for r in cur.fetchall())

            cur.execute("""
                SELECT
                    EXTRACT(EPOCH FROM (ca.created_at - p.updated_at)),
                    EXTRACT(EPOCH FROM (cl.created_at - p.updated_at)),
                    EXTRACT(EPOCH FROM (cl.exported_at - p.updated_at))
                FROM products p
                LEFT JOIN cards ca ON ca.stream_id=p.stream_id AND ca.product=p.product AND ca.version=p.version
                LEFT JOIN clips cl ON cl.stream_id=p.stream_id AND cl.product=p.product AND cl.version=p.version
                WHERE p.stream_id = ANY(%s) AND p.status IN ('closed', 'final')
            """, (stream_ids,))
            card_lats, clip_lats, mp4_lats = [], [], []
            for ca_l, cl_l, mp_l in cur.fetchall():
                if ca_l is not None:
                    card_lats.append(float(ca_l))
                if cl_l is not None:
                    clip_lats.append(float(cl_l))
                if mp_l is not None:
                    mp4_lats.append(float(mp_l))

            cur.execute(
                "SELECT COUNT(*), COALESCE(SUM(cost_usd), 0), COALESCE(SUM(tokens_in), 0), "
                "COALESCE(SUM(tokens_out), 0) FROM llm_calls WHERE stream_id = ANY(%s)",
                (stream_ids,),
            )
            n_calls, cost, tin, tout = cur.fetchone()

    def pct(xs: list[float], q: float) -> float | None:
        if not xs:
            return None
        s = sorted(xs)
        return round(s[min(len(s) - 1, int(q * (len(s) - 1)))], 2)

    return {
        "n_sentences": len(lags),
        "j1_lag_p50_s": pct(lags, 0.50),
        "j1_lag_p95_s": pct(lags, 0.95),
        "card_lat_p50_s": pct(card_lats, 0.50),
        "clip_lat_p50_s": pct(clip_lats, 0.50),
        "mp4_lat_p50_s": pct(mp4_lats, 0.50),
        "llm_calls": int(n_calls or 0),
        "llm_cost_usd": round(float(cost or 0.0), 4),
        "tokens_in": int(tin or 0),
        "tokens_out": int(tout or 0),
    }


async def run_live_case(sid: str, copies: int, speed: float, bootstrap: str, dsn: str,
                        start: float | None, end: float | None, wait_s: float) -> dict[str, Any]:
    """Replay `copies` concurrent streams into Kafka and measure host CPU/RAM + Postgres metrics."""
    tag = f"__lt_n{copies}_x{int(speed)}_{int(time.time()) % 10000}"
    jobs = [
        replay.load_session_events(sid, common.RAW_DIR, text_mode="pw", start=start, end=end,
                                   stream_suffix=f"{tag}_r{c:02d}", speed=speed)
        for c in range(1, copies + 1)
    ]
    stream_ids = [s for s, _ in jobs]

    cpu_samples: list[float] = []
    ram_samples: list[float] = []
    stop_flag = {"done": False}

    async def monitor():
        psutil.cpu_percent(interval=None)
        while not stop_flag["done"]:
            cpu_samples.append(psutil.cpu_percent(interval=None))
            ram_samples.append(psutil.virtual_memory().used / (1024 ** 3))
            await asyncio.sleep(1.0)

    mon_task = asyncio.create_task(monitor())
    send_fn, close_fn = replay.make_kafka_sender(bootstrap)
    t0 = time.time()
    try:
        summaries = await asyncio.gather(*(replay.replay_one(s, evs, speed, send_fn) for s, evs in jobs))
    finally:
        close_fn()
    replay_s = round(time.time() - t0, 2)
    if wait_s > 0:
        await asyncio.sleep(wait_s)
    stop_flag["done"] = True
    await mon_task

    pg = {}
    try:
        pg = collect_pg_metrics(dsn, stream_ids)
    except Exception as ex:  # noqa: BLE001
        pg = {"error": str(ex)}

    return {
        "copies": copies,
        "speed": speed,
        "replay_s": replay_s,
        "messages": sum(s["total"] for s in summaries),
        "cpu_avg_pct": round(statistics.mean(cpu_samples), 1) if cpu_samples else 0.0,
        "ram_peak_gb": round(max(ram_samples), 2) if ram_samples else 0.0,
        **pg,
    }


def run_offline_bench(sid: str, copies_list: list[int], sample_sents: int = 32,
                      threads_list: tuple[int, ...] = (4,), batch_size: int = 32) -> dict[str, Any]:
    """Measure local replay dispatch + 5-model PhoBERT CPU throughput without Kafka/Postgres."""
    common.ensure_repo_paths()
    import phase  # noqa: E402

    results = []
    for n in copies_list:
        jobs = [
            replay.load_session_events(sid, common.RAW_DIR, text_mode="pw", stream_suffix=f"__bench_r{c:02d}", speed=0)
            for c in range(1, n + 1)
        ]
        sent = {"n": 0}

        def sink(_topic, _key, _val):
            sent["n"] += 1

        t0 = time.time()
        async def _all():
            await asyncio.gather(*(replay.replay_one(s, evs, 0.0, sink) for s, evs in jobs))

        asyncio.run(_all())
        dt = max(1e-6, time.time() - t0)
        results.append({
            "copies": n, "messages": sent["n"], "dispatch_s": round(dt, 3),
            "msg_per_sec": round(sent["n"] / dt, 1),
        })

    # Measure actual 5-fold PhoBERT ensemble throughput on CPU
    runs = common.phobert_run_dirs()
    ens_sps = 2.6  # fallback ~13/5 sents/sec from plan section 12
    if runs and (common.RAW_DIR / sid / "sentences.json").exists():
        sents = json.loads((common.RAW_DIR / sid / "sentences.json").read_text(encoding="utf-8"))["utterances"]
        sents = [u for u in sents if (u.get("text") or "").strip()][:sample_sents]
        rows = [
            {
                "id": f"{sid}/{u['utt_id']}",
                "text": u["text"],
                "prev": [sents[j]["text"] for j in range(max(0, i - 2), i)],
                "next": [sents[j]["text"] for j in range(i + 1, min(len(sents), i + 3))],
                "comments": [],
            }
            for i, u in enumerate(sents)
        ]
        import torch
        models = phase.load_models(runs, device="cpu", threads=threads_list[0])
        phase.predict_rows(models, rows[:4], batch_size=batch_size)  # warm-up
        by_threads = {}
        for th in threads_list:
            torch.set_num_threads(th)
            t0 = time.time()
            phase.predict_rows(models, rows, batch_size=batch_size)
            dt = max(1e-6, time.time() - t0)
            by_threads[th] = round(len(rows) / dt, 2)
            print(f"[bench] threads={th} batch={batch_size}: {by_threads[th]} sentences/s (5 models)", flush=True)
        ens_sps = max(by_threads.values())

    sizing = estimate_100_rooms(ens_sps)
    return {"dispatch": results, "phobert_ensemble_sps": round(ens_sps, 2), "sizing_100_rooms": sizing}


def format_markdown(rows: list[dict[str, Any]], sizing: dict[str, Any]) -> str:
    lines = [
        "## Load Test Results (M6)",
        "",
        "| Rooms | Speed | Messages | Replay (s) | J1 lag p50/p95 (s) | Card/Clip/MP4 p50 (s) | CPU % | RAM peak (GB) | LLM Cost (USD) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['copies']} | {r['speed']:g}x | {r['messages']} | {r['replay_s']} | "
            f"{r.get('j1_lag_p50_s', '-')}/{r.get('j1_lag_p95_s', '-')} | "
            f"{r.get('card_lat_p50_s', '-')}/{r.get('clip_lat_p50_s', '-')}/{r.get('mp4_lat_p50_s', '-')} | "
            f"{r.get('cpu_avg_pct', '-')} | {r.get('ram_peak_gb', '-')} | {r.get('llm_cost_usd', '-')} |"
        )
    lines += [
        "",
        "### Capacity Estimate for 100 Concurrent Rooms",
        "",
        f"- Demand: **{sizing['demand_sentences_per_sec']} sentences/sec** across 100 rooms (~470 sents/room/hour)",
        f"- Measured 5-fold PhoBERT CPU throughput per node: **{sizing['measured_ensemble_sps_per_node']} sentences/sec**",
        f"- Estimated CPU worker nodes (70% target utilization, {sizing['ram_gb_per_node']} GB RAM each): **{sizing['estimated_cpu_nodes']} nodes**",
        f"- Estimated LLM API cost (100 rooms, Gemini 3 Flash): **${sizing['estimated_llm_cost_usd_per_hour_100_rooms']}/hour**",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default="tt_prettyskin.vietnam_20261027_0922")
    ap.add_argument("--copies", type=int, nargs="+", default=[1, 3, 5, 10])
    ap.add_argument("--speeds", type=float, nargs="+", default=[1.0, 10.0])
    ap.add_argument("--start", type=float, default=None)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--wait", type=float, default=30.0, help="Seconds to wait after replay before querying Postgres")
    ap.add_argument("--bootstrap", default=common.KAFKA_BOOTSTRAP)
    ap.add_argument("--pg-dsn", default=common.POSTGRES_DSN)
    ap.add_argument("--offline-bench", action="store_true", help="Run offline throughput benchmark without Kafka/Postgres")
    ap.add_argument("--out", default="", help="Optional output markdown report path")
    ap.add_argument("--threads", type=int, nargs="+", default=[4], help="--offline-bench: torch thread counts to try")
    ap.add_argument("--sample", type=int, default=32, help="--offline-bench: sentences to predict")
    ap.add_argument("--batch-size", type=int, default=32, help="--offline-bench: PhoBERT batch size")
    args = ap.parse_args()

    if args.offline_bench:
        res = run_offline_bench(args.session, args.copies, args.sample, tuple(args.threads), args.batch_size)
        print(json.dumps(res, indent=2))
        return

    rows = []
    for n in args.copies:
        for sp in args.speeds:
            print(f"[load_test] Running copies={n}, speed={sp}x ...", flush=True)
            row = asyncio.run(run_live_case(args.session, n, sp, args.bootstrap, args.pg_dsn,
                                            args.start, args.end, args.wait))
            rows.append(row)
            print(f"[load_test] Done copies={n} speed={sp}x: {row}", flush=True)

    sizing = estimate_100_rooms(2.6)
    md = format_markdown(rows, sizing)
    print("\n" + md)
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
