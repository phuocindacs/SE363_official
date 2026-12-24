"""Standalone clip export worker (outside Spark): audio post-processing + mp4 export via ffmpeg.

Consumes `live.clips` from Kafka with a 4-worker thread pool, invokes `highlight/hau_ky.py`
(`process`), saves mp4 to `data/stream/clips/<stream_id>/<product>_v<version>_<clip_id>.mp4` plus a
.jpg still next to it,
and updates Postgres `clips` (file, flags, lufs_before, lufs_after, export_error, exported_at).

For live chunked sessions (`parts.csv`), waits until the 5-minute part covering `end` is written
to `parts.csv` (up to --part-wait seconds, default 330s) before merging and exporting.

Run:
    .venv/Scripts/python.exe stream/export_worker.py --bootstrap localhost:9092 --workers 4
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
import types
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
import common  # noqa: E402

common.ensure_repo_paths()
import frames  # noqa: E402
import hau_ky  # noqa: E402


def clip_output_path(stream_id: str, product: str, version: int, clip_id: str,
                     clips_root: Path | None = None) -> Path:
    base = clips_root or common.CLIPS_DIR
    return base / stream_id / f"{product}_v{int(version)}_{clip_id}.mp4"


# Local copies of session videos, tried before the rclone source: reading over `rclone serve http` can stall (one
# export hung 22 hours on 27/11 when the Drive stream ended early).
LOCAL_VIDEO_ROOTS = [common.RAW_DIR, common.DATA_DIR / ".cache" / "gdrive_LiveClip_raw_chain",
                     common.DATA_DIR / "uploads"]  # uploads: videos opened from the web page


def local_video_root(src_sid: str) -> str | None:
    for root in LOCAL_VIDEO_ROOTS:
        if (root / src_sid / "video.mp4").exists():
            return str(root)
    return None


def thumb_path(mp4: Path) -> Path:
    return mp4.with_name(mp4.stem + ".jpg")


def make_thumb(ffmpeg: str, mp4: Path) -> Path | None:
    """First-second still of the exported clip (480 px wide) for the web page's clip list."""
    out = thumb_path(mp4)
    hau_ky.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-ss", "1", "-i", str(mp4), "-frames:v", "1",
                "-vf", "scale=480:-2", "-q:v", "4", str(out)])
    return out if out.exists() else None


def is_superseded(dsn: str, msg: dict[str, Any]) -> bool:
    """True when the product already has a newer version: its clips replace this one, so do not spend CPU on it."""
    try:
        with common.get_pg_conn(dsn) as conn, conn.cursor() as cur:
            cur.execute("SELECT MAX(version) FROM products WHERE stream_id = %s AND product = %s",
                        (msg["stream_id"], msg["product"]))
            row = cur.fetchone()
            return bool(row and row[0] and int(row[0]) > int(msg.get("version") or 1))
    except Exception:  # noqa: BLE001
        return False


END_SLACK_S = 5.0  # the last sentence may end a little after the last frame (25/12: 0.6 s in a real room)


def wait_for_part(session_dir: Path, end_s: float, timeout_s: float = 330.0, poll_s: float = 5.0) -> bool:
    """Wait until `parts.csv` covers `end_s` (for live 5-min chunked recording). A room whose recording has finished
    gets no more parts, so its last clip is cut up to the last frame instead of waiting and being dropped."""
    parts_csv = session_dir / "parts.csv"
    deadline = time.time() + timeout_s
    while time.time() <= deadline:
        # collect_live writes meta.json after the last part is in parts.csv, so look at it before reading the parts
        slack = END_SLACK_S if (session_dir / "meta.json").exists() else 0.5
        if parts_csv.exists():
            rows = hau_ky._read_parts(parts_csv)
            if rows:
                base = rows[0][1]
                covered = rows[-1][2] - base
                if covered >= end_s - slack:
                    return True
        time.sleep(poll_s)
    return False


def export_one_clip(msg: dict[str, Any], *, video_root: str, ffmpeg: str,
                    clips_root: Path | None = None, tmp_dir: Path | None = None,
                    no_video_checks: bool = False, part_wait_s: float = 330.0,
                    live_raw_dir: Path | None = None) -> dict[str, Any]:
    """Post-process and export a single `live.clips` event into an mp4 file."""
    sid = msg["stream_id"]
    # Strip load-test suffix (__r01) when locating source video
    src_sid = sid.split("__", 1)[0]
    product = msg["product"]
    version = int(msg.get("version") or 1)
    clip_id = msg["clip_id"]
    start = float(msg["start"])
    end = float(msg["end"])

    out_mp4 = clip_output_path(sid, product, version, clip_id, clips_root)
    tmp = tmp_dir or (common.DATA_DIR / ".cache" / "hau_ky")
    tmp.mkdir(parents=True, exist_ok=True)

    hau_ky.TARGET_LUFS = float(os.environ.get("LIVECLIP_TARGET_LUFS", str(hau_ky.TARGET_LUFS)))

    # Check if this is a live chunked session with parts.csv
    cand_live = (live_raw_dir or (common.DATA_DIR / "raw")) / src_sid
    session_dir = None
    if (cand_live / "parts.csv").exists():
        session_dir = cand_live
        if not wait_for_part(session_dir, end, timeout_s=part_wait_s):
            return {"error": f"timed out waiting for part covering {end:.1f}s in {session_dir}"}
    elif (common.RAW_DIR / src_sid / "parts.csv").exists():
        session_dir = common.RAW_DIR / src_sid

    clip_spec = {
        "id": clip_id,
        "stream_id": src_sid,
        "start": start,
        "end": end,
        "session_dir": str(session_dir) if session_dir else None,
    }
    opt = types.SimpleNamespace(no_video=no_video_checks, mp3=False, export_mp4=out_mp4)
    root = video_root if session_dir else (local_video_root(src_sid) or video_root)
    res = hau_ky.process(clip_spec, root, ffmpeg, None, opt, tmp)
    if res.get("file") and Path(res["file"]).exists():
        make_thumb(ffmpeg, Path(res["file"]))
    return res


def update_clip_pg(dsn: str, msg: dict[str, Any], res: dict[str, Any]) -> None:
    sid = msg["stream_id"]
    clip_id = msg["clip_id"]
    version = int(msg.get("version") or 1)
    flags = res.get("flags") or []
    lufs_before = (res.get("measure") or {}).get("lufs")
    lufs_after = (res.get("after") or {}).get("lufs")
    file_path = res.get("file") or ""
    if file_path:
        try:
            file_path = Path(file_path).relative_to(common.DATA_DIR).as_posix()
        except ValueError:
            pass
    err = res.get("error") or res.get("file_error") or ""
    with common.get_pg_conn(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE clips SET file = %s, flags = %s, lufs_before = %s, lufs_after = %s, "
                "export_error = %s, exported_at = NOW() "
                "WHERE stream_id = %s AND clip_id = %s AND version = %s",
                (file_path, flags, lufs_before, lufs_after, err[:400], sid, clip_id, version),
            )


def reuse_export(dsn: str, msg: dict[str, Any]) -> str:
    """A product's new version (host came back to it) re-selects clips over all its segments, so most clips are the same
    span as in the previous version. Point the new row at the file already cut for that span instead of cutting and
    storing it again. Returns the reused file path, or "" when the span is new."""
    try:
        with common.get_pg_conn(dsn) as conn, conn.cursor() as cur:
            cur.execute("""
                SELECT file, flags, lufs_before, lufs_after FROM clips
                WHERE stream_id = %s AND clip_id = %s AND version <> %s AND file <> '' AND export_error = ''
                  AND ABS("start" - %s) < 0.5 AND ABS("end" - %s) < 0.5
                ORDER BY version DESC LIMIT 1""",
                        (msg["stream_id"], msg["clip_id"], int(msg.get("version") or 1), float(msg["start"]),
                         float(msg["end"])))
            row = cur.fetchone()
            if not row or not (common.DATA_DIR / row[0]).exists():
                return ""
            cur.execute("UPDATE clips SET file = %s, flags = %s, lufs_before = %s, lufs_after = %s, export_error = '', "
                        "exported_at = NOW() WHERE stream_id = %s AND clip_id = %s AND version = %s",
                        (row[0], row[1], row[2], row[3], msg["stream_id"], msg["clip_id"], int(msg.get("version") or 1)))
            return row[0]
    except Exception as ex:  # noqa: BLE001
        print(f"[export] reuse check failed {msg.get('clip_id')}: {ex}", flush=True)
        return ""


def already_exported(dsn: str, msg: dict[str, Any]) -> str:
    """12/12: when a room ends J2 finalizes every product again and J3 re-sends the clips of the same version. A clip
    already cut for the same span keeps its file: cutting again only doubles the work at the end of the room, and a
    failed second cut (norinpham m01, 12/12) replaced a good file with an error on the page. Returns the file or ""."""
    try:
        with common.get_pg_conn(dsn) as conn, conn.cursor() as cur:
            cur.execute("""
                SELECT file FROM clips WHERE stream_id = %s AND clip_id = %s AND version = %s AND file <> ''
                  AND export_error = '' AND ABS("start" - %s) < 0.5 AND ABS("end" - %s) < 0.5""",
                        (msg["stream_id"], msg["clip_id"], int(msg.get("version") or 1), float(msg["start"]),
                         float(msg["end"])))
            row = cur.fetchone()
    except Exception as ex:  # noqa: BLE001
        print(f"[export] done check failed {msg.get('clip_id')}: {ex}", flush=True)
        return ""
    return row[0] if row and (common.DATA_DIR / row[0]).exists() else ""


def pending_clips(dsn: str) -> list[dict[str, Any]]:
    try:
        with common.get_pg_conn(dsn) as conn, conn.cursor() as cur:
            cur.execute("""
                SELECT c.stream_id, c.product, c.version, c.clip_id, c."start", c."end" FROM clips c
                WHERE c.file = '' AND c.export_error = '' AND c.version = (SELECT MAX(p.version) FROM products p
                      WHERE p.stream_id = c.stream_id AND p.product = c.product)
                ORDER BY c.created_at""")
            rows = cur.fetchall()
    except Exception as ex:  # noqa: BLE001
        print(f"[export] could not read pending clips: {ex}", flush=True)
        return []
    if rows:
        print(f"[export] re-queueing {len(rows)} clips without a file", flush=True)
    return [{"stream_id": a, "product": b, "version": v, "clip_id": c, "start": s, "end": e}
            for a, b, v, c, s, e in rows]


def handle_clip(msg: dict[str, Any], args, root, ffmpeg: str, retry_wait_s: float = 5.0) -> dict[str, Any]:
    """One live.clips message: skip (superseded, already cut, same span in an older version) or cut it, retrying
    once; then record the result in Postgres. Returns the export result ({} when skipped)."""
    t0 = time.time()
    if is_superseded(args.pg_dsn, msg):  # checked when the job starts, so a backlog drains fast
        print(f"[export] {msg['stream_id']} {msg['clip_id']} v{msg.get('version', 1)} -> skipped "
              f"(product has a newer version)", flush=True)
        return {}
    done = already_exported(args.pg_dsn, msg)
    if done:
        print(f"[export] {msg['stream_id']} {msg['clip_id']} v{msg.get('version', 1)} -> already cut "
              f"({done})", flush=True)
        return {}
    reused = reuse_export(args.pg_dsn, msg)
    if reused:
        print(f"[export] {msg['stream_id']} {msg['clip_id']} v{msg.get('version', 1)} -> reused {reused}",
              flush=True)
        return {}
    for attempt in (1, 2):
        res = export_one_clip(
            msg, video_root=root, ffmpeg=ffmpeg,
            no_video_checks=args.no_video_checks,
            part_wait_s=args.part_wait,
        )
        # 12/12: an ffmpeg step now and then leaves a broken temp file ("moov atom not found",
        # "Invalid data" on sau.wav) and the same clip cuts fine a moment later: try once more
        if res.get("file") or "timed out waiting" in str(res.get("error") or "") or attempt == 2:
            break
        print(f"[export] {msg['stream_id']} {msg['clip_id']} failed "
              f"({str(res.get('error') or res.get('file_error'))[-120:]}), retrying", flush=True)
        time.sleep(retry_wait_s)
    try:
        update_clip_pg(args.pg_dsn, msg, res)
    except Exception as ex:  # noqa: BLE001
        print(f"[export] Postgres update error {msg.get('clip_id')}: {ex}", flush=True)
    status = "OK" if res.get("file") else f"ERR: {res.get('error') or res.get('file_error')}"
    print(f"[export] {msg['stream_id']} {msg['clip_id']} v{msg.get('version', 1)} "
          f"(took {time.time() - t0:.1f}s) -> {status}", flush=True)
    return res


def run_worker(args) -> None:
    from kafka import KafkaConsumer  # type: ignore

    ffmpeg = frames.find_ffmpeg()
    src = types.SimpleNamespace(
        is_remote=not Path(args.src).exists(),
        src=args.src.rstrip("/\\"),
        local=Path(args.src),
    )
    consumer = KafkaConsumer(
        common.TOPIC_CLIPS,
        bootstrap_servers=args.bootstrap,
        group_id=args.group,
        auto_offset_reset=args.offset,
        value_deserializer=common.decode_json,
    )
    print(f"[export] Listening on {common.TOPIC_CLIPS} (bootstrap={args.bootstrap}, workers={args.workers}, "
          f"src={args.src}, target_lufs={os.environ.get('LIVECLIP_TARGET_LUFS', '-14.0')})", flush=True)

    with frames.video_root(src) as root:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            def _handle(msg: dict[str, Any]) -> None:
                handle_clip(msg, args, root, ffmpeg)

            # Kafka auto-commits on read, so jobs still queued when the worker stops are lost; on start, re-queue the
            # clips of each product's latest version that have no file yet.
            for msg in pending_clips(args.pg_dsn):
                pool.submit(_handle, msg)
            try:
                for rec in consumer:
                    pool.submit(_handle, rec.value)
            except KeyboardInterrupt:
                print("[export] Shutting down ...", flush=True)
            finally:
                consumer.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bootstrap", default=common.KAFKA_BOOTSTRAP)
    ap.add_argument("--pg-dsn", default=common.POSTGRES_DSN)
    ap.add_argument("--group", default="liveclip-export")
    ap.add_argument("--offset", default="latest", choices=["earliest", "latest"])
    ap.add_argument("--src", default="gdrive:LiveClip/raw", help="Local video dir or rclone remote")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--part-wait", type=float, default=330.0)
    ap.add_argument("--no-video-checks", action="store_true")
    args = ap.parse_args()
    run_worker(args)


if __name__ == "__main__":
    main()
