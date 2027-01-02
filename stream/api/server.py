"""LiveClip-VN serving layer (28/11): FastAPI in front of Postgres, for the web page in stream/web/.

The Spark jobs write sentences, products, cards and clips into Postgres; this server reads them and pushes changes
to the browser over Server-Sent Events (one request per open page, no page reloads), serves the exported clips and
their stills, the live room video as HLS (written by stream/asr_launcher.py), and the cached session video for
replays. It never calls the models.

    .venv/Scripts/python.exe -m uvicorn stream.api.server:app --host 0.0.0.0 --port 8700
    # Docker: service `api` in docker/compose.yml (host port API_PORT, default 8700)

Endpoints:
    GET  /                                 web page
    GET  /api/rooms                        sessions, newest first
    GET  /api/rooms/{sid}/snapshot         everything the page needs for one room
    GET  /api/rooms/{sid}/stream           SSE: `sentences`, `products`, `comments`, `stats`, `health` events
    GET  /api/features                     optional steps the "Mở phòng" form can switch on (stream/features.py)
    POST /api/clips/choice                 shop keeps / drops a clip  {stream_id, clip_id, version, choice}
    GET  /media/clips/<sid>/<file>         exported mp4 / jpg (HTTP range, seekable)
    GET  /media/hls/<sid>/index.m3u8       live room video (HLS)
    GET  /media/raw/<sid>/video.mp4        cached session video (replays)
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "stream"))
import common  # noqa: E402
import features  # noqa: E402
import shop_catalog  # noqa: E402
sys.path.insert(0, str(ROOT / "stream" / "api"))
import manager  # noqa: E402
import guard  # noqa: E402

WEB_DIR = ROOT / "stream" / "web"
HLS_DIR = common.STREAM_DIR / "hls"
POLL_S = float(os.environ.get("LIVECLIP_API_POLL_S", "1.0"))
MAX_SENTENCES = 400

app = FastAPI(title="LiveClip-VN API", docs_url="/api/docs")
guard.install(app)  # mã truy cập + /api/health (xem api/guard.py); không đặt LIVECLIP_ACCESS_CODE thì để mở


def _mount(path: str, directory: Path, name: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    app.mount(path, StaticFiles(directory=str(directory)), name=name)


_mount("/media/clips", common.CLIPS_DIR, "clips")
_mount("/media/hls", HLS_DIR, "hls")
_mount("/media/raw", common.RAW_DIR, "raw")
_mount("/media/raw_chain", common.DATA_DIR / ".cache" / "gdrive_LiveClip_raw_chain", "raw_chain")
LIVE_RAW = common.DATA_DIR / "raw"  # collect_live.py --chunk-seconds writes parts/part_*.ts + parts.csv here
_mount("/media/live", LIVE_RAW, "live")
_mount("/media/uploads", manager.UPLOADS, "uploads")
_mount("/static", WEB_DIR, "static")


def q(sql: str, params: tuple = ()) -> list[dict[str, Any]]:
    with common.get_pg_conn() as conn, conn.cursor() as cur:
        common.ensure_schema_updates(conn)  # columns added after the volume was made (cards.claim_sources)
        cur.execute(sql, params)
        if cur.description is None:
            return []
        cols = [c.name for c in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]


def jsonable(v: Any) -> Any:
    if isinstance(v, datetime):
        return v.astimezone(timezone.utc).timestamp()
    if isinstance(v, dict):
        return {k: jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    return v


# ---------- queries ----------

def rooms() -> list[dict]:
    return q("""
        SELECT s.stream_id, s.shop, s.channel, s.source, s.speed, s.status, s.started_at, s.ended_at,
               (SELECT COUNT(*) FROM sentences x WHERE x.stream_id = s.stream_id) AS n_sentences,
               (SELECT COUNT(DISTINCT product) FROM products p WHERE p.stream_id = s.stream_id) AS n_products,
               (SELECT COUNT(*) FROM clips c WHERE c.stream_id = s.stream_id AND c.file <> '') AS n_clip_files
        FROM sessions s ORDER BY s.started_at DESC""")


def video_info(sid: str, sess: dict) -> dict:
    """Where the page can play this room's video, and how to line it up with `t`."""
    if sess.get("source") == "live" and sess.get("status") == "running":
        # the launcher's HLS copy may not have its first segment yet: the page retries until it does
        return {"kind": "hls", "live": True, "url": f"/media/hls/{sid}/index.m3u8"}
    base = sid.split("__", 1)[0]
    if (LIVE_RAW / base / "parts.csv").exists():
        return {"kind": "hls", "live": False, "url": f"/api/rooms/{base}/parts.m3u8"}
    offset = float(manager.read_room(sid).get("start") or 0.0)  # rooms opened from the page may start mid-video
    for mount, d in (("raw", common.RAW_DIR), ("raw_chain", common.DATA_DIR / ".cache" / "gdrive_LiveClip_raw_chain"),
                     ("uploads", manager.UPLOADS)):
        if (d / base / "video.mp4").exists():
            return {"kind": "file", "url": f"/media/{mount}/{base}/video.mp4", "offset": offset}
    return {"kind": "none", "url": ""}


def sentences_since(sid: str, since: float) -> list[dict]:
    return q("""
        SELECT utt_id, "start", "end", text, asr, phase, phase_final, probs, product, lag_s, updated_at
        FROM sentences WHERE stream_id = %s AND updated_at > to_timestamp(%s)
        ORDER BY "start" DESC LIMIT %s""", (sid, since, MAX_SENTENCES))[::-1]


def products(sid: str) -> list[dict]:
    """Latest version of every product with its card and its clips (đạt first, then tạm, then the rest)."""
    prods = q(f"""
        SELECT DISTINCT ON (p.product) p.product, p.version, p.name AS seg_name, p.segments, p.status,
               p.opened_t, p.closed_t, p.viewers_avg, p.viewers_pct, p.updated_at,
               {common.CARD_NAME} AS name, c.brand, c.category, c.sale_price, c.list_price, c.claims, c.claim_sources,
               c.price_hint, c.price_time, c.sale_quote, c.sale_quote_ok, c.sale_quote_t, c.prices, c.items, c.catalog,
               COALESCE(h.choice, '') AS name_choice,
               c.created_at AS card_at
        FROM products p
        LEFT JOIN cards c ON c.stream_id = p.stream_id AND c.product = p.product AND c.version = p.version
        {common.CARD_NAME_JOIN}
        WHERE p.stream_id = %s
        ORDER BY p.product, p.version DESC""", (sid,))
    clips = q("""
        SELECT clip_id, version, product, "start", "end", seg_no, rank, status, intro, deal, why, flags,
               lufs_before, lufs_after, file, export_error, shop_choice, viewers_avg, viewers_pct, created_at,
               exported_at, COALESCE(jsonb_array_length(scores->'evidence'->'canh_thu'), 0) > 0 AS try_on,
               scores->'points' AS points
        FROM clips WHERE stream_id = %s
        ORDER BY """ + common.CLIP_ORDER, (sid,))
    by: dict[tuple, list] = {}
    for c in clips:
        f = (c.get("file") or "").replace("\\", "/")
        prefix = "stream/clips/"  # export_worker stores paths relative to LIVECLIP_DATA
        c["url"] = "/media/clips/" + f[len(prefix):] if f.startswith(prefix) else ""
        jpg = common.DATA_DIR / Path(f).with_suffix(".jpg") if c["url"] else None
        c["thumb"] = c["url"][:-4] + ".jpg" if jpg is not None and jpg.exists() else ""
        by.setdefault((c["product"], c["version"]), []).append(c)
    import report_html
    for p in prods:
        p["clips"] = by.get((p["product"], p["version"]), [])
        p["items"] = report_html.segment_items(p)  # same rule as the report: empty when there is nothing to add
    prods = [p for p in prods if p["status"] != "dropped"]  # merged away at the end of the live (J2 min_run)
    prods.sort(key=lambda p: (p["opened_t"] if p["opened_t"] is not None else 1e12, p["product"]))
    return prods


def comments_since(sid: str, seq: int, limit: int = 60) -> list[dict]:
    rows = q("""SELECT seq, t, payload FROM raw_events WHERE stream_id = %s AND kind = 'comment' AND seq > %s
                ORDER BY seq DESC LIMIT %s""", (sid, seq, limit))[::-1]
    out = []
    for r in rows:
        d = r["payload"] if isinstance(r["payload"], dict) else json.loads(r["payload"])
        out.append({"seq": r["seq"], "t": r["t"], "text": d.get("text") or "", "user": (d.get("user_hash") or "")[:6]})
    return out


def stats(sid: str) -> dict:
    per_min = q("""SELECT window_start, comments, commenters, viewers_avg, viewers_max, likes, gifts,
                          share_ban, share_gia_chot, share_khac
                   FROM room_stats WHERE stream_id = %s AND window_len = 60 ORDER BY window_start""", (sid,))
    viewer = q("""SELECT t, payload FROM raw_events WHERE stream_id = %s AND kind = 'viewer'
                  ORDER BY t DESC LIMIT 1""", (sid,))
    now_viewers = None
    if viewer:
        d = viewer[0]["payload"] if isinstance(viewer[0]["payload"], dict) else json.loads(viewer[0]["payload"])
        now_viewers = d.get("viewers")
    return {"per_min": per_min, "viewers_now": now_viewers}


def health(sid: str) -> dict:
    lag = q("""SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY lag_s) AS p50, MAX(lag_s) AS mx, COUNT(*) AS n
               FROM (SELECT lag_s FROM sentences WHERE stream_id = %s AND lag_s IS NOT NULL
                     ORDER BY updated_at DESC LIMIT 50) x""", (sid,))[0]
    last = q("""SELECT MAX("end") AS last_t, COUNT(*) AS n, COUNT(*) FILTER (WHERE probs IS NOT NULL) AS with_phase
                FROM sentences WHERE stream_id = %s""", (sid,))[0]
    llm = q("""SELECT job, COUNT(*) AS calls, COALESCE(SUM(cost_usd), 0) AS usd,
                      COUNT(*) FILTER (WHERE error IS NOT NULL AND error <> '') AS errors,
                      AVG(seconds) AS avg_s
               FROM llm_calls WHERE stream_id = %s GROUP BY job""", (sid,))
    exp = q("""SELECT COUNT(*) FILTER (WHERE file <> '') AS done, COUNT(*) AS total,
                      COUNT(*) FILTER (WHERE export_error <> '') AS failed
               FROM clips c WHERE stream_id = %s AND version = (SELECT MAX(version) FROM products p
                     WHERE p.stream_id = c.stream_id AND p.product = c.product)""", (sid,))[0]
    return {"phase_lag_p50": lag["p50"], "phase_lag_max": lag["mx"], "last_t": last["last_t"],
            "sentences": last["n"], "with_phase": last["with_phase"], "llm": llm, "export": exp,
            "server_time": time.time()}


def session(sid: str) -> dict:
    rows = q("SELECT * FROM sessions WHERE stream_id = %s", (sid,))
    if not rows:
        raise HTTPException(404, f"unknown room {sid}")
    return rows[0]


# ---------- routes ----------

@app.get("/")
def index() -> FileResponse:
    # no-cache: the page names its css/js with ?v=N, so a stale cached index would keep loading old assets
    return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/rooms")
async def api_rooms() -> list[dict]:
    return jsonable(await run_in_threadpool(rooms))


@app.get("/api/rooms/{sid}/snapshot")
async def api_snapshot(sid: str) -> dict:
    def build() -> dict:
        sess = session(sid)
        return {"session": sess, "video": video_info(sid, sess), "sentences": sentences_since(sid, 0),
                "products": products(sid), "comments": comments_since(sid, 0), "stats": stats(sid),
                "health": health(sid)}
    return jsonable(await run_in_threadpool(build))


@app.get("/api/rooms/{sid}/stream")
async def api_stream(sid: str) -> StreamingResponse:
    """Push only what changed: new/updated sentences, the product list when any product/card/clip changed, new
    comments; stats and health every few seconds."""
    await run_in_threadpool(session, sid)

    async def gen():
        since = time.time() - 1.0
        prod_sig, cmt_seq, tick, sess_sig = None, None, 0, None
        while True:
            try:
                now = time.time()
                sents = await run_in_threadpool(sentences_since, sid, since)
                if sents:
                    since = max(s["updated_at"].timestamp() for s in sents)
                    yield f"event: sentences\ndata: {json.dumps(jsonable(sents), ensure_ascii=False)}\n\n"
                sig = await run_in_threadpool(q, """
                    SELECT (SELECT MAX(updated_at) FROM products WHERE stream_id = %s) AS p,
                           (SELECT MAX(created_at) FROM cards WHERE stream_id = %s) AS c,
                           (SELECT MAX(GREATEST(created_at, COALESCE(exported_at, created_at))) FROM clips
                             WHERE stream_id = %s) AS k,
                           (SELECT COUNT(*) FILTER (WHERE shop_choice <> '') FROM clips WHERE stream_id = %s) AS ch,
                           (SELECT MAX(updated_at) FROM name_choices WHERE stream_id = %s) AS n
                    """, (sid, sid, sid, sid, sid))
                sig = json.dumps(jsonable(sig[0]))
                # 9/12: the page read the room status once (snapshot) and its clock kept counting after the live
                # ended until a reload. Push the session row whenever its status changes.
                sess = await run_in_threadpool(q, "SELECT * FROM sessions WHERE stream_id = %s", (sid,))
                if sess:
                    ssig = f"{sess[0].get('status')}|{sess[0].get('ended_at')}"
                    if sess_sig is None:
                        sess_sig = ssig  # the page already has it from the snapshot
                    elif ssig != sess_sig:
                        sess_sig = ssig
                        yield f"event: session\ndata: {json.dumps(jsonable(sess[0]), ensure_ascii=False)}\n\n"
                if sig != prod_sig:
                    prod_sig = sig
                    prods = await run_in_threadpool(products, sid)
                    yield f"event: products\ndata: {json.dumps(jsonable(prods), ensure_ascii=False)}\n\n"
                if cmt_seq is None:
                    last = await run_in_threadpool(q, """SELECT COALESCE(MAX(seq), 0) AS s FROM raw_events
                                                          WHERE stream_id = %s AND kind = 'comment'""", (sid,))
                    cmt_seq = int(last[0]["s"])
                cm = await run_in_threadpool(comments_since, sid, cmt_seq)
                if cm:
                    cmt_seq = cm[-1]["seq"]
                    yield f"event: comments\ndata: {json.dumps(jsonable(cm), ensure_ascii=False)}\n\n"
                if tick % 5 == 0:
                    st = await run_in_threadpool(stats, sid)
                    hl = await run_in_threadpool(health, sid)
                    yield f"event: stats\ndata: {json.dumps(jsonable(st), ensure_ascii=False)}\n\n"
                    yield f"event: health\ndata: {json.dumps(jsonable(hl), ensure_ascii=False)}\n\n"
                else:
                    yield ": ping\n\n"
                tick += 1
                await asyncio.sleep(max(0.2, POLL_S - (time.time() - now)))
            except asyncio.CancelledError:
                break
            except Exception as ex:  # noqa: BLE001
                yield f"event: error\ndata: {json.dumps(str(ex))}\n\n"
                await asyncio.sleep(3)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/rooms/{sid}/parts.m3u8")
def api_parts_playlist(sid: str) -> Response:
    """HLS playlist over the 5-minute MPEG-TS parts of a live recording; t = 0 of the playlist is t = 0 of the
    pipeline. Without #EXT-X-ENDLIST while the room is still recording, so players keep polling for new parts."""
    csv_path = LIVE_RAW / sid / "parts.csv"
    if not csv_path.exists():
        raise HTTPException(404, "no parts for this room")
    rows = []
    for line in csv_path.read_text(encoding="utf-8").splitlines():
        f = line.split(",")
        if len(f) >= 3 and f[0].endswith(".ts"):
            try:
                rows.append((f[0], float(f[2]) - float(f[1])))
            except ValueError:
                continue
    target = max([d for _, d in rows] + [1.0])
    out = ["#EXTM3U", "#EXT-X-VERSION:3", f"#EXT-X-TARGETDURATION:{int(target) + 1}", "#EXT-X-MEDIA-SEQUENCE:0",
           "#EXT-X-PLAYLIST-TYPE:EVENT"]
    for name, dur in rows:
        out += [f"#EXTINF:{dur:.3f},", f"/media/live/{sid}/parts/{name}"]
    rec = q("SELECT status FROM sessions WHERE stream_id = %s", (sid,))
    if not rec or rec[0]["status"] != "running":
        out.append("#EXT-X-ENDLIST")
    return Response("\n".join(out) + "\n", media_type="application/vnd.apple.mpegurl",
                    headers={"Cache-Control": "no-cache"})


class Choice(BaseModel):
    stream_id: str
    clip_id: str
    version: int
    choice: str


@app.post("/api/clips/choice")
async def api_choice(c: Choice) -> dict:
    if c.choice not in ("keep", "drop", ""):
        raise HTTPException(400, "choice must be keep, drop or empty")
    await run_in_threadpool(q, "UPDATE clips SET shop_choice = %s WHERE stream_id = %s AND clip_id = %s "
                               "AND version = %s", (c.choice, c.stream_id, c.clip_id, c.version))
    return {"ok": True}


class NameChoice(BaseModel):
    stream_id: str
    product: str
    choice: str
    name: str = ""


def catalog_names(cat: dict | None) -> list[str]:
    """The product names of the shop's list that the page offers on a card (cards.catalog, llm/danh_muc.py)."""
    cat = cat or {}
    return [x for x in [cat.get("title"), *(cat.get("suggest") or []), (cat.get("pinned") or {}).get("title")] if x]


@app.post("/api/cards/name")
def api_card_name(c: NameChoice) -> dict:
    """2/1: the shop corrects a product's name: 'pick' one of the names offered on the card, 'host' = the name from the
    host's words, '' = undo. It holds for the later versions of the product too."""
    if c.choice not in ("pick", "host", ""):
        raise HTTPException(400, "choice must be pick, host or empty")
    row = q("SELECT catalog FROM cards WHERE stream_id = %s AND product = %s ORDER BY version DESC LIMIT 1",
            (c.stream_id, c.product))
    if not row:
        raise HTTPException(404, "Món này chưa có thẻ.")
    if c.choice == "pick" and c.name not in catalog_names(row[0]["catalog"]):
        raise HTTPException(400, "Tên này không nằm trong các gợi ý của thẻ.")
    q("INSERT INTO name_choices (stream_id, product, choice, name) VALUES (%s, %s, %s, %s) "
      "ON CONFLICT (stream_id, product) DO UPDATE SET choice=EXCLUDED.choice, name=EXCLUDED.name, updated_at=NOW()",
      (c.stream_id, c.product, c.choice, c.name if c.choice == "pick" else ""))
    return {"ok": True}


# ---------- opening and stopping rooms from the page (stream/api/manager.py) ----------

def _end_orphan_rooms() -> None:
    try:
        rows = q("""SELECT s.stream_id, s.shop, s.channel, s.source, s.speed,
                           (SELECT COALESCE(MAX("end"), 0) FROM sentences x WHERE x.stream_id = s.stream_id) AS t
                    FROM sessions s WHERE s.status = 'running'""")
        if not rows:
            return
        import replay
        send, close = replay.make_kafka_sender(manager.BOOTSTRAP)
        try:
            ended = manager.end_orphan_rooms(rows, send)
        finally:
            close()
        if ended:
            print(f"[api] ended rooms left running by the last restart: {', '.join(ended)}", flush=True)
    except Exception as ex:  # noqa: BLE001 - the page must still come up without Kafka or Postgres
        print(f"[api] could not end orphan rooms: {ex}", flush=True)


@app.on_event("startup")
def _start_launcher() -> None:
    manager.ensure_launcher()
    threading.Thread(target=_end_orphan_rooms, daemon=True).start()


class LiveReq(BaseModel):
    link: str
    minutes: float = 30
    category: str = ""
    features: dict[str, bool] | None = None  # None = an old page or a form without switches: docker/.env decides
    shop_list: str = ""


class LocalReq(BaseModel):
    key: str
    speed: float = 5
    with_events: bool = True
    start: float = 0
    end: float | None = None
    features: dict[str, bool] | None = None
    shop_list: str = ""


class UrlReq(BaseModel):
    url: str
    speed: float = 1
    features: dict[str, bool] | None = None
    shop_list: str = ""


def _bad(ex: Exception) -> HTTPException:
    return HTTPException(400, str(ex))


def _room_slot() -> None:
    """Giới hạn số phòng chạy cùng lúc (bản dùng thử); ném HTTP 429 kèm câu tiếng Việt."""
    running = sum(1 for j in manager.jobs() if j["status"] in ("starting", "downloading", "running"))
    try:
        guard.check_new_room(running)
    except ValueError as ex:
        raise HTTPException(429, str(ex))


def _shop_lists() -> dict[str, int]:
    with common.get_pg_conn() as conn:
        return shop_catalog.channels(conn)


def _features(asked: dict[str, bool] | None, shop_list: str, channel: str = "") -> dict | None:
    """The optional steps of a room about to open (ValueError when the form asked for something it cannot have)."""
    return features.choose(asked, shop_list, channel, _shop_lists() if (asked or {}).get("catalog") else {})


@app.get("/api/features")
def api_features() -> dict:
    """The switches of the form and the product lists to choose from; no switch unless LIVECLIP_WEB_FEATURES names it."""
    ids = features.shown()
    lists = _shop_lists() if "catalog" in ids else {}
    return {"features": [{"id": i, "on": features.env_on(i), **{k: features.FEATURES[i][k] for k in ("name", "about", "cost")}}
                         for i in ids],
            "lists": [{"channel": c, "n": n} for c, n in lists.items()]}


@app.get("/api/manager/jobs")
def api_jobs() -> list[dict]:
    return manager.jobs()


@app.get("/api/manager/videos")
def api_videos() -> list[dict]:
    return manager.local_videos()


@app.post("/api/manager/live")
def api_live(r: LiveReq) -> dict:
    _room_slot()
    try:
        feats = _features(r.features, r.shop_list, manager.channel_from_link(r.link))
        return manager.start_live(r.link, guard.cap_minutes(r.minutes), r.category, feats).to_dict()
    except ValueError as ex:
        raise _bad(ex)


@app.post("/api/manager/local")
def api_local(r: LocalReq) -> dict:
    _room_slot()
    try:
        feats = _features(r.features, r.shop_list, manager.video_channel(r.key.partition("/")[2]))
        return manager.start_local(r.key, r.speed, r.with_events, r.start, r.end, feats).to_dict()
    except ValueError as ex:
        raise _bad(ex)


@app.post("/api/manager/url")
def api_url(r: UrlReq) -> dict:
    _room_slot()
    try:
        return manager.start_url(r.url, r.speed, _features(r.features, r.shop_list)).to_dict()
    except ValueError as ex:
        raise _bad(ex)


@app.put("/api/manager/upload")
async def api_upload(request: Request, name: str = "video.mp4", speed: float = 1, feats: str = "",
                     shop_list: str = "") -> dict:
    """Raw request body = the video file (no multipart dependency); saved to data/uploads/<room>/video.mp4. `feats` = ids of
    the steps switched on, separated by commas ('-' = all off, empty = docker/.env)."""
    _room_slot()
    try:  # before the body is read, so a refused room does not cost an upload
        asked = {i: i in feats.split(",") for i in {*features.shown(), *feats.split(",")} - {"", "-"}} if feats else None
        chosen = await run_in_threadpool(_features, asked, shop_list)
    except ValueError as ex:
        raise _bad(ex)
    cap = guard.limits()["max_upload_bytes"]
    if int(request.headers.get("content-length") or 0) > cap:
        raise HTTPException(413, f"Video quá lớn, bản dùng thử nhận tối đa {cap // 2**20} MB.")
    sid = manager.new_upload_sid(name)
    out = manager.UPLOADS / sid / "video.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    size = 0
    with open(out, "wb") as f:
        async for chunk in request.stream():
            f.write(chunk)
            size += len(chunk)
            if size > cap:
                f.close()
                out.unlink(missing_ok=True)
                raise HTTPException(413, f"Video quá lớn, bản dùng thử nhận tối đa {cap // 2**20} MB.")
    if size < 1000:
        out.unlink(missing_ok=True)
        raise HTTPException(400, "File rỗng hoặc tải lên bị ngắt")
    return manager.start_file(out, sid, speed, None, source="upload", label=name, feats=chosen).to_dict()


@app.post("/api/manager/jobs/{job_id}/stop")
def api_stop(job_id: str) -> dict:
    try:
        return manager.stop(job_id).to_dict()
    except KeyError:
        raise HTTPException(404, "unknown job")


# ---------- room report: which clips are good and why (CSV for Excel, HTML to print) ----------

LEVEL_VN = {"dat": "Đạt", "tam": "Tạm", "khong": "Chưa đạt"}
CHOICE_VN = {"keep": "Giữ", "drop": "Bỏ", "": ""}


def _tc(t: float | None) -> str:
    if t is None:
        return ""
    t = int(t)
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60}:{t % 60:02d}"


QUOTE_VN = {True: "có", False: "không thấy, nghe lại", None: ""}


def price_note(p: dict) -> str:
    """8/12: what the host said about the price, for the report: the quoted price sentence (card v7, checked against
    the host's words) or, with no firm price, the host's words about it (price_hint)."""
    if p.get("sale_price") and p.get("sale_quote"):
        return f"Host nói ({_tc(p.get('sale_quote_t'))}): {p['sale_quote']}" if p.get("sale_quote_ok") else p["sale_quote"]
    return p.get("price_hint") or ""


def points_total(c: dict | None) -> int | str:
    return ((c or {}).get("points") or {}).get("tong", "")


def report_rows(sid: str, base_url: str) -> list[dict]:
    rows, prods = [], products(sid)
    scored = any(c.get("points") for p in prods for c in p["clips"])  # clip_j5 only
    listed = any(p.get("catalog") for p in prods)  # LIVECLIP_CATALOG=1 only
    for p in prods:
        claims = "; ".join(x for x in (p.get("claims") or []) if x)
        unheard = "; ".join(c["claim"] for c in (p.get("claim_sources") or []) if c and c.get("ok") is False)
        clips = p["clips"] or [None]
        for i, c in enumerate(clips, 1):
            rows.append({
                "Món": p["product"], "Tên món": p.get("name") or p.get("seg_name") or "",
                **({"Tên theo lời host": (p.get("catalog") or {}).get("host_name") or p.get("name") or "",
                    "Có thể là (danh mục shop)": "; ".join((p.get("catalog") or {}).get("suggest") or [])
                    if not p.get("name_choice") else ""} if listed else {}),
                "Hãng": p.get("brand") or "", "Giá bán": p.get("sale_price") or "", "Giá gốc": p.get("list_price") or "",
                "Lời host về giá": price_note(p),
                "Câu báo giá có trong lời host": QUOTE_VN.get(p.get("sale_quote_ok"), ""),
                "Công dụng": claims, "Công dụng cần nghe lại": unheard, "Bán từ": _tc(p.get("opened_t")),
                "Người xem lúc bán": round(p["viewers_avg"]) if p.get("viewers_avg") else "",
                "Mức clip": LEVEL_VN.get(c["status"], c["status"]) if c else "",
                **({"Hạng trong món": i if c and c.get("points") else "", "Điểm clip": points_total(c)} if scored else {}),
                "Clip từ": _tc(c["start"]) if c else "", "Clip đến": _tc(c["end"]) if c else "",
                "Dài (giây)": round(c["end"] - c["start"]) if c else "",
                "Lý do": (c.get("why") or "") if c else "",
                "Lưu ý kỹ thuật": ", ".join(x for x in (c.get("flags") or []) if x) if c else "",
                "Shop chọn": CHOICE_VN.get(c.get("shop_choice") or "", "") if c else "",
                "Link clip": (base_url + c["url"]) if c and c.get("url") else "",
            })
    return rows


@app.get("/api/rooms/{sid}/report.csv")
def api_report_csv(sid: str, request: Request) -> Response:
    import csv
    import io
    rows = report_rows(sid, str(request.base_url).rstrip("/"))
    buf = io.StringIO()
    if rows:
        w = csv.DictWriter(buf, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    data = "\ufeff" + buf.getvalue()  # BOM so Excel reads Vietnamese correctly
    return Response(data, media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="bao_cao_{sid}.csv"'})


@app.get("/api/rooms/{sid}/report.html")
def api_report_html(sid: str, request: Request) -> Response:
    """9/12: the same full report the DAG puts on Drive (stream/report_html.py), clips linked to this server."""
    import report_html
    session(sid)  # 404 for an unknown room
    base = str(request.base_url).rstrip("/")

    def link(f: str) -> str:
        f = (f or "").replace("\\", "/")
        return base + "/media/clips/" + f[len("stream/clips/"):] if f.startswith("stream/clips/") else ""
    doc = report_html.render(report_html.load(None, sid), link)
    return Response(doc, media_type="text/html; charset=utf-8")
