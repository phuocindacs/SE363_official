"""Mock của stream/api/server.py cho việc dựng và kiểm giao diện: không cần Docker, Kafka, Spark hay Postgres.

Dữ liệu là kịch bản bán hàng tiếng Việt viết tay (không phải số đo), đủ hình dạng với API thật để trang web chạy
đúng các đường: snapshot, SSE, clip, giữ/bỏ, mở phòng. Một phòng đã xong (đủ món, clip) và một phòng đang chạy
(câu hiện dần theo giờ thật) để xem trạng thái live.

    python stream/devtools/mock_api.py --port 8710
    # đặt LIVECLIP_ACCESS_CODE=abc để thử cổng mã truy cập (cùng guard với server thật)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "stream" / "api"), str(ROOT / "stream")]
import alerts  # noqa: E402
import common  # noqa: E402
import guard  # noqa: E402
import speech_moderator  # noqa: E402

WEB = ROOT / "stream" / "web"
MEDIA = Path(tempfile.gettempdir()) / "liveclip_mock_media"
SID_DONE = "tt_demoshop_20261212_0104"
SID_RUN = "tt_demoshop_20261219_2000"
T0 = time.time()

SCRIPT = [
    ("KHAC", "Chào cả nhà, tối nay shop live sớm hơn mọi khi nha."),
    ("KHAC", "Ai mới vào thả tim giúp em một cái, cần gấp thì nhắn Zalo cho shop nha."),
    ("BAN", "Món đầu tiên là bàn chải điện sóng âm của hãng Oral Pro, có năm chế độ."),
    ("BAN", "Pin dùng được ba mươi ngày, sạc một lần bằng cổng type C."),
    ("BAN", "Lông bàn chải mềm, không làm tổn thương nướu."),
    ("GIA_CHOT", "Giá ngoài là chín trăm chín chín nghìn, tối nay live chỉ còn năm trăm chín chín nghìn."),
    ("GIA_CHOT", "Chốt nhanh nha cả nhà, ghim giỏ số một."),
    ("KHAC", "Bạn Hoa hỏi màu hồng, có nha em, muốn xem thêm thì tìm em ở chỗ có chữ z."),
    ("BAN", "Món thứ hai là máy hút bụi cầm tay Dream Mini, lực hút mười lăm nghìn pascal."),
    ("BAN", "Máy nhẹ một cân hai, hút được cả bụi trên ghế sofa."),
    ("BAN", "Dùng liên tục bốn mươi lăm phút mỗi lần sạc."),
    ("GIA_CHOT", "Giá hôm nay một triệu bốn, có thêm đầu hút khe tặng kèm."),
    ("GIA_CHOT", "Còn ít hàng thôi, chốt đơn ngay nhé."),
    ("KHAC", "Đợi em lấy hộp máy, ai cần tư vấn kỹ thì qua dép lào nhắn em."),
    ("BAN", "Món thứ ba là nồi chiên không dầu sáu lít, có bảng điều khiển cảm ứng."),
    ("BAN", "Nấu được gà nguyên con, ít dầu mỡ, dễ vệ sinh."),
    ("GIA_CHOT", "Giá một triệu hai, live giảm còn chín trăm chín chín nghìn."),
    ("GIA_CHOT", "Ghim giỏ số ba, mình chốt luôn nha."),
]
COMMENTS = ["có ship tỉnh không shop", "giá tốt quá", "bàn chải này có đầu thay không", "mình chốt rồi nha",
            "hồng còn không ạ", "pin xài được lâu không", "shop ơi máy hút bụi bảo hành bao lâu", "đã đặt", "cho xem lại cái nồi đi"]

PRODUCTS = [
    dict(product="m01", version=1, seg_name="Bàn chải điện", status="closed", opened_t=22.0, closed_t=112.0,
         name="Bàn chải điện sóng âm Oral Pro", brand="Oral Pro", category="gia dụng", sale_price=599000,
         list_price=999000, claims=["5 chế độ chải", "pin 30 ngày", "lông mềm không hại nướu"],
         claim_sources=[{"claim": "5 chế độ chải", "ok": True, "t": 25.0, "text": "có năm chế độ"},
                        {"claim": "pin 30 ngày", "ok": True, "t": 33.0, "text": "Pin dùng được ba mươi ngày"},
                        {"claim": "lông mềm không hại nướu", "ok": False}],
         price_hint=None, sale_quote="live chỉ còn năm trăm chín chín nghìn", sale_quote_ok=True, sale_quote_t=50.0,
         prices=[{"gia": 999000, "loai": "giá gốc", "cau": "Giá ngoài là chín trăm chín chín nghìn"},
                 {"gia": 599000, "loai": "giá live", "cau": "live chỉ còn năm trăm chín chín nghìn"}],
         viewers_avg=412, segments=[[22.0, 112.0]]),
    dict(product="m02", version=1, seg_name="Máy hút bụi", status="closed", opened_t=124.0, closed_t=205.0,
         name="Máy hút bụi cầm tay Dream Mini", brand="Dream", category="gia dụng", sale_price=1400000,
         list_price=None, claims=["lực hút 15.000 Pa", "nặng 1,2 kg", "chạy 45 phút mỗi lần sạc"],
         claim_sources=[{"claim": "lực hút 15.000 Pa", "ok": True, "t": 128.0, "text": "lực hút mười lăm nghìn pascal"},
                        {"claim": "nặng 1,2 kg", "ok": True, "t": 134.0, "text": "nhẹ một cân hai"},
                        {"claim": "chạy 45 phút mỗi lần sạc", "ok": True, "t": 141.0, "text": "bốn mươi lăm phút"}],
         price_hint=None, sale_quote="Giá hôm nay một triệu bốn", sale_quote_ok=False, sale_quote_t=None,
         prices=[{"gia": 1400000, "loai": "giá live", "cau": "Giá hôm nay một triệu bốn"}],
         viewers_avg=388, segments=[[124.0, 205.0]]),
    dict(product="m03", version=1, seg_name="Nồi chiên", status="open", opened_t=222.0, closed_t=None,
         name=None, brand=None, category=None, sale_price=None, list_price=None, claims=[], claim_sources=[],
         price_hint=None, sale_quote=None, sale_quote_ok=None, sale_quote_t=None, prices=[],
         viewers_avg=None, segments=[[222.0, None]]),
]
CLIPS = {
    "m01": [("m01_a", 22.0, 88.0, "dat", "Giới thiệu rõ tên, hãng và 3 công dụng, kết bằng câu báo giá.", "keep"),
            ("m01_b", 40.0, 95.0, "tam", "Có giá nhưng thiếu phần giới thiệu hãng.", "")],
    "m02": [("m02_a", 124.0, 190.0, "dat", "Nêu thông số, so sánh nhẹ, có chốt đơn.", ""),
            ("m02_b", 150.0, 205.0, "tam", "Phần demo ngắn, giá nói nhanh.", "")],
}


def make_media() -> None:
    from PIL import Image, ImageDraw
    MEDIA.mkdir(parents=True, exist_ok=True)
    for pid, clips in CLIPS.items():
        for i, (cid, *_rest) in enumerate(clips):
            jpg = MEDIA / f"{cid}.jpg"
            if not jpg.exists():
                im = Image.new("RGB", (270, 480), [(34, 90, 110), (90, 60, 120), (60, 110, 70), (120, 80, 50)][(hash(cid) % 4)])
                ImageDraw.Draw(im).text((90, 230), cid, fill=(255, 255, 255))
                im.save(jpg, quality=80)
    mp4 = MEDIA / "sample.mp4"
    if not mp4.exists():
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=270x480:rate=15:duration=240",
                        "-f", "lavfi", "-i", "sine=frequency=330:duration=240", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(mp4)], check=True)


def sentences(sid: str) -> list[dict]:
    n_all = len(SCRIPT)
    if sid == SID_DONE:
        k, step = n_all, 12.0
    else:
        k = min(n_all, int((time.time() - T0) / 4) + 4)
        step = 12.0
    out = []
    for i, (ph, tx) in enumerate(SCRIPT[:k]):
        t = 22.0 + i * step - (12.0 if i < 2 else 0)
        t = max(0.0, 2.0 + i * 11.0) if i < 2 else 22.0 + (i - 2) * 11.0
        prod = "m01" if 2 <= i <= 7 else "m02" if 8 <= i <= 13 else "m03" if i >= 14 else None
        out.append({"utt_id": f"s{i + 1:04d}", "start": t, "end": t + 9.0, "text": tx, "asr": tx, "phase": ph,
                    "phase_final": ph, "probs": None, "product": prod, "lag_s": 22.0 + (i % 5), "updated_at": T0 + i})
    return out


def product_rows(sid: str) -> list[dict]:
    rows = []
    for p in PRODUCTS:
        if sid != SID_DONE and p["product"] != "m01":
            continue
        d = dict(p)
        if sid != SID_DONE:
            d["status"] = "open"
            d["name"] = d["brand"] = d["sale_price"] = d["list_price"] = None
            d["claims"], d["claim_sources"], d["prices"] = [], [], []
        elif p["product"] == "m03":
            d["status"] = "closed"
        d["clips"] = []
        for cid, a, b, lvl, why, choice in CLIPS.get(p["product"], []):
            if sid != SID_DONE:
                continue
            d["clips"].append({"clip_id": cid, "version": 1, "product": p["product"], "start": a, "end": b, "seg_no": 1,
                               "rank": 1, "status": lvl, "intro": True, "deal": True, "why": why, "flags": [],
                               "file": f"stream/clips/{cid}.mp4", "export_error": "", "shop_choice": choice,
                               "url": f"/media/clips/{cid}.mp4", "thumb": f"/media/clips/{cid}.jpg"})
        rows.append(d)
    return rows


def stats() -> dict:
    cm, vw = [6, 19, 8, 12, 24], [310, 395, 360, 380, 470]  # hai đỉnh: lúc báo giá món 1 và món 3
    per = [{"window_start": 60.0 * i, "comments": cm[i], "viewers_avg": vw[i], "viewers_max": vw[i] + 40,
            "likes": 0, "gifts": 0, "share_ban": .5, "share_gia_chot": .3, "share_khac": .2} for i in range(5)]
    return {"per_min": per, "viewers_now": 431}


def health() -> dict:
    return {"phase_lag_p50": 23.0, "phase_lag_max": 31.0, "last_t": 220.0, "sentences": len(SCRIPT), "with_phase": len(SCRIPT),
            "llm": [{"job": "segment", "calls": 7, "usd": 0.04, "errors": 0, "avg_s": 3.1},
                    {"job": "card", "calls": 2, "usd": 0.03, "errors": 0, "avg_s": 6.0},
                    {"job": "clip_judge", "calls": 4, "usd": 0.01, "errors": 0, "avg_s": 2.0}],
            "export": {"done": 4, "total": 4, "failed": 0}, "server_time": time.time()}


VERDICTS: dict[tuple[str, str], str] = {}


def alert_rows(sid: str) -> list[dict]:
    """Từ cấm: chạy từ điển thật trên lời host ở trên; câu nói vòng thì đưa vào như LLM tìm ra. Hai loại kia viết tay."""
    room, out, said = speech_moderator.Room(sid), {}, sentences(sid)
    room.add(common.TOPIC_SESSIONS, {"stream_id": sid, "event": "start", "speed": 1.0, "t": 0.0}, 0.0)
    for s in said:
        room.add(common.TOPIC_SENTENCES, {**s, "stream_id": sid, "t": s["end"], "ts_wall": T0 + s["end"]}, s["end"])
        if "chỗ có chữ z" in s["text"]:
            room.last.clear()                                      # mẫu cho đủ ba mức, không đợi 5 phút giữa hai lần báo
            room.raise_("dieu_huong", "chỗ có chữ z", {**s, "ts_wall": T0 + s["end"], "fast": False}, "llm", 3)
        if "Zalo" in s["text"] or "chữ z" in s["text"]:
            for a in room.due(s["end"]):
                out[a["alert_id"]] = a
            room.last.clear()
    for a in room.due(said[-1]["end"]):
        out[a["alert_id"]] = a
    late = sid == SID_DONE or len(said) > 10
    for a in (alerts.make_alert(sid, "cau_hoi", "7", 83.0, "3 người hỏi chưa được trả lời: “bảo hành bao lâu”", "comment_intel@1",
                                state="xong" if late else "xac_nhan", severity=2, suggest="Trả lời câu này",
                                evidence={"text": "shop ơi máy hút bụi bảo hành bao lâu", "n_users": 3, "seqs": [7], "label": "hoi_tt",
                                          **({"answer": said[-1]["text"], "answer_t": said[-1]["start"]} if late else {})}),
              alerts.make_alert(sid, "nhip", "im_lang", 60.0, "Host im lặng 25 giây", "live_coach@1", state="xong", severity=1,
                                suggest="Nói tiếp hoặc đọc comment", evidence={"rule": "im_lang", "seconds": 25})):
        out[a["alert_id"]] = a
    return [{**{k: v for k, v in a.items() if k != "stream_id"}, "emitted_at": T0, "updated_at": time.time(),
             "verdict": VERDICTS.get((sid, a["alert_id"]))} for a in sorted(out.values(), key=lambda a: a["t"])]


def room_row(sid: str) -> dict:
    run = sid == SID_RUN
    return {"stream_id": sid, "shop": "demoshop", "channel": "demoshop", "source": "local" if not run else "live",
            "speed": 5, "status": "running" if run else "ended", "started_at": T0 - (30 if run else 3600),
            "ended_at": None if run else T0 - 3000, "n_sentences": len(SCRIPT),
            "n_products": 3 if not run else 1, "n_clip_files": 4 if not run else 0}


JOBS: list[dict] = []
app = FastAPI(title="LiveClip mock")
guard.install(app)
app.mount("/static", StaticFiles(directory=str(WEB)), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/rooms")
def api_rooms() -> list[dict]:
    return [room_row(SID_RUN), room_row(SID_DONE)]


@app.get("/api/rooms/{sid}/snapshot")
def api_snapshot(sid: str) -> dict:
    if sid not in (SID_DONE, SID_RUN):
        raise HTTPException(404, "unknown room")
    comments = [{"seq": i + 1, "t": 5.0 + 13 * i, "text": c, "user": "a1b2c3"} for i, c in enumerate(COMMENTS)]
    return {"session": room_row(sid), "video": {"kind": "file", "url": "/media/clips/sample.mp4", "offset": 0.0},
            "sentences": sentences(sid), "products": product_rows(sid), "comments": comments, "stats": stats(), "health": health(),
            "timeline": [], "alerts": alert_rows(sid)}


@app.get("/api/rooms/{sid}/stream")
async def api_stream(sid: str) -> StreamingResponse:
    async def gen():
        seen = 0
        while True:
            s = sentences(sid)
            if len(s) > seen:
                yield f"event: sentences\ndata: {json.dumps(s[seen:], ensure_ascii=False)}\n\n"
                seen = len(s)
                yield f"event: alerts\ndata: {json.dumps(alert_rows(sid), ensure_ascii=False)}\n\n"
            yield f"event: health\ndata: {json.dumps(health())}\n\n"
            await asyncio.sleep(2)
    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


class Choice(BaseModel):
    stream_id: str
    clip_id: str
    version: int
    choice: str


@app.post("/api/clips/choice")
def api_choice(c: Choice) -> dict:
    return {"ok": True}


class Feedback(BaseModel):
    stream_id: str
    alert_id: str
    verdict: str


@app.post("/api/alerts/feedback")
def api_alert_feedback(f: Feedback) -> dict:
    VERDICTS[(f.stream_id, f.alert_id)] = f.verdict or None
    return {"ok": True}


@app.get("/api/rooms/{sid}/report.csv")
def api_report_csv(sid: str):
    from fastapi.responses import Response
    return Response("\ufeffMon,Gia\nm01,599000\n", media_type="text/csv")


@app.get("/api/rooms/{sid}/report.html")
def api_report_html(sid: str):
    from fastapi.responses import HTMLResponse
    return HTMLResponse("<h1>Báo cáo mẫu</h1>")


@app.get("/api/manager/videos")
def api_videos() -> list[dict]:
    return [{"key": "raw/tt_prettyskin_demo", "name": "tt_prettyskin_demo", "where": "raw", "size_gb": 0.4, "has_comments": True}]


@app.get("/api/manager/jobs")
def api_jobs() -> list[dict]:
    return JOBS


class LiveReq(BaseModel):
    link: str
    minutes: float = 30


@app.post("/api/manager/live")
def api_live(r: LiveReq) -> dict:
    raise HTTPException(400, "Kênh @" + r.link.strip("@/ ") + " hiện không live.")


def main() -> None:
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8710)
    a = ap.parse_args()
    make_media()
    app.mount("/media/clips", StaticFiles(directory=str(MEDIA)), name="clips")
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
