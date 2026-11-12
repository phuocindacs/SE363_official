"""
Thu thập TikTok Live cho LiveClip-VN: quay video và lấy comment song song.

Mỗi phiên live ghi ra một thư mục data/raw/<stream_id>/ gồm:
    video.mp4          bản ghi live (audio.m4a nếu --quality ao); ghi tạm ra recording.ts, remux khi xong
    comments.jsonl     comment_id, t, ts_wall, ts_server, user_hash, text
    shop_events.jsonl  sự kiện giỏ hàng: pop_product_id = sản phẩm đang ghim. Chỉ để tham khảo,
                       KHÔNG dùng làm nhãn (guideline: gán theo lời host nói)
    viewers.jsonl      số người xem theo thời gian
    captions.jsonl     phụ đề tự động của TikTok, nếu phiên có bật
    meta.json          thông tin phiên, mốc thời gian, lý do kết thúc

`t` luôn là số giây tính từ đầu video.mp4 (mốc t0 = lúc ffmpeg mở stream, sai số ~1-3 giây,
meta.json có t0_end_check_s để kiểm tra), `ts_wall` là epoch giây theo đồng hồ máy để căn lại khi cần.

Cách dùng:
    python collect/collect_live.py --user shop_abc                      # quay 1 kênh nếu đang live
    python collect/collect_live.py --channels collect/channels.csv      # canh danh sách kênh, live là quay
"""

import argparse
import asyncio
import csv
import hashlib
import json
import logging
import os
import random
import re
import secrets
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from TikTokLive import TikTokLiveClient
from TikTokLive.__version__ import PACKAGE_VERSION as TIKTOKLIVE_VERSION
from TikTokLive.client.errors import AgeRestrictedError, UserNotFoundError, UserOfflineError
from TikTokLive.client.web.routes.fetch_room_id_api import FetchRoomIdAPIRoute
from TikTokLive.client.web.web_client import TikTokWebClient
from TikTokLive.events import (
    CaptionEvent, CommentEvent, DisconnectEvent, LiveEndEvent, OecLiveShoppingEvent, RoomUserSeqEvent,
)

ROOT = Path(__file__).resolve().parent.parent
SALT_FILE = Path(__file__).resolve().parent / ".salt"
# các mức video từ thấp đến cao; "ao" = chỉ audio. Mỗi kênh chỉ mở vài mức (có kênh chỉ có hd + ao)
QUALITY_LADDER = ["ld", "sd", "hd", "uhd", "origin"]
START_RETRIES = 3
RATE_LIMIT_PAUSE = 90  # giây nghỉ mọi lượt kiểm tra live khi TikTok trả 429
BACKLOG_SLACK = 10  # comment gửi sớm hơn đầu video quá bấy nhiêu giây là comment tồn đọng, bỏ

log = logging.getLogger("collect")


def ffmpeg_exe() -> str:
    """ffmpeg trên PATH, không có thì dùng bản đóng gói của imageio-ffmpeg."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def load_salt() -> str:
    """Salt để băm user id; giữ cố định giữa các phiên để cùng một người ra cùng một hash."""
    salt = os.environ.get("LIVECLIP_SALT")
    if salt:
        return salt
    if not SALT_FILE.exists():
        SALT_FILE.write_text(secrets.token_hex(16), encoding="utf-8")
    return SALT_FILE.read_text(encoding="utf-8").strip()


def parse_hours(spec: Optional[str]) -> list[tuple[int, int]]:
    """
    Cột `hours` của channels.csv -> các khung (phút bắt đầu, phút kết thúc) trong ngày, theo giờ máy
    (Kaggle đặt TZ=Asia/Ho_Chi_Minh). Ví dụ "10-24", "8-12;19-23", "20-2" (qua nửa đêm), "7:30-23".
    Trống = quay mọi lúc.
    """
    def minutes(hhmm: str) -> int:
        h, _, m = hhmm.partition(":")
        return int(h) * 60 + int(m or 0)

    windows = []
    for part in (spec or "").replace(" ", "").split(";"):
        if part:
            start, end = part.split("-")
            windows.append((minutes(start), minutes(end)))
    return windows


def window_left(windows: list[tuple[int, int]], now: datetime) -> Optional[float]:
    """Số giây còn lại của khung giờ đang chứa `now`; None nếu đang ngoài mọi khung."""
    cur = now.hour * 60 + now.minute + now.second / 60
    for start, end in windows:
        length = (end - start) % 1440 or 1440
        into = (cur - start) % 1440
        if into < length:
            return (length - into) * 60
    return None


def until_window(windows: list[tuple[int, int]], now: datetime) -> float:
    """Số giây tới lúc khung giờ gần nhất bắt đầu."""
    cur = now.hour * 60 + now.minute + now.second / 60
    return min(((start - cur) % 1440) * 60 for start, _ in windows)


def pick_stream_url(room_info: dict, quality: str) -> tuple[str, str]:
    """Lấy link FLV theo chất lượng mong muốn; thiếu thì lấy mức gần nhất, ngang nhau thì lấy mức cao hơn."""
    stream_url = room_info.get("stream_url") or {}
    if quality in QUALITY_LADDER:
        want = QUALITY_LADDER.index(quality)
        order = sorted(QUALITY_LADDER, key=lambda q: (abs(QUALITY_LADDER.index(q) - want), -QUALITY_LADDER.index(q)))
    else:  # "ao": thiếu audio-only thì lấy video nhẹ nhất
        order = [quality] + QUALITY_LADDER

    sdk_data = (stream_url.get("live_core_sdk_data") or {}).get("pull_data", {}).get("stream_data")
    if sdk_data:
        data = json.loads(sdk_data).get("data", {})
        for q in order:
            main = (data.get(q) or {}).get("main") or {}
            if main.get("flv"):
                return main["flv"], q

    # Định dạng cũ: flv_pull_url = {"FULL_HD1": ..., "HD1": ..., "SD1": ..., "SD2": ...}
    flv_pull = stream_url.get("flv_pull_url") or {}
    for key in ("SD1", "HD1", "SD2", "FULL_HD1"):
        if flv_pull.get(key):
            return flv_pull[key], key
    raise RuntimeError("Không tìm thấy link stream trong room_info (live 18+ hoặc cần đăng nhập?)")


async def probe_duration(ffmpeg: str, path: Path) -> Optional[float]:
    """Độ dài file media (giây), đọc từ dòng 'Duration:' của ffmpeg -i."""
    proc = await asyncio.create_subprocess_exec(
        ffmpeg, "-hide_banner", "-i", str(path),
        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
    )
    _, err = await proc.communicate()
    m = re.search(rb"Duration: (\d+):(\d+):(\d+\.\d+)", err)
    return round(int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]), 2) if m else None


class JsonlWriter:
    def __init__(self, path: Path):
        self._f = path.open("a", encoding="utf-8")
        self.count = 0

    def write(self, row: dict) -> None:
        self._f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._f.flush()
        self.count += 1

    def close(self) -> None:
        self._f.close()


class Segment:
    """
    Một thư mục phiên = một file video liền mạch + các file sự kiện căn theo video đó.
    Nếu ffmpeg bị ngắt giữa chừng mà live vẫn chạy, phiên được tách sang Segment mới (_p2, _p3...)
    để mốc `t` trong mỗi thư mục luôn khớp với video của chính nó.
    """

    def __init__(self, folder: Path, ffmpeg: str, stream_url: str, max_seconds: float, audio_only: bool = False):
        self.folder = folder
        self.folder.mkdir(parents=True, exist_ok=True)
        self.ffmpeg = ffmpeg
        self.stream_url = stream_url
        self.max_seconds = max_seconds
        self.media_name = "audio.m4a" if audio_only else "video.mp4"
        self.ts_path = folder / "recording.ts"
        self.proc: Optional[asyncio.subprocess.Process] = None
        self.started_wall = time.time()
        self.t0: Optional[float] = None
        self.exited_wall: Optional[float] = None
        self.comments = JsonlWriter(folder / "comments.jsonl")
        self.shop = JsonlWriter(folder / "shop_events.jsonl")
        self.viewers = JsonlWriter(folder / "viewers.jsonl")
        self.captions = JsonlWriter(folder / "captions.jsonl")

    async def start(self) -> None:
        self._ffmpeg_log = (self.folder / "ffmpeg.log").open("ab")
        # Tách ffmpeg khỏi nhóm tiến trình của console để Ctrl+C chỉ tới script; script tự dừng
        # ffmpeg bằng 'q' rồi remux. Nếu không, ffmpeg tắt trước và bị tưởng là rớt mạng.
        own_group = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
                     else {"start_new_session": True})
        self.proc = await asyncio.create_subprocess_exec(
            self.ffmpeg, "-hide_banner", "-loglevel", "warning", "-y",
            "-rw_timeout", "20000000",  # 20 giây không nhận được dữ liệu thì thoát
            "-i", self.stream_url,
            # chỉ lấy hình + tiếng; có kênh kèm luồng dữ liệu văn bản làm ffmpeg cảnh báo khi ghi mpegts
            "-map", "0:v?", "-map", "0:a?", "-c", "copy",
            "-t", str(int(self.max_seconds)),  # chốt an toàn nếu script chết mà ffmpeg vẫn chạy
            "-f", "mpegts", str(self.ts_path),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=self._ffmpeg_log,
            **own_group,
        )
        # t0 = lúc mở stream, KHÔNG lấy lúc file có byte đầu tiên: muxer đệm trước khi ghi, với
        # audio-only trễ tới hơn 10 giây. Sai số còn lại là đoạn đệm CDN đẩy lúc kết nối (~1-3 giây).
        self.t0 = time.time()
        asyncio.create_task(self._watch_exit())
        while self.proc.returncode is None and time.time() - self.t0 < 45:
            if self.ts_path.exists() and self.ts_path.stat().st_size > 0:
                return
            await asyncio.sleep(0.5)
        raise RuntimeError(f"ffmpeg không ghi được dữ liệu, xem {self.folder / 'ffmpeg.log'}")

    async def _watch_exit(self) -> None:
        await self.proc.wait()
        self.exited_wall = time.time()

    def t(self, wall: float) -> float:
        return round(wall - (self.t0 or self.started_wall), 2)

    @property
    def recording(self) -> bool:
        return self.proc is not None and self.proc.returncode is None

    async def stop(self, grace: float = 0.0) -> None:
        """Dừng ffmpeg êm (gửi 'q') để file không hỏng."""
        if grace:
            await asyncio.sleep(grace)
        if self.recording:
            try:
                self.proc.stdin.write(b"q")
                await self.proc.stdin.drain()
                await asyncio.wait_for(self.proc.wait(), timeout=15)
            except (asyncio.TimeoutError, ConnectionError, BrokenPipeError):
                self.proc.kill()
                await self.proc.wait()

    async def finalize(self, meta: dict) -> bool:
        """Remux và ghi meta.json. Trả về False (và xoá thư mục) nếu không quay được chút hình nào."""
        for w in (self.comments, self.shop, self.viewers, self.captions):
            w.close()
        self._ffmpeg_log.close()

        if not (self.ts_path.exists() and self.ts_path.stat().st_size > 0):
            # link stream 404 (live vừa tắt hoặc chưa phát hình): không để lại thư mục phiên rỗng
            shutil.rmtree(self.folder, ignore_errors=True)
            return False

        mp4 = self.folder / self.media_name
        if self.ts_path.exists() and self.ts_path.stat().st_size > 0:
            remux = await asyncio.create_subprocess_exec(
                self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(self.ts_path), "-map", "0", "-c", "copy", "-movflags", "+faststart", str(mp4),
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
            )
            if await remux.wait() == 0 and mp4.stat().st_size > 0:
                self.ts_path.unlink()
            else:
                log.warning("Remux lỗi, giữ nguyên %s", self.ts_path)

        media = mp4 if mp4.exists() else self.ts_path
        media_duration = await probe_duration(self.ffmpeg, media) if media.exists() else None
        # Kiểm tra mốc t0 từ phía cuối: (lúc ffmpeg dừng - độ dài file) - t0.
        # Bình thường âm 1-3 giây (đoạn đệm CDN); dương lớn = file thiếu đoạn giữa chừng, `t` có thể lệch.
        t0_check = None
        if media_duration and self.t0 and self.exited_wall:
            t0_check = round(self.exited_wall - media_duration - self.t0, 2)
            if t0_check > 5:
                log.warning("%s: file ngắn hơn thời gian quay %.1f giây, có thể mất đoạn", self.folder.name, t0_check)
        meta.update({
            "video_file": media.name,
            "video_duration_s": media_duration,
            "t0_end_check_s": t0_check,
            "video_t0_wall": self.t0,
            "video_t0_iso": datetime.fromtimestamp(self.t0).isoformat(timespec="seconds") if self.t0 else None,
            "ended_wall": time.time(),
            "duration_s": round(time.time() - (self.t0 or self.started_wall), 1),
            "n_comments": self.comments.count,
            "n_shop_events": self.shop.count,
        })
        (self.folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return True


class LiveSession:
    """Một lần kết nối tới live của một kênh: giữ websocket, quay video, ghi sự kiện."""

    def __init__(self, unique_id: str, args: argparse.Namespace, channel: dict, salt: str,
                 room_id: Optional[int] = None, stop_at: Optional[float] = None):
        self.unique_id = unique_id.lstrip("@")
        self.room_id = room_id
        self.stop_at = stop_at  # epoch hết khung giờ quay của kênh (cột hours), None = không giới hạn
        self.args = args
        self.channel = channel
        self.salt = salt
        self.ffmpeg = ffmpeg_exe()
        self.client = TikTokLiveClient(unique_id=self.unique_id)
        self.base_id = f"tt_{self.unique_id}_{datetime.now():%Y%m%d_%H%M}"
        self.segment: Optional[Segment] = None
        self.part = 0
        self.end_reason = "unknown"
        self.live_ended = asyncio.Event()

        self.client.add_listener(CommentEvent, self.on_comment)
        self.client.add_listener(OecLiveShoppingEvent, self.on_shop)
        self.client.add_listener(RoomUserSeqEvent, self.on_viewers)
        self.client.add_listener(CaptionEvent, self.on_caption)
        self.client.add_listener(LiveEndEvent, self.on_live_end)
        self.client.add_listener(DisconnectEvent, self.on_disconnect)

    def user_hash(self, user) -> Optional[str]:
        if user is None or not getattr(user, "id", None):
            return None
        return hashlib.sha256(f"{self.salt}:{user.id}".encode()).hexdigest()[:12]

    def stamp(self) -> Optional[dict]:
        """Mốc thời gian chung cho mọi sự kiện, None nếu chưa có video để căn."""
        if self.segment is None or self.segment.t0 is None:
            return None
        now = time.time()
        return {"t": self.segment.t(now), "ts_wall": round(now, 3)}

    async def on_comment(self, event: CommentEvent) -> None:
        stamp = self.stamp()
        if stamp is None:
            return
        seg = self.segment
        # giờ server lúc người xem gửi, thường sớm hơn ts_wall 1-3 giây (comment về theo lô)
        ts_server = event.common.create_time / 1000 if event.common and event.common.create_time else None
        if ts_server and ts_server < seg.t0 - BACKLOG_SLACK:
            # lúc mới vào phòng TikTok gửi kèm comment cũ (có cái từ cả tiếng trước), video không có đoạn đó
            return
        seg.comments.write({
            "comment_id": f"c{seg.comments.count + 1:05d}",
            **stamp,
            "ts_server": ts_server,
            "user_hash": self.user_hash(event.user),
            "text": event.content,
        })

    async def on_shop(self, event: OecLiveShoppingEvent) -> None:
        stamp = self.stamp()
        if stamp is None:
            return
        # Tin nhắn shopping bản mới để thông tin trong oecLiveShoppingMessageV2;
        # popProductId = sản phẩm đang ghim/pop trên màn hình, đổi id ~ đổi sản phẩm đang bán
        raw = event.to_dict()
        v2 = raw.get("oecLiveShoppingMessageV2") or {}
        pop_card = (v2.get("commerceInfo") or {}).get("popCardInfo") or {}
        pop = raw.get("popProduct") or {}
        self.segment.shop.write({
            **stamp,
            "action_type": raw.get("actionType"),
            "pop_product_id": pop_card.get("popProductId") or pop.get("productId"),
            "title": pop.get("title"),
            "price": pop.get("price"),
            "reasons": (v2.get("msgMeta") or {}).get("reasons"),
        })

    async def on_viewers(self, event: RoomUserSeqEvent) -> None:
        stamp = self.stamp()
        if stamp is not None:
            self.segment.viewers.write({**stamp, "viewers": event.total, "total_user": event.total_user})

    async def on_caption(self, event: CaptionEvent) -> None:
        stamp = self.stamp()
        if stamp is None:
            return
        for c in event.content:
            self.segment.captions.write({**stamp, "lang": c.lang, "text": c.content,
                                         "definite": event.definite, "sentence_id": event.sentence_id})

    async def on_live_end(self, _: LiveEndEvent) -> None:
        self.end_reason = "live_end"
        self.live_ended.set()

    async def on_disconnect(self, _: DisconnectEvent) -> None:
        if self.end_reason == "unknown":
            self.end_reason = "disconnect"
        self.live_ended.set()

    async def new_segment(self, room_info: dict) -> None:
        url, quality = pick_stream_url(room_info, self.args.quality)
        self.part += 1
        folder_name = self.base_id if self.part == 1 else f"{self.base_id}_p{self.part}"
        self.segment = Segment(Path(self.args.out) / folder_name, self.ffmpeg, url,
                               max_seconds=self.args.max_hours * 3600 + 300, audio_only=quality == "ao")
        self.quality_used = quality
        await self.segment.start()
        log.info("[%s] bắt đầu quay %s (%s)", self.unique_id, folder_name, quality)

    async def close_segment(self, room_info: dict, grace: float = 0.0) -> None:
        seg, self.segment = self.segment, None
        if seg is None:
            return
        await seg.stop(grace)
        kept = await seg.finalize({
            "stream_id": seg.folder.name,
            "platform": "tiktok",
            "unique_id": self.unique_id,
            "room_id": self.client.room_id,
            "title": room_info.get("title"),
            "category": self.channel.get("category") or None,
            "channel_note": self.channel.get("note") or None,
            "part": self.part,
            "quality": self.quality_used,
            "end_reason": self.end_reason,
            "exclude": False,  # đặt true nếu phát hiện live phát lại / video quay sẵn (ca khó #13)
            "tools": {"TikTokLive": TIKTOKLIVE_VERSION, "ffmpeg": self.ffmpeg},
        })
        if kept:
            log.info("[%s] đã lưu %s: %d comment", self.unique_id, seg.folder.name, seg.comments.count)
        else:
            log.warning("[%s] %s không có hình (link stream lỗi), đã bỏ thư mục", self.unique_id, seg.folder.name)

    async def connect(self) -> asyncio.Task:
        """client.start có retry: TikTok thỉnh thoảng trả về rỗng khi lấy room id (JSONDecodeError)."""
        for attempt in range(1, START_RETRIES + 1):
            try:
                # process_connect_events=False chưa chặn hết comment cũ gửi kèm lúc vào phòng; on_comment lọc nốt
                return await self.client.start(fetch_room_info=True, process_connect_events=False,
                                               room_id=self.room_id)
            except (UserOfflineError, AgeRestrictedError):
                raise  # thử lại cũng không khác
            except Exception as ex:
                if attempt == START_RETRIES:
                    raise
                log.warning("[%s] kết nối lỗi (%r), thử lại lần %d", self.unique_id, ex, attempt + 1)
                await asyncio.sleep(5 * attempt)

    async def run(self) -> None:
        try:
            ws_task = await self.connect()
        except BaseException:
            await self.client.web.close()
            raise
        room_info = self.client.room_info or {}
        deadline = time.time() + self.args.max_hours * 3600
        stop_by_window = self.stop_at is not None and self.stop_at < deadline
        if stop_by_window:
            deadline = self.stop_at
        try:
            try:
                await self.new_segment(room_info)
            except RuntimeError:
                # đang báo live nhưng link stream 404 (live vừa tắt hoặc chưa phát hình)
                self.end_reason = "no_stream"
                return
            while True:
                ended = asyncio.create_task(self.live_ended.wait())
                ffmpeg_done = asyncio.create_task(self.segment.proc.wait())
                done, _ = await asyncio.wait(
                    {ended, ffmpeg_done, ws_task},
                    timeout=max(0.0, deadline - time.time()),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in (ended, ffmpeg_done):
                    if task not in done:
                        task.cancel()

                if not done:
                    self.end_reason = "window_end" if stop_by_window else "max_hours"
                    break
                if ended in done or ws_task in done:
                    if self.end_reason == "unknown":
                        self.end_reason = "ws_closed"
                    break

                # ffmpeg dừng nhưng live chưa kết thúc: lấy link mới, tách sang segment mới
                if self.part >= self.args.max_parts:
                    self.end_reason = "too_many_restarts"
                    break
                log.warning("[%s] ffmpeg dừng giữa chừng, nối lại sang segment mới", self.unique_id)
                self.end_reason = "ffmpeg_stopped"
                await self.close_segment(room_info)
                self.end_reason = "unknown"
                await asyncio.sleep(5)
                if not await self.client.web.fetch_is_live(room_id=self.client.room_id):
                    self.end_reason = "live_end"
                    return
                room_info = await self.client.web.fetch_room_info() or room_info
                try:
                    await self.new_segment(room_info)
                except RuntimeError:
                    # TikTok còn báo live vài giây sau khi tắt, link mới trả 404: coi như live đã kết thúc
                    self.end_reason = "live_end"
                    return
        except asyncio.CancelledError:
            self.end_reason = "interrupted"  # Ctrl+C
            raise
        finally:
            # live kết thúc: video trên CDN trễ hơn websocket vài giây, chờ thêm để không mất đoạn cuối
            await self.close_segment(room_info, grace=8.0 if self.end_reason == "live_end" else 0.0)
            if self.client.connected:
                await self.client.disconnect()
            # không dùng client.close(): hàm đó gọi run_until_complete, lỗi khi đang trong event loop
            await self.client.web.close()


def read_channels(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("unique_id") or "").strip()]
    return [r for r in rows if (r.get("enabled") or "1").strip() not in ("0", "false", "no")]


async def record_once(unique_id: str, args, channel: dict, salt: str, room_id: Optional[int] = None,
                      stop_at: Optional[float] = None) -> bool:
    """Quay một kênh nếu đang live. Trả về False nếu kênh không live."""
    try:
        await LiveSession(unique_id, args, channel, salt, room_id, stop_at).run()
        return True
    except UserOfflineError:
        return False


class RateLimited(Exception):
    pass


class LiveChecker:
    """
    Kiểm tra kênh có đang live qua API api-live/user/room, dùng chung cho mọi kênh.
    TikTok trả 429 nếu gọi dồn, nên các lượt kiểm tra xếp hàng cách nhau ít nhất `gap` giây
    và cả hàng nghỉ thêm khi bị chặn. (Trang HTML /@user/live không còn SIGI_STATE nên không dùng được.)
    """

    def __init__(self, gap: float):
        self.web = TikTokWebClient()
        self.gap = gap
        self._lock = asyncio.Lock()
        self._next_at = 0.0

    async def room_id(self, unique_id: str) -> Optional[int]:
        """Room id nếu kênh đang live, None nếu offline."""
        async with self._lock:
            await asyncio.sleep(max(0.0, self._next_at - time.time()))
            data = None
            for attempt in range(3):
                try:
                    data = await FetchRoomIdAPIRoute.fetch_user_room_data(web=self.web, unique_id=unique_id)
                    break
                except json.JSONDecodeError:
                    # 429 trả về trang HTML thay vì JSON; thường gọi lại sau vài giây là được
                    await asyncio.sleep(5)
            if data is None:
                self._next_at = time.time() + RATE_LIMIT_PAUSE
                raise RateLimited()
            self._next_at = time.time() + self.gap
        info = data.get("data") or {}
        user = info.get("user") or {}
        status = (info.get("liveRoom") or {}).get("status", user.get("status"))
        if status == 4 or not user.get("roomId"):
            return None
        return int(user["roomId"])


async def watch_channel(channel: dict, args, salt: str, slots: asyncio.Semaphore, checker: LiveChecker) -> None:
    unique_id = channel["unique_id"].strip().lstrip("@")
    windows = parse_hours(channel.get("hours"))
    while True:
        if windows and window_left(windows, datetime.now()) is None:
            # ngoài khung giờ của kênh (ví dụ giờ shop để host AI chạy): không kiểm tra, ngủ tới khung kế
            wait = until_window(windows, datetime.now())
            log.info("[%s] ngoài khung giờ %s, chờ %.1f giờ", unique_id, channel.get("hours"), wait / 3600)
            await asyncio.sleep(wait + random.uniform(5, 60))
            continue
        try:
            room_id = await checker.room_id(unique_id)
            if room_id:
                async with slots:
                    # chờ suất quay có thể lâu: xem lại khung giờ ngay trước khi quay
                    left = window_left(windows, datetime.now()) if windows else None
                    if windows and left is None:
                        continue
                    log.info("[%s] đang live", unique_id)
                    await record_once(unique_id, args, channel, salt, room_id,
                                      stop_at=time.time() + left if left is not None else None)
                    await asyncio.sleep(60)
                continue
        except UserNotFoundError:
            log.error("[%s] không tồn tại hoặc chưa từng live, bỏ khỏi danh sách canh", unique_id)
            return
        except RateLimited:
            log.warning("[%s] TikTok chặn tạm (429), thử lại sau %d giây", unique_id, RATE_LIMIT_PAUSE)
            continue  # hàng chờ trong LiveChecker tự giãn ra, không phải đợi hết poll-min
        except AgeRestrictedError:
            log.warning("[%s] live bị giới hạn 18+, cần đăng nhập mới xem được, bỏ qua lần này", unique_id)
        except Exception as ex:
            log.warning("[%s] lỗi khi kiểm tra/quay: %r", unique_id, ex)
        await asyncio.sleep(args.poll_min * 60 * random.uniform(0.8, 1.2))


async def run_user(args, salt: str, checker: LiveChecker) -> None:
    user = args.user.lstrip("@")
    try:
        room_id = await checker.room_id(user)
        if room_id is None:
            log.error("@%s hiện không live", user)
            return
    except UserNotFoundError:
        log.error("@%s không tồn tại hoặc chưa từng live", user)
        return
    except Exception as ex:
        room_id = None  # để TikTokLive tự dò room id (có retry)
        log.warning("Kiểm tra live lỗi (%r), thử kết nối thẳng", ex)
    try:
        if not await record_once(user, args, {"category": args.category}, salt, room_id):
            log.error("@%s hiện không live", user)
    except json.JSONDecodeError:
        log.error("TikTok đang chặn tạm (429) do gọi quá nhiều, đợi vài phút rồi chạy lại")
    except AgeRestrictedError:
        log.error("@%s: live bị giới hạn 18+, cần đăng nhập mới xem được", user)


async def run_channels(args, salt: str, checker: LiveChecker) -> None:
    channels = read_channels(args.channels)
    for c in channels:
        try:
            parse_hours(c.get("hours"))
        except ValueError:
            sys.exit(f"Cột hours của {c['unique_id']} sai định dạng: {c.get('hours')!r} (ví dụ đúng: 10-24, 8-12;19-23)")
    log.info("Canh %d kênh, kiểm tra mỗi ~%.0f phút, tối đa %d phiên cùng lúc",
             len(channels), args.poll_min, args.max_concurrent)
    slots = asyncio.Semaphore(args.max_concurrent)
    await asyncio.gather(*(watch_channel(c, args, salt, slots, checker) for c in channels))


async def check_only(args, checker: LiveChecker) -> None:
    """--check: in kênh nào đang live rồi thoát, không quay (dùng để thử máy mới, ví dụ Kaggle)."""
    channels = [{"unique_id": args.user}] if args.user else read_channels(args.channels)
    for c in channels:
        unique_id = c["unique_id"].strip().lstrip("@")
        try:
            status = "ĐANG LIVE" if await checker.room_id(unique_id) else "offline"
        except UserNotFoundError:
            status = "không tồn tại / chưa từng live"
        except RateLimited:
            status = "TikTok chặn tạm (429)"
        except Exception as ex:
            status = f"lỗi: {ex!r}"
        try:
            windows = parse_hours(c.get("hours"))
        except ValueError:
            windows, status = [], status + f" (cột hours sai định dạng: {c.get('hours')!r})"
        if windows and window_left(windows, datetime.now()) is None:
            status += f" (ngoài khung giờ {c.get('hours')}, sẽ không quay)"
        print(f"{unique_id:28} {c.get('category') or '':12} {status}", flush=True)


async def main() -> None:
    parser = argparse.ArgumentParser(description="Quay TikTok Live + lấy comment cho LiveClip-VN")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--user", help="username TikTok (có hoặc không có @)")
    src.add_argument("--channels", type=Path, help="CSV danh sách kênh để canh (unique_id,category,...)")
    parser.add_argument("--out", default=str(ROOT / "data" / "raw"), help="thư mục lưu phiên")
    parser.add_argument("--quality", default="hd", choices=["ao", "ld", "sd", "hd", "uhd", "origin"],
                        help="ao = chỉ audio (~60MB/giờ, đủ cho ASR); kênh không có mức này thì tự lùi sang mức khác")
    parser.add_argument("--max-hours", type=float, default=6.0, help="quay tối đa bao nhiêu giờ mỗi phiên")
    parser.add_argument("--max-parts", type=int, default=5, help="số lần nối lại tối đa khi ffmpeg bị ngắt")
    parser.add_argument("--poll-min", type=float, default=5.0, help="(--channels) bao lâu kiểm tra live một lần")
    parser.add_argument("--max-concurrent", type=int, default=3, help="(--channels) số phiên quay cùng lúc")
    parser.add_argument("--check-gap", type=float, default=10.0,
                        help="giây tối thiểu giữa 2 lượt kiểm tra live (nên để số kênh x gap <= poll-min x 60)")
    parser.add_argument("--category", default=None, help="(--user) ngành hàng ghi vào meta.json")
    parser.add_argument("--stop-after-hours", type=float, default=0.0,
                        help="tự dừng sau bấy nhiêu giờ, lưu gọn các phiên đang quay (Kaggle: để dưới giới hạn phiên)")
    parser.add_argument("--check", action="store_true", help="chỉ in kênh nào đang live rồi thoát, không quay")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    checker = LiveChecker(args.check_gap)
    if args.check:
        await check_only(args, checker)
        return

    Path(args.out).mkdir(parents=True, exist_ok=True)
    salt = load_salt()
    work = run_user(args, salt, checker) if args.user else run_channels(args, salt, checker)
    if args.stop_after_hours <= 0:
        await work
        return
    try:
        # hết giờ thì huỷ mọi phiên; LiveSession.run tự dừng ffmpeg, remux và ghi meta.json trước khi thoát
        await asyncio.wait_for(work, timeout=args.stop_after_hours * 3600)
    except asyncio.TimeoutError:
        log.info("Hết %.2f giờ (--stop-after-hours), đã dừng và lưu các phiên đang quay", args.stop_after_hours)


if __name__ == "__main__":
    # console Windows mặc định cp1258/cp1252, in tiếng Việt sẽ lỗi
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
