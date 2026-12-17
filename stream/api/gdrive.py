"""Download a video from a Google Drive share link (29/11), so a room can be opened by pasting the link on the page.

Only files shared as "Anyone with the link" can be read: the API has no Google account. Standard library only.
Drive answers a large file with an HTML page ("can't scan this file for viruses") instead of the bytes; that page
holds a form whose fields (id, confirm, uuid) make the real download URL, so we read the form and ask again.

Drive caps each connection at ~2-3 Mbps (measured 29/11: 2.3 Mbps from Drive while the same line did 72 Mbps from
Cloudflare), so a 5.7 GB session would take ~5 hours. It accepts byte ranges, so big files are fetched as PART_SIZE
pieces over WORKERS connections at once, each written at its offset in the `.part` file.
"""
from __future__ import annotations

import html
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

DOWNLOAD_URL = "https://drive.usercontent.google.com/download"
CHUNK = 1 << 20  # 1 MB per read
PROGRESS_EVERY = 64 << 20  # report progress every 64 MB
PART_SIZE = 32 << 20  # one range request per 32 MB piece
PARALLEL_MIN = 64 << 20  # smaller files: one plain request
WORKERS = 12  # connections at once (~12 x 2.5 Mbps)
RETRIES = 3  # attempts per piece before giving up
HEADERS = {"User-Agent": "Mozilla/5.0 (LiveClip demo)"}

NOT_SHARED = ("Video trên Drive chưa mở quyền xem: trên Drive bấm Chia sẻ, chọn \"Bất kỳ ai có đường liên kết\" "
              "(Người xem) rồi dán lại link.")

_ID_PATTERNS = (
    r"drive\.google\.com/file/d/([A-Za-z0-9_-]{10,})",  # .../file/d/<id>/view?usp=sharing
    r"[?&]id=([A-Za-z0-9_-]{10,})",  # open?id=<id>, uc?id=<id>, drive.usercontent.../download?id=<id>
)


class DriveError(Exception):
    """Download failed; the message is shown to the user as is (Vietnamese)."""


def is_drive_link(url: str) -> bool:
    host = urllib.parse.urlparse(url.strip()).netloc.lower()
    return host.endswith("drive.google.com") or host.endswith("docs.google.com") or host.endswith(
        "drive.usercontent.google.com")


def file_id(url: str) -> str:
    """File id of a Drive share link. Raises DriveError for folder links and links without an id."""
    url = url.strip()
    if "/folders/" in url:
        raise DriveError("Đây là link thư mục Drive: mở thư mục, chuột phải vào file video.mp4 > Chia sẻ > Sao chép "
                         "đường liên kết, rồi dán link đó.")
    for pat in _ID_PATTERNS:
        m = re.search(pat, url)
        if m:
            return m.group(1)
    raise DriveError("Không đọc được mã file trong link Drive. Dán link dạng drive.google.com/file/d/<mã>/view.")


def form_url(page: str) -> str | None:
    """Real download URL from Drive's virus-scan warning page, or None if the page has no download form."""
    form = re.search(r'<form[^>]*id="download-form"[^>]*>(.*?)</form>', page, flags=re.S)
    if not form:
        return None
    action = re.search(r'action="([^"]+)"', form.group(0))
    fields = re.findall(r'<input[^>]*type="hidden"[^>]*name="([^"]+)"[^>]*value="([^"]*)"', form.group(1))
    if not action or not fields:
        return None
    query = urllib.parse.urlencode({k: html.unescape(v) for k, v in fields})
    return f"{html.unescape(action.group(1))}?{query}"


def page_error(page: str, final_url: str) -> str:
    """Turn an HTML answer that is not the file into a message the user can act on."""
    low = page.lower()
    if "accounts.google.com" in final_url or "servicelogin" in low or "sign in" in low or "đăng nhập" in low:
        return NOT_SHARED
    if "quota" in low or "too many users" in low:
        return "Drive đang chặn tải file này vì quá nhiều lượt tải. Đợi một lúc rồi thử lại."
    return "Drive không trả về file video (có thể link sai hoặc file đã bị xoá)."


def _open(url: str, headers: dict | None = None):
    try:
        return urllib.request.urlopen(urllib.request.Request(url, headers={**HEADERS, **(headers or {})}), timeout=60)
    except urllib.error.HTTPError as ex:
        if ex.code in (401, 403):
            raise DriveError(NOT_SHARED) from ex
        if ex.code == 404:
            raise DriveError("Không thấy file trên Drive: link sai hoặc file đã bị xoá.") from ex
        raise DriveError(f"Drive báo lỗi HTTP {ex.code}.") from ex
    except urllib.error.URLError as ex:
        raise DriveError(f"Không kết nối được Google Drive ({ex.reason}).") from ex


class _Counter:
    """Bytes fetched so far across all connections; calls `progress` every PROGRESS_EVERY bytes."""

    def __init__(self, total: int, progress: Callable[[int, int], None] | None):
        self.total, self.progress, self.done, self.next = total, progress, 0, PROGRESS_EVERY
        self.lock = threading.Lock()

    def add(self, n: int) -> None:
        with self.lock:
            self.done += n
            if self.progress and self.done >= self.next:
                self.progress(self.done, self.total)
                self.next += PROGRESS_EVERY


def _first_answer(fid: str):
    """Response that carries the file's bytes, going through the virus-scan page when Drive shows it."""
    resp = _open(f"{DOWNLOAD_URL}?{urllib.parse.urlencode({'id': fid, 'export': 'download', 'confirm': 't'})}")
    if resp.headers.get_content_type() == "text/html":
        page = resp.read(2 << 20).decode("utf-8", errors="replace")
        nxt = form_url(page)
        if nxt is None:
            raise DriveError(page_error(page, resp.geturl()))
        resp = _open(nxt)
        if resp.headers.get_content_type() == "text/html":
            raise DriveError(page_error(resp.read(2 << 20).decode("utf-8", errors="replace"), resp.geturl()))
    return resp


def _copy(resp, f, count: _Counter) -> int:
    n = 0
    while chunk := resp.read(CHUNK):
        f.write(chunk)
        n += len(chunk)
        count.add(len(chunk))
    return n


def _piece(url: str, part: Path, start: int, end: int, count: _Counter) -> None:
    """Fetch bytes start..end (inclusive) into `part` at offset `start`; a dropped connection retries the piece."""
    for attempt in range(RETRIES):
        got = 0  # counted inside the loop so a drop mid-piece still knows how much to take back
        try:
            with _open(url, {"Range": f"bytes={start}-{end}"}) as resp, open(part, "r+b") as f:
                if resp.status != 206:
                    raise DriveError("Drive không cho tải theo từng đoạn.")
                f.seek(start)
                while chunk := resp.read(CHUNK):
                    f.write(chunk)
                    got += len(chunk)
                    count.add(len(chunk))
            if got == end - start + 1:
                return
            raise OSError(f"thiếu {end - start + 1 - got} byte")
        except (OSError, DriveError) as ex:
            count.add(-got)  # the piece is fetched again from its start
            if attempt == RETRIES - 1:
                raise DriveError(f"Tải Drive bị ngắt ở đoạn {start / 1e9:.2f} GB ({ex}). Thử lại.") from ex
            time.sleep(2 * (attempt + 1))


def download(fid: str, out: Path, progress: Callable[[int, int], None] | None = None) -> None:
    """Save the Drive file `fid` to `out`. Writes `<out>.part` first and renames it only when complete, so an existing
    `out` is always a whole file. Large files with range support go over WORKERS connections."""
    resp = _first_answer(fid)
    total = int(resp.headers.get("Content-Length") or 0)
    ranged = total >= PARALLEL_MIN and resp.headers.get("Accept-Ranges", "").lower() == "bytes"
    part = out.with_name(out.name + ".part")
    out.parent.mkdir(parents=True, exist_ok=True)
    count = _Counter(total, progress)
    try:
        if ranged:
            url = resp.geturl()
            resp.close()
            with open(part, "wb") as f:
                f.truncate(total)
            pool = ThreadPoolExecutor(WORKERS)
            try:
                futures = [pool.submit(_piece, url, part, s, min(s + PART_SIZE, total) - 1, count)
                           for s in range(0, total, PART_SIZE)]
                for fut in futures:
                    fut.result()
            finally:  # on the first failed piece, drop the pieces not started yet
                pool.shutdown(wait=True, cancel_futures=True)
        else:
            with resp, open(part, "wb") as f:
                _copy(resp, f, count)
    except (OSError, DriveError) as ex:  # network drop or timeout (socket errors are OSError), or disk full
        part.unlink(missing_ok=True)
        if isinstance(ex, DriveError):
            raise
        raise DriveError(f"Tải Drive bị ngắt giữa chừng ({count.done / 1e9:.2f} GB, {ex}). Thử lại.") from ex
    if total and count.done != total:
        part.unlink(missing_ok=True)
        raise DriveError(f"Tải Drive bị ngắt giữa chừng ({count.done / 1e9:.2f}/{total / 1e9:.2f} GB). Thử lại.")
    part.replace(out)
    if progress:
        progress(count.done, total or count.done)
