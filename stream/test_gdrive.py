"""Offline tests for opening a room from a Google Drive share link (stream/api/gdrive.py). No network.

Run:
    python stream/test_gdrive.py
"""
import io
import sys
import tempfile
from email.message import Message
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream" / "api"))

import gdrive  # noqa: E402

FID = "1c9rMggn1XbFE-zHx0U4nScMhd2pVaePw"

# Shape of Drive's "can't scan this file for viruses" page for files over ~100 MB (fields seen in 2025-2026)
WARNING_PAGE = f"""<html><body><p>Google Drive can't scan this file for viruses.</p>
<form id="download-form" action="https://drive.usercontent.google.com/download" method="get">
<input type="submit" id="uc-download-link" value="Download anyway">
<input type="hidden" name="id" value="{FID}"><input type="hidden" name="export" value="download">
<input type="hidden" name="confirm" value="t"><input type="hidden" name="uuid" value="ab&amp;12">
</form></body></html>"""


class FakeResp(io.BytesIO):
    def __init__(self, body: bytes, ctype: str, url: str = "https://drive.usercontent.google.com/download",
                 length: int | None = None, status: int = 200, ranges: bool = False):
        super().__init__(body)
        self.status = status
        self.headers = Message()
        self.headers["Content-Type"] = ctype
        if length is not None:
            self.headers["Content-Length"] = str(length)
        if ranges:
            self.headers["Accept-Ranges"] = "bytes"
        self._url = url

    def geturl(self) -> str:
        return self._url


def test_file_id() -> None:
    links = [f"https://drive.google.com/file/d/{FID}/view?usp=sharing",
             f"https://drive.google.com/file/d/{FID}/view?usp=drivesdk",
             f"https://drive.google.com/open?id={FID}",
             f"https://drive.google.com/uc?id={FID}&export=download",
             f"https://drive.usercontent.google.com/download?id={FID}&export=download"]
    for link in links:
        assert gdrive.is_drive_link(link), link
        assert gdrive.file_id(link) == FID, link
    assert not gdrive.is_drive_link("https://example.com/video.mp4")
    for bad in ("https://drive.google.com/drive/folders/1Wr4T-TFHUznz0TqI0CWQ6K1iFUKj5AOt",
                "https://drive.google.com/drive/my-drive"):
        try:
            gdrive.file_id(bad)
        except gdrive.DriveError:
            continue
        raise AssertionError(f"should refuse {bad}")
    print("  [PASS] file id from share links, folder link refused")


def test_form_url() -> None:
    url = gdrive.form_url(WARNING_PAGE)
    assert url is not None and url.startswith("https://drive.usercontent.google.com/download?")
    assert f"id={FID}" in url and "confirm=t" in url and "uuid=ab%2612" in url, url
    assert gdrive.form_url("<html>no form</html>") is None
    print("  [PASS] real download URL from the virus-scan page")


def test_page_error() -> None:
    assert gdrive.page_error("<html>Sign in</html>", "https://accounts.google.com/v3/signin") == gdrive.NOT_SHARED
    assert "lượt tải" in gdrive.page_error("Too many users have viewed or downloaded this file", "https://x")
    print("  [PASS] HTML answers turn into actionable messages")


def test_download_via_warning_page() -> None:
    video = b"\x00\x00\x00\x18ftypmp42" + b"x" * 5000
    answers = [FakeResp(WARNING_PAGE.encode(), "text/html"), FakeResp(video, "video/mp4", length=len(video))]
    asked: list[str] = []
    orig = gdrive._open
    gdrive._open = lambda u, h=None: (asked.append(u), answers.pop(0))[1]
    try:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / f"drive_{FID}" / "video.mp4"
            seen: list[tuple[int, int]] = []
            gdrive.download(FID, out, lambda d, t: seen.append((d, t)))
            assert out.read_bytes() == video
            assert not out.with_name("video.mp4.part").exists()
            assert seen[-1] == (len(video), len(video))
            assert "uuid=" in asked[1]
    finally:
        gdrive._open = orig
    print("  [PASS] download goes through the warning page, renames .part when complete")


def test_download_errors() -> None:
    orig = gdrive._open
    try:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "video.mp4"
            gdrive._open = lambda u, h=None: FakeResp(b"<html>Sign in to continue</html>", "text/html",
                                              url="https://accounts.google.com/ServiceLogin")
            try:
                gdrive.download(FID, out)
                raise AssertionError("private file should fail")
            except gdrive.DriveError as ex:
                assert str(ex) == gdrive.NOT_SHARED
            gdrive._open = lambda u, h=None: FakeResp(b"short", "video/mp4", length=1000)
            try:
                gdrive.download(FID, out)
                raise AssertionError("truncated download should fail")
            except gdrive.DriveError as ex:
                assert "ngắt" in str(ex)
            assert not out.exists() and not out.with_name("video.mp4.part").exists()

            class Dropped(FakeResp):  # connection lost after the first chunk
                def read(self, n=-1):
                    if self.tell():
                        raise TimeoutError("timed out")
                    return super().read(n)

            gdrive._open = lambda u, h=None: Dropped(b"y" * (3 << 20), "video/mp4", length=3 << 20)
            try:
                gdrive.download(FID, out)
                raise AssertionError("dropped connection should fail")
            except gdrive.DriveError as ex:
                assert "ngắt" in str(ex)
            assert not out.exists() and not out.with_name("video.mp4.part").exists()
    finally:
        gdrive._open = orig
    print("  [PASS] private file and cut download give clear errors, leave no file")


def test_parallel_ranges() -> None:
    """Big file with range support: pieces over several connections, one piece drops once and is fetched again."""
    blob = bytes(range(256)) * 40  # 10 240 bytes
    saved = (gdrive._open, gdrive.PARALLEL_MIN, gdrive.PART_SIZE, gdrive.WORKERS, gdrive.time.sleep)
    gdrive.PARALLEL_MIN, gdrive.PART_SIZE, gdrive.WORKERS = 1000, 700, 4
    gdrive.time.sleep = lambda s: None
    dropped = []

    class Cut(FakeResp):  # first try of the piece at 2100 loses the connection after 100 bytes
        def read(self, n=-1):
            if self.tell() >= 100:
                raise ConnectionResetError("reset")
            return super().read(min(n, 100 - self.tell()) if n > 0 else 100)

    def fake_open(url, headers=None):
        rng = (headers or {}).get("Range")
        if rng is None:  # first answer: whole file announced, ranges accepted
            return FakeResp(blob, "video/mp4", length=len(blob), ranges=True)
        start, end = map(int, rng.removeprefix("bytes=").split("-"))
        if start == 2100 and not dropped:
            dropped.append(start)
            return Cut(blob[start:end + 1], "video/mp4", status=206)
        return FakeResp(blob[start:end + 1], "video/mp4", status=206)

    gdrive._open = fake_open
    try:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "video.mp4"
            seen: list[tuple[int, int]] = []
            gdrive.download(FID, out, lambda d, t: seen.append((d, t)))
            assert out.read_bytes() == blob
            assert dropped == [2100]
            assert seen[-1] == (len(blob), len(blob))
    finally:
        gdrive._open, gdrive.PARALLEL_MIN, gdrive.PART_SIZE, gdrive.WORKERS, gdrive.time.sleep = saved
    print("  [PASS] parallel range download, dropped piece fetched again, bytes in order")


if __name__ == "__main__":
    test_file_id()
    test_form_url()
    test_page_error()
    test_download_via_warning_page()
    test_download_errors()
    test_parallel_ranges()
    print("OK")
