"""Mở video của phiên cho ffmpeg: tìm ffmpeg, và đọc video trên Drive qua `rclone serve http` (không tải cả file).

ASR live (`stream/asr_worker.py`), hậu kỳ clip (`highlight/hau_ky.py`) và các script ASR dùng hai hàm này.
"""

import contextlib
import shutil
import socket
import subprocess
import sys
import time
import urllib.request


def find_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg  # máy Windows của nhóm lấy ffmpeg từ imageio-ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


@contextlib.contextmanager
def video_root(src):
    """Gốc chứa <phiên>/video.mp4: thư mục local, hoặc URL của `rclone serve http` khi nguồn là remote."""
    if not src.is_remote:
        yield str(src.local)
        return
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen([shutil.which("rclone") or "rclone", "serve", "http", src.src, "--addr",
                             f"127.0.0.1:{port}", "--read-only", "--vfs-cache-mode", "off"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(120):
            if proc.poll() is not None:
                sys.exit(f"rclone serve http thoát với mã {proc.returncode}, kiểm tra remote {src.src}")
            try:
                urllib.request.urlopen(url, timeout=2).close()
                break
            except OSError:
                time.sleep(0.5)
        else:
            sys.exit("rclone serve http không lên sau 60 giây")
        yield url
    finally:
        proc.terminate()
        proc.wait()
