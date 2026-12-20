"""Test save_video.py: phòng giả 3 mảnh .ts, "Drive" là một thư mục trên máy (rclone chép được thư mục thường).

    python collect/test_save_video.py      # cần ffmpeg; không có rclone thì bỏ qua phần đẩy
"""
import contextlib
import io
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import save_video  # noqa: E402


def run(*argv: str) -> tuple[int, str]:
    old, out = sys.argv, io.StringIO()
    sys.argv = ["save_video.py", *argv]
    out.reconfigure = lambda **_: None
    code = 0
    try:
        with contextlib.redirect_stdout(out):
            save_video.main()
    except SystemExit as ex:
        code = ex.code if isinstance(ex.code, int) else 1
        out.write("" if isinstance(ex.code, int) else str(ex.code))
    finally:
        sys.argv = old
    return code, out.getvalue()


def make_room(folder: Path) -> None:
    """9 giây, mảnh 3 giây; mảnh cuối đổi độ phân giải như phòng midora 21/12."""
    (folder / "parts").mkdir(parents=True)
    rows = []
    for i, size in enumerate(("160x284", "160x284", "108x192")):
        subprocess.run([save_video.ffmpeg_exe(), "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=s={size}:r=25",
                        "-f", "lavfi", "-i", "sine", "-t", "3", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                        "-output_ts_offset", str(i * 3), str(folder / "parts" / f"part_{i:05d}.ts")], check=True)
        rows.append(f"part_{i:05d}.ts,{i * 3}.0,{i * 3 + 3}.0")
    (folder / "parts.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (folder / "comments.jsonl").write_text("{}\n", encoding="utf-8")
    (folder / "ffmpeg.log").write_text("log\n", encoding="utf-8")


def main() -> None:
    with tempfile.TemporaryDirectory() as t:
        save_video.RAW = Path(t) / "raw"
        room, drive = save_video.RAW / "room_x", Path(t) / "drive"
        make_room(room)
        code, out = run("--stream-id", "khong_co")
        assert code == 99, (code, out)
        code, out = run("--stream-id", "room_x")
        assert code == 0 and abs(save_video.duration(room / "video.mp4") - 9) < 0.5, (code, out)
        dec = subprocess.run([save_video.ffmpeg_exe(), "-v", "error", "-i", str(room / "video.mp4"), "-f", "null", "-"],
                             capture_output=True, text=True)
        assert dec.returncode == 0 and not dec.stderr.strip(), dec.stderr
        assert len(list((room / "parts").glob("*.ts"))) == 3, "parts must stay"
        first = (room / "video.mp4").stat().st_mtime_ns
        assert "not merged again" in run("--stream-id", "room_x")[1]
        assert (room / "video.mp4").stat().st_mtime_ns == first
        print("  [PASS] merge: length, resolution change, parts kept, second run reuses video.mp4; no parts -> 99")

        (room / "video.mp4").write_bytes(b"hong")  # ghép dở: phải ghép lại
        assert run("--stream-id", "room_x")[0] == 0 and abs(save_video.duration(room / "video.mp4") - 9) < 0.5
        with (room / "parts.csv").open("a", encoding="utf-8") as f:
            f.write("part_00003.ts,9.0,60.0\n")
        code, out = run("--stream-id", "room_x", "--remote", str(drive))
        assert code == 1 and not drive.exists(), (code, out)
        (room / "parts.csv").write_text("".join((room / "parts.csv").read_text().splitlines(True)[:3]))
        print("  [PASS] broken video.mp4 merged again; missing part -> error, nothing uploaded")

        if not shutil.which("rclone"):
            print("  [SKIP] upload (no rclone)")
        else:
            code, out = run("--stream-id", "room_x", "--remote", str(drive))
            assert code == 0 and "checked" in out, (code, out)
            assert {p.name for p in drive.iterdir()} == {"video.mp4", "comments.jsonl", "parts.csv"}, list(drive.iterdir())
            assert (drive / "video.mp4").read_bytes() == (room / "video.mp4").read_bytes()
            print("  [PASS] upload: video + events, no ffmpeg.log, no parts, checked")
    print("ALL SAVE_VIDEO TESTS PASSED")


if __name__ == "__main__":
    main()
