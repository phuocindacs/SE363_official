"""Tests for stream/export_worker.handle_clip (12/12, norinpham_m4 room): at the end of a room J3 re-sends every clip
of the same version; a clip already cut must keep its file (the second cut failed and replaced it with an error), and
a cut that fails once on a broken temp file is tried again.

    python stream/test_export_retry.py      # last line must be OK
"""
import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_worker as E  # noqa: E402

MSG = {"stream_id": "room", "product": "m01", "version": 1, "clip_id": "m01_0011", "start": 11.0, "end": 101.0}
ARGS = types.SimpleNamespace(pg_dsn="x", no_video_checks=True, part_wait=1)


def patch(done="", results=()):
    calls = {"export": 0, "update": []}
    queue = list(results)

    def export_one_clip(msg, **kw):
        calls["export"] += 1
        return queue.pop(0)
    E.is_superseded = lambda dsn, msg: False
    E.already_exported = lambda dsn, msg: done
    E.reuse_export = lambda dsn, msg: ""
    E.export_one_clip = export_one_clip
    E.update_clip_pg = lambda dsn, msg, res: calls["update"].append(res)
    return calls


def test_end_of_room() -> None:
    """25/12, midora room: the last sentence ended 0.59 s after the last frame, so its clip waited 330 s for a part
    that never came and was dropped."""
    with tempfile.TemporaryDirectory() as tmp:
        room = Path(tmp)
        (room / "parts.csv").write_text("part_00000.ts,0.0,300.1\npart_00001.ts,300.1,1748.88\n", encoding="utf-8")
        wait = lambda end: E.wait_for_part(room, end, timeout_s=0.05, poll_s=0.02)  # noqa: E731
        assert wait(1700.0) and wait(1749.3) and not wait(1749.47), "still recording: the next part may come"
        (room / "meta.json").write_text("{}", encoding="utf-8")
        assert wait(1749.47), "recording finished: cut up to the last frame"
        assert not wait(1800.0), "far past the video is still an error"
    print("  [PASS] last clip of a finished room is cut, a room still recording keeps waiting")


def main() -> None:
    test_end_of_room()
    c = patch(done="stream/clips/room/m01_v1_m01_0011.mp4")
    assert E.handle_clip(MSG, ARGS, "", "ffmpeg", retry_wait_s=0) == {} and c["export"] == 0 and not c["update"]
    print("  [PASS] clip already cut for the same span: skipped, Postgres row untouched")

    c = patch(results=[{"error": "parts_clip.mp4: moov atom not found"}, {"file": "/app/data/stream/clips/x.mp4"}])
    res = E.handle_clip(MSG, ARGS, "", "ffmpeg", retry_wait_s=0)
    assert res.get("file") and c["export"] == 2 and c["update"] == [res], c
    print("  [PASS] broken temp file once: retried, the good result is stored")

    c = patch(results=[{"error": "sau.wav: Invalid data"}, {"error": "sau.wav: Invalid data"}])
    res = E.handle_clip(MSG, ARGS, "", "ffmpeg", retry_wait_s=0)
    assert c["export"] == 2 and c["update"] == [res] and res["error"], c
    print("  [PASS] failing twice: stops after 2 tries, error stored")

    c = patch(results=[{"error": "timed out waiting for part covering 101.0s in room"}])
    E.handle_clip(MSG, ARGS, "", "ffmpeg", retry_wait_s=0)
    assert c["export"] == 1, c
    print("  [PASS] part never written (waited 330 s already): no second wait")
    import report_html  # same room: the report crashed on the clip that had no file
    assert report_html.thumb_data_uri("") == ""
    print("  [PASS] report_html: a clip without a file gets no thumbnail instead of crashing the report")
    print("OK")


if __name__ == "__main__":
    main()
