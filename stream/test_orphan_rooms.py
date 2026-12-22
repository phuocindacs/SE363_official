"""Rooms the API opened and lost on restart get an `end` event; rooms it did not open are left alone.

    python stream/test_orphan_rooms.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
sys.path.insert(0, str(ROOT / "stream" / "api"))
import manager  # noqa: E402

with tempfile.TemporaryDirectory() as tmp:
    manager.ROOMS = Path(tmp)
    manager.write_room("opened_here", {"source": "local", "start": 0.0})
    rows = [{"stream_id": "opened_here", "shop": "s", "channel": "c", "source": "local", "speed": 5, "t": 42.5},
            {"stream_id": "from_cli", "shop": "s", "channel": "c", "source": "replay", "speed": 1, "t": 9.0}]
    sent: list[tuple[str, str, dict]] = []
    ended = manager.end_orphan_rooms(rows, lambda topic, key, msg: sent.append((topic, key, msg)))

assert ended == ["opened_here"], ended
assert len(sent) == 1
topic, key, msg = sent[0]
assert topic == "live.sessions" and key == "opened_here"
assert msg["event"] == "end" and msg["t"] == 42.5 and msg["stream_id"] == "opened_here", msg
print("OK orphan rooms")
