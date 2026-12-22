"""Room ids must stay distinct when one video is opened twice within the same second.

    python stream/test_room_ids.py
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent / "api")]
import manager  # noqa: E402

ids = [manager.unique_sid("cerave__run_1222_112458") for _ in range(3)]
assert ids == ["cerave__run_1222_112458", "cerave__run_1222_112458_2", "cerave__run_1222_112458_3"], ids
print("PASS: room ids are unique")
