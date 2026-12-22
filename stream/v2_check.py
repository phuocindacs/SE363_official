"""Run the v2 rules over recorded rooms, offline (22/12): how often each alert fires, and whether it means anything.

There are no labels for these rules yet, so nothing here is an accuracy. `answers` compares the host's words after a
question with the host's words at an unrelated moment of the same room: a threshold is useful only if the first is
found much more often than the second.

    python stream/v2_check.py answers         # share of questions "answered", real moment and shifted moment
    python stream/v2_check.py questions       # `cau_hoi` alerts per hour, with examples
    python stream/v2_check.py coach           # reminders per hour, by rule
    python stream/v2_check.py words           # `tu_cam` alerts per hour, every sentence listed, to read by eye
    python stream/v2_check.py drops           # viewer drops: today's rule against CUSUM, the next minutes are the truth

Only part of most rooms has a transcript, so both the alerts and the hours are counted inside those parts only.

Shops of the phase test set are left out unless --test-shops, so that thresholds are not chosen on them.
"""
from __future__ import annotations

import argparse
import bisect
import collections
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
import comment_intel  # noqa: E402
import common  # noqa: E402
import live_coach  # noqa: E402
import speech_moderator  # noqa: E402

TEST_SHOPS = ("prettyskin", "bibomart", "yody", "locknlock", "ugreen")
FILES = (("comments.jsonl", common.TOPIC_COMMENTS), ("viewers.jsonl", common.TOPIC_VIEWERS),
         ("shop_events.jsonl", common.TOPIC_SHOP_EVENTS))


def rooms(test: bool) -> list[Path]:
    """Recorded rooms that have a transcript. "tt_x_p2" and the like stay separate rooms."""
    return [d for d in sorted(common.RAW_DIR.iterdir())
            if any(s in d.name for s in TEST_SHOPS) == test
            and ((d / "sentences_gip.json").exists() or (d / "sentences.json").exists())]


def events(d: Path) -> list[tuple[float, str, dict]]:
    """(t, topic, message) as the live topics would carry them, in time order."""
    f = d / "sentences_gip.json"
    data = json.loads((f if f.exists() else d / "sentences.json").read_text(encoding="utf-8"))
    out = [(float(s["end"]), common.TOPIC_SENTENCES, {**s, "t": float(s["end"])})
           for s in (data["utterances"] if isinstance(data, dict) else data) if (s.get("text") or "").strip()]
    for name, topic in FILES:
        p = d / name
        if p.exists():
            rows = [json.loads(line) for line in p.open(encoding="utf-8") if line.strip()]
            out += [(float(r["t"]), topic, r) for r in rows if r.get("t") is not None and r["t"] >= 0]
    out.sort(key=lambda e: e[0])
    return [(t, topic, {**m, "seq": i}) for i, (t, topic, m) in enumerate(out, 1)]


def covered(ev: list) -> list[tuple[float, float]]:
    """Parts of the room that have a transcript: a hole of 3 minutes or more ends a part."""
    parts: list[tuple[float, float]] = []
    for t in [t for t, topic, _ in ev if topic == common.TOPIC_SENTENCES]:
        if parts and t - parts[-1][1] < 180:
            parts[-1] = (parts[-1][0], t)
        else:
            parts.append((t, t))
    return parts


def play(d: Path, cls, topics: list[str], step: float = 5.0):
    """Feed one recorded room to a room class at speed 1; returns (hours of transcript, alerts raised in them)."""
    ev, room, raised, tick = events(d), cls(d.name), {}, 0.0
    room.add(common.TOPIC_SESSIONS, {"t": 0.0, "event": "start", "speed": 1.0}, 0.0)
    end = ev[-1][0] if ev else 0.0
    for t, topic, m in [*ev, (end + 1.0, common.TOPIC_SESSIONS, {"t": end, "event": "end"})]:
        while tick < t:
            for a in room.due(tick):
                raised[a["alert_id"]] = a
            tick += step
        if topic in topics:
            room.add(topic, m, t)
    for a in room.due(end + 1.0):
        raised[a["alert_id"]] = a
    parts = covered(ev)
    return sum(b - a for a, b in parts) / 3600, [x for x in raised.values() if any(a <= x["t"] < b for a, b in parts)]


def answers(dirs: list[Path]) -> None:
    real, shifted, n = [], [], 0
    for d in dirs:
        ev = events(d)
        room = comment_intel.Room(d.name)
        host = [(float(m["start"]), t, set(comment_intel.grams(comment_intel.subject(m["text"])))) for t, topic, m in ev
                if topic == common.TOPIC_SENTENCES]
        if not host:
            continue
        for g in host:
            room.weights.learn(dict.fromkeys(g[2], 1))
        end = host[-1][1]

        def best(q, t0: float) -> float:
            said = [h for h in host if t0 < h[1] <= t0 + comment_intel.WAIT_S]
            return max((room.weights.found(q, a[2] | (b[2] if b else set())) for a, b in zip(said, [None, *said])),
                       default=0.0)

        for t, topic, m in ev:
            if topic == common.TOPIC_COMMENTS and comment_intel.intent.classify(m["text"]) in comment_intel.intent.QUESTIONS:
                ws = comment_intel.subject(m["text"])
                if ws and host[0][0] <= t <= end - comment_intel.WAIT_S:
                    q = comment_intel.grams(ws)
                    n += 1
                    real.append(best(q, t))
                    others = [t + k * 600 for k in range(-12, 13) if k and host[0][0] <= t + k * 600 <= end - comment_intel.WAIT_S]
                    shifted.append([best(q, x) for x in others])
    print(f"{len(dirs)} rooms, {n} questions. Window: {comment_intel.WAIT_S:g} s after the question; "
          "shifted = the same room, 10 minutes or more away")
    print("  threshold   real   shifted   difference")
    pairs = [(r, s) for r, s in zip(real, shifted) if s]
    for th in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        a = sum(r >= th for r, _ in pairs) / len(pairs)
        b = sum(sum(x >= th for x in s) / len(s) for _, s in pairs) / len(pairs)
        print(f"  {th:9.1f}  {a:5.0%}   {b:6.0%}   {a - b:9.0%}")


def questions(dirs: list[Path]) -> None:
    hours, by_n, late, shown = 0.0, {1: 0, 2: 0, 3: 0}, 0, []
    for d in dirs:
        h, raised = play(d, comment_intel.Room, comment_intel.TOPICS)
        hours += h
        for a in raised:
            by_n[min(a["evidence"]["n_users"], 3)] += 1
            late += a["state"] == "xong"
            shown.append((a["evidence"]["n_users"], d.name, a))
        print(f"  {d.name[:46]:46s} {h:5.2f} h  {len(raised):4d} alerts")
    total = sum(by_n.values())
    print(f"{hours:.1f} h, {total} alerts, {total / hours:.1f} per hour; 1 / 2 / 3+ people: {by_n[1]} / {by_n[2]} / {by_n[3]}; "
          f"answered late: {late}")
    for n, name, a in sorted(shown, key=lambda x: (-x[0], x[1], x[2]["t"]))[:15]:
        print(f"    {n} | {name[3:20]} {a['t']:6.0f}s | {a['evidence']['text'][:60]} | {a['state']}")


def coach(dirs: list[Path]) -> None:
    hours, by, shown = 0.0, collections.Counter(), collections.defaultdict(list)
    for d in dirs:
        h, raised = play(d, live_coach.Room, live_coach.TOPICS)
        hours += h
        for a in raised:
            rule = a["evidence"].get("rule", a["kind"])
            by[rule] += 1
            shown[rule].append((d.name, a))
    print(f"{len(dirs)} rooms, {hours:.1f} h of transcript, {sum(by.values()) / hours:.1f} reminders per hour")
    for rule, n in by.most_common():
        print(f"  {rule:13s} {n:4d}  {n / hours:4.1f} per hour")
        for name, a in shown[rule][:: max(1, n // 4)][:4]:
            print(f"      {name[3:24]} {a['t']:6.0f}-{a['t_end'] or 0:.0f}s | {a['title']}")


def words(dirs: list[Path]) -> None:
    hours, by = 0.0, collections.defaultdict(list)
    for d in dirs:
        h, raised = play(d, speech_moderator.Room, speech_moderator.TOPICS)
        hours += h
        for a in raised:
            by[a["evidence"]["group"]].append((d.name, a))
    print(f"{len(dirs)} rooms, {hours:.1f} h of transcript, {sum(map(len, by.values())) / hours:.1f} alerts per hour")
    for group, rows in sorted(by.items(), key=lambda x: -len(x[1])):
        print(f"  {group}: {len(rows)}, {len(rows) / hours:.1f} per hour")
        for name, a in rows:
            print(f"      {name[3:20]} {a['t']:6.0f}s | {a['evidence']['match']} | {a['evidence']['text'][:150]}")


def drops(dirs: list[Path]) -> None:
    """A drop is real when the median of the 3 minutes after a moment is 30% or more under the median of the 4 minutes
    before it. An alert is right when viewers are still 25% down in the 3 minutes after it; a drop is caught by an alert
    between 1 minute before and 3 minutes after it. No label needed: rooms without a
    transcript count too (`dirs` only says which shops)."""
    lc = live_coach

    def med(ts, vs, a: float, b: float):
        x = vs[bisect.bisect_right(ts, a):bisect.bisect_right(ts, b)]
        return statistics.median(x) if len(x) >= 3 else None

    def times(ts):
        t = ts[0] + 240
        while t < ts[-1] - 180:
            yield t
            t += 5

    def real(ts, vs):
        out, cur = [], None
        for t in times(ts):
            b, a = med(ts, vs, t - 240, t), med(ts, vs, t, t + 180)
            if b and a is not None and b >= lc.MIN_VIEWERS and a <= 0.7 * b:
                if cur is None or t - cur[2] > 60:
                    out.append(cur)
                    cur = (a / b, t, t)
                else:
                    cur = (*min(cur[:2], (a / b, t)), t)
        return [c[1] for c in [*out, cur] if c]

    def rule(ts, vs):
        out, last = [], float("-inf")
        for t in times(ts):
            b, a = med(ts, vs, t - lc.BASE_FROM_S, t - lc.BASE_TO_S), med(ts, vs, t - lc.NOW_S, t)
            if b and a is not None and b >= lc.MIN_VIEWERS and a <= (1 - lc.DROP) * b and t - last >= lc.XEM_COOLDOWN_S:
                out.append(t)
                last = t
        return out

    def cusum(ts, vs, k: float = 0.2, h: float = 1.5):
        """Sum of how far log(viewers) is under its slow mean, beyond k; the best k, h of a small grid (22/12)."""
        out, last, m, g, p = [], float("-inf"), None, 0.0, 0.0
        for t, x in zip(ts, vs):
            y, dt, p = math.log(max(x, 1)), t - p, t
            if m is None or dt > 120:
                m, g = y, 0.0
                continue
            g = max(0.0, g + (m - y - k) * dt / 10)
            if g == 0:
                m += (y - m) * (1 - math.exp(-dt / 120))
            if g > h and ts[0] + 240 <= t < ts[-1] - 180:
                if math.exp(m) >= lc.MIN_VIEWERS and t - last >= lc.XEM_COOLDOWN_S:
                    out.append(t)
                    last = t
                m, g = y, 0.0
        return out

    test, rooms_, hours = any(s in d.name for d in dirs for s in TEST_SHOPS), [], 0.0
    for f in sorted(common.RAW_DIR.glob("*/viewers.jsonl")):
        if any(s in f.parent.name for s in TEST_SHOPS) != test:
            continue
        rows = sorted((float(d["t"]), int(d["viewers"])) for d in map(json.loads, filter(str.strip, f.open(encoding="utf-8")))
                      if d.get("t") is not None and d["t"] >= 0 and d.get("viewers") is not None)
        if len(rows) > 40 and rows[-1][0] - rows[0][0] > 600:
            rooms_.append(([t for t, _ in rows], [v for _, v in rows]))
            hours += (rows[-1][0] - rows[0][0]) / 3600
    truth = [real(*x) for x in rooms_]
    print(f"{len(rooms_)} rooms, {hours:.0f} h, {sum(map(len, truth))} real drops")
    for name, fn in (("rule in live_coach", rule), ("CUSUM", cusum)):
        n = right = caught = 0
        late: list[float] = []
        for (ts, vs), tr in zip(rooms_, truth):
            al = fn(ts, vs)
            n += len(al)
            right += sum((b := med(ts, vs, a - 300, a - 60)) is not None and (x := med(ts, vs, a, a + 180)) is not None
                         and x <= 0.75 * b for a in al)
            for q in tr:
                near = [a - q for a in al if -60 <= a - q <= 180]
                caught += bool(near)
                late += [min(near)] if near else []
        print(f"  {name}: {n} alerts ({n / hours:.1f} per hour), {right} right, {caught} drops caught, "
              f"{statistics.median(late):.0f} s after the drop (median)")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["answers", "questions", "coach", "words", "drops"])
    ap.add_argument("--test-shops", action="store_true", help="only the shops of the phase test set")
    args = ap.parse_args()
    globals()[args.what](rooms(args.test_shops))


if __name__ == "__main__":
    main()
