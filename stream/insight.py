"""v2 insights after a session (22/12): what the seller could try next time, from this shop's own numbers only.

Two kinds of rows:
  effect   "after X, viewers (or comments) went up/down". X = pinning another product, saying a price again, a silence,
           asking viewers to comment. Tested inside each session: the X moments are slid together around the session
           (circular shift, every 5 s), which keeps their spacing and the ups and downs of the room, and the real mean
           is compared with the slid ones. Kept only if it passes Benjamini-Hochberg at Q over all tests of the report
           and has the same sign in both halves of the data. This says "together with", not "because of".
           Checked 22/12 with moments borrowed from other shops: 2% of 325 made-up reports kept a false effect; the
           real reports of 13 shops kept 2 of 36 (only ~40 minutes of most sessions have a transcript).
  count    plain counts: products, unanswered questions, silences, forbidden phrases, repeated script, returning viewers,
           and two for a shop that wants its viewers back (23/12): how often the host asked them to follow or write to the
           shop inside TikTok, and the minutes that brought the most buying comments, to cut again for its own channels.

No LLM: sentences are templates filled from `numbers`, so a number in the text is always a number in the table.
Several sessions of one shop are pooled (each keeps its own shifts). Shops are never compared with each other.

    python stream/insight.py --folder data/raw/tt_x_20261221_0001 [more folders of the same shop] [--out dir]
    python stream/insight.py --pg-dsn ... --stream-id ID [ID ...]
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
import comment_intel  # noqa: E402
import common  # noqa: E402
import intent  # noqa: E402
import live_coach  # noqa: E402
import speech_moderator  # noqa: E402

STEP = 5                  # seconds between two points of an outcome curve
Q = 0.10                  # false discovery rate over the tests of one report
MIN_EVENTS = 8            # fewer moments than this: not tested
MIN_VIEWERS = 20
SILENT_S = 15.0
HOLE_S = 180.0            # no sentence for this long: ASR has no text there, not a silent host
ASK = re.compile(r"(?<!\w)(comment|còm men|bình luận|thả tim|chia sẻ|để lại (?:chiều cao|cân nặng|size)|cho (?:em|shop|mình) (?:xin|biết))(?!\w)")
INVITE = re.compile(r"(?<!\w)(fol(?:l?ow|lo|o|log|long)|(?:phô|pho) (?:lô|lâu|lo)|theo dõi (?:kênh|shop|phiên|nhà|bên|em|tụi|tài khoản)|"
                    r"nhắn (?:\w+ ){0,2}(?:hộp thư|kênh|shop|nhà|tiktok|khung chat|cho em|bên em)|khung chat|hộp thư)(?!\w)")
INVITES_PER_HOUR = 4      # fewer than this is worth a line; the 41 recorded sessions: median 1.4
BUY = ("chot", *intent.QUESTIONS)
PEAK_S, PEAK_APART_S = 60, 180
Events = list[tuple[float, str, dict[str, Any]]]


# ---- reading a session: (t, topic, message) in time order, as the live topics would carry them

def from_folder(d: Path) -> Events:
    import v2_check
    return v2_check.events(d)


def from_pg(conn, sid: str) -> Events:
    kinds = {"comment": common.TOPIC_COMMENTS, "viewer": common.TOPIC_VIEWERS, "shop_event": common.TOPIC_SHOP_EVENTS}
    with conn.cursor() as cur:
        cur.execute('SELECT utt_id, "start", "end", text FROM sentences WHERE stream_id = %s', (sid,))
        out = [(float(e), common.TOPIC_SENTENCES, {"utt_id": u, "start": s, "end": e, "text": x, "t": e})
               for u, s, e, x in cur.fetchall()]
        cur.execute("SELECT kind, t, payload FROM raw_events WHERE stream_id = %s", (sid,))
        out += [(float(t), kinds[k], {**(p if isinstance(p, dict) else json.loads(p)), "t": t})
                for k, t, p in cur.fetchall() if k in kinds]
    out.sort(key=lambda e: e[0])
    return [(t, topic, {**m, "seq": i}) for i, (t, topic, m) in enumerate(out, 1)]


def warned_pg(conn, sid: str) -> list[dict[str, Any]] | None:
    """Speech alerts raised during the live, with what only the LLM found and without what it or the shop refused.
    None when there is not one row: the service may not have been running, so the report replays the dictionary."""
    with conn.cursor() as cur:
        cur.execute("""SELECT a.title, a.suggest, a.evidence, a.state = 'huy' OR COALESCE(f.verdict = 'bao_nham', FALSE)
                       FROM alerts a LEFT JOIN alert_feedback f ON f.stream_id = a.stream_id AND f.alert_id = a.alert_id
                       WHERE a.stream_id = %s AND a.kind = 'tu_cam' ORDER BY a.t""", (sid,))
        rows = cur.fetchall()
    return [{"title": a, "suggest": b, "evidence": e if isinstance(e, dict) else json.loads(e)}
            for a, b, e, refused in rows if not refused] if rows else None


class Session:
    def __init__(self, sid: str, ev: Events, warned: list[dict[str, Any]] | None = None):
        self.sid, self.ev, self.warned = sid, ev, warned
        get = lambda topic: [m for _, x, m in ev if x == topic]  # noqa: E731
        self.sents = sorted((float(m["start"]), float(m["end"]), str(m["text"])) for m in get(common.TOPIC_SENTENCES))
        self.comments = [(float(m["t"]), str(m.get("text") or ""), m.get("user_hash")) for m in get(common.TOPIC_COMMENTS)]
        self.viewers = [(float(m["t"]), int(m["viewers"])) for m in get(common.TOPIC_VIEWERS) if m.get("viewers") is not None]
        self.pins: list[tuple[float, str]] = []
        for m in get(common.TOPIC_SHOP_EVENTS):
            pid = str(m.get("pop_product_id") or "")
            if pid and pid != "0" and (not self.pins or self.pins[-1][1] != pid):
                self.pins.append((float(m["t"]), pid))
        self.end = ev[-1][0] if ev else 0.0
        self.parts: list[tuple[float, float]] = []          # parts of the session that have a transcript
        for s, e, _ in self.sents:
            if self.parts and s - self.parts[-1][1] < HOLE_S:
                self.parts[-1] = (self.parts[-1][0], max(e, self.parts[-1][1]))
            else:
                self.parts.append((s, e))
        self.heard_s = sum(b - a for a, b in self.parts)
        self.grid = np.arange(0, self.end + STEP, STEP, dtype=float)

    def silences(self) -> list[tuple[float, float]]:
        return [(a, b - a) for (_, a, _), (b, _, _) in zip(self.sents, self.sents[1:]) if SILENT_S <= b - a < HOLE_S]

    def moments(self) -> dict[str, list[float]]:
        price, last = [], float("-inf")
        for s, e, x in self.sents:
            if live_coach.PRICE.search(x):
                if s - last >= 60:
                    price.append(s)
                last = e
        ask, last = [], float("-inf")
        for s, e, x in self.sents:
            if ASK.search(x.lower()):
                if s - last >= 60:
                    ask.append(e)
                last = e
        return {"doi_mon": [t for t, _ in self.pins[1:]], "bao_gia": price, "im_lang": [t for t, _ in self.silences()], "moi_comment": ask}

    def curves(self) -> dict[str, np.ndarray]:
        """Outcome at every grid point t, as if something happened at t; NaN where it cannot be measured."""
        n, out = len(self.grid), {}
        lv = np.full(n, np.nan)                              # viewers at each grid point, held for at most 60 s
        if self.viewers:
            ts, vs = np.array([t for t, _ in self.viewers]), np.array([v for _, v in self.viewers], float)
            i = np.searchsorted(ts, self.grid, side="right") - 1
            ok = (i >= 0) & (self.grid - ts[np.maximum(i, 0)] <= 60)
            lv[ok] = vs[i[ok]]
        view = lambda a, b: _window(lv, a, b)                # noqa: E731
        before, after = view(-60, 0), view(30, 150)
        out["viewers"] = np.where(before >= MIN_VIEWERS, 100 * (after - before) / np.maximum(before, 1), np.nan)
        c = np.histogram([t for t, *_ in self.comments], bins=np.append(self.grid, self.grid[-1] + STEP))[0].astype(float)
        m = _window(c, 0, 60) - _window(c, -60, 0)
        out["comments"] = m * (60 / STEP) if len(self.comments) >= 30 else np.full(n, np.nan)      # per minute
        inside = np.zeros(n, bool)
        for a, b in self.parts:                              # moments come from speech: compare inside the same parts
            inside |= (self.grid >= a) & (self.grid <= b)
        return {k: np.where(inside, v, np.nan) for k, v in out.items()}


def _window(x: np.ndarray, a: float, b: float) -> np.ndarray:
    """Mean of x over (t+a, t+b] for each grid point t; NaN if it leaves the session or has under half its points."""
    i, j, n = int(a // STEP), int(b // STEP), len(x)
    ok = ~np.isnan(x)
    s, k = np.append(0, np.cumsum(np.where(ok, x, 0.0))), np.append(0, np.cumsum(ok))
    t = np.arange(n)
    lo, hi = t + i + 1, t + j + 1
    good = (lo >= 0) & (hi <= n)
    lo, hi = np.clip(lo, 0, n), np.clip(hi, 0, n)
    cnt = k[hi] - k[lo]
    return np.where(good & (cnt * 2 >= j - i), (s[hi] - s[lo]) / np.maximum(cnt, 1), np.nan)


# ---- effects

def effect(pairs: list[tuple[np.ndarray, list[float]]], rng: np.random.Generator, draws: int = 1999) -> dict[str, Any] | None:
    """`pairs`: (outcome curve, moments) of each session. None when there are too few moments."""
    real, slid, base = [], [], []
    for y, ts in pairs:
        ok = np.flatnonzero(~np.isnan(y))                    # slide over measurable points only
        pos = np.searchsorted(ok, [int(t // STEP) for t in ts])
        pos = np.unique([p for p, t in zip(pos, ts) if p < len(ok) and ok[p] == int(t // STEP)]).astype(int)
        if len(pos) < 2 or len(ok) < 120:                    # under 10 minutes: nothing to slide in
            continue
        z = y[ok]
        real.append(z[pos])
        base.append(z.mean())
        slid.append(np.stack([z[(pos + s) % len(ok)] for s in rng.integers(1, len(ok), draws)]).sum(1))
    n = sum(map(len, real))
    if n < MIN_EVENTS:
        return None
    mean = float(np.concatenate(real).mean())
    null = np.sum(slid, axis=0) / n
    centre = float(null.mean())
    p = float((1 + np.sum(np.abs(null - centre) >= abs(mean - centre) - 1e-12)) / (draws + 1))
    allr = np.concatenate([r - b for r, b in zip(real, base)])          # against the usual change of its own session
    if len(real) >= 2:                                       # halves: sessions in turn, or first and second half of one
        halves = [np.concatenate([r - b for r, b in list(zip(real, base))[i::2]]) for i in (0, 1)]
    else:
        halves = [allr[: n // 2], allr[n // 2:]]
    boot = rng.choice(allr, (999, n)).mean(1)
    return {"n": n, "sessions": len(real), "change": round(float(allr.mean()), 2), "low": round(float(np.quantile(boot, .05)), 2),
            "high": round(float(np.quantile(boot, .95)), 2), "p": round(p, 4),
            "stable": bool(all(len(h) >= 3 and np.sign(h.mean()) == np.sign(allr.mean()) for h in halves))}


def effects(ss: list[Session], seed: int = 0) -> list[dict[str, Any]]:
    rng, rows = np.random.default_rng(seed), []
    parts = [(s.curves(), s.moments()) for s in ss]
    for what in ("doi_mon", "bao_gia", "im_lang", "moi_comment"):
        for on in ("viewers", "comments"):
            r = effect([(c[on], m[what]) for c, m in parts], rng)
            if r:
                rows.append({"what": what, "on": on, **r})
    ranked = sorted(rows, key=lambda r: r["p"])
    last = max((i for i, r in enumerate(ranked, 1) if r["p"] <= Q * i / len(ranked)), default=0)
    for i, r in enumerate(ranked, 1):
        r["kept"] = i <= last and r["stable"]
    return rows


# ---- counts

def replay(s: Session, room) -> list[dict[str, Any]]:
    room.add(common.TOPIC_SESSIONS, {"t": 0.0, "event": "start", "speed": 1.0}, 0.0)
    tick, raised = 0.0, {}
    for t, topic, m in [*s.ev, (s.end + 1, common.TOPIC_SESSIONS, {"t": s.end, "event": "end"})]:
        while tick < t:
            raised.update({a["alert_id"]: a for a in room.due(tick)})
            tick += STEP
        room.add(topic, m, t)
    raised.update({a["alert_id"]: a for a in room.due(s.end + 1)})
    return [a for a in raised.values() if any(x <= a["t"] <= y for x, y in s.parts)]


def products(s: Session) -> list[dict[str, Any]]:
    """Per pinned product: minutes pinned, comments that order, questions, viewers against the session's median."""
    mid = statistics.median(v for _, v in s.viewers) if s.viewers else 0
    out: dict[str, dict[str, Any]] = {}
    for (a, pid), (b, _) in zip(s.pins, [*s.pins[1:], (s.end, "")]):
        r = out.setdefault(pid, {"product_id": pid, "first_t": a, "minutes": 0.0, "chot": 0, "hoi": 0, "v": []})
        r["minutes"] += (b - a) / 60
        said = [intent.classify(x) for t, x, _ in s.comments if a <= t < b]
        r["chot"] += said.count("chot")
        r["hoi"] += sum(x in intent.QUESTIONS for x in said)
        r["v"] += [v for t, v in s.viewers if a <= t < b]
    for r in out.values():
        v = r.pop("v")
        r["minutes"] = round(r["minutes"], 1)
        r["viewers_vs_session_pct"] = round(100 * (statistics.mean(v) / mid - 1)) if v and mid else None
    return sorted(out.values(), key=lambda r: (-r["chot"], -r["hoi"], -r["minutes"]))


def repeated(s: Session, min_words: int = 8, same: float = 0.8) -> dict[str, Any]:
    """Share of long sentences said almost word for word before (word 3-grams): recorded speech looks like this."""
    where: dict[tuple, set[int]] = collections.defaultdict(set)
    n, again, example = 0, 0, ""
    for i, (_, _, x) in enumerate(s.sents):
        w = speech_moderator.normal(x).split()
        if len(w) < min_words:
            continue
        g = {tuple(w[k:k + 3]) for k in range(len(w) - 2)}
        hits = collections.Counter(j for k in g for j in where[k])
        n += 1
        if hits and hits.most_common(1)[0][1] >= same * len(g):
            again += 1
            example = example or x
        for k in g:
            where[k].add(i)
    return {"sentences": n, "repeated": again, "pct": round(100 * again / n) if n else 0, "example": example[:160]}


def invites(s: Session) -> int:
    """Times the host asked viewers to follow or write to the shop inside TikTok (one per minute at most)."""
    n, last = 0, float("-inf")
    for a, _, x in s.sents:
        if a - last >= 60 and INVITE.search(x.lower()):
            n, last = n + 1, a
    return n


def peaks(s: Session, most: int = 3) -> dict[str, Any] | None:
    """The minutes with the most buying comments (orders, questions about the product), and what the host was saying.
    A peak must be rarer than chance for a room this busy (Poisson, over all minutes looked at) and viewers must not be
    leaving. The host's words come first: comments are counted in the minute after them.
    Words with a violation in them are never shown as something to say again."""
    words, told = speech_moderator.Words(), [a["evidence"].get("match") for a in s.warned or []]
    buys = np.array(sorted(t for t, x, _ in s.comments if intent.classify(x) in BUY))
    inside = [t for t in s.grid if any(a <= t <= b for a, b in s.parts)]
    if len(buys) < 5 or s.heard_s < 600:
        return None
    count = lambda t: int(np.searchsorted(buys, t + PEAK_S, "right") - np.searchsorted(buys, t, "right"))  # noqa: E731
    n = {t: count(t) for t in inside}
    usual = sum(n.values()) / len(n)
    view, out = s.curves()["viewers"], []
    for t in sorted(inside, key=lambda t: (-n[t], t)):
        tail = 1 - sum(math.exp(-usual) * usual ** k / math.factorial(k) for k in range(n[t]))
        if len(out) == most or n[t] < 3 or tail * len(inside) * STEP / PEAK_S > 0.1:
            break
        change = float(view[int(t // STEP)])
        rush = float(buys[np.searchsorted(buys, t, "right") + n[t] // 5])   # when most of them started, not the first stray one
        said = " ".join(x for a, b, x in s.sents if a < rush and b > rush - 20).strip()
        heard = speech_moderator.normal(said)
        if not said or words.search(said, stream_id=s.sid) or any(m and m in heard for m in told):
            continue
        if change < -5 or any(abs(rush - o["t"]) < PEAK_APART_S for o in out):
            continue
        out.append({"t": rush, "from": tc(max(0, rush - 20)), "comments": n[t], "said": said[:220],
                    "product_id": next((p for a, p in reversed(s.pins) if a <= t), None),
                    "viewers_pct": None if math.isnan(change) else round(change)})
    return {"moments": out, "n": len(out), "usual_per_min": round(usual, 1)} if out else None


def returning(ss: list[Session]) -> dict[str, Any] | None:
    """Commenters of the last session already seen in the earlier ones (user_hash uses one salt for all sessions)."""
    who = [{u for *_, u in s.comments if u} for s in ss]
    if len(ss) < 2 or len(who[-1]) < 10:
        return None
    old = set().union(*who[:-1])
    return {"commenters": len(who[-1]), "seen_before": len(who[-1] & old), "pct": round(100 * len(who[-1] & old) / len(who[-1])),
            "earlier_sessions": len(ss) - 1}


# ---- report

WHAT = {"doi_mon": "đổi món ghim", "bao_gia": "nhắc tới giá", "im_lang": f"im lặng từ {SILENT_S:.0f} giây", "moi_comment": "mời khách tương tác"}
TRY = {("doi_mon", -1): "Báo trước món tiếp theo khoảng 30 giây rồi mới đổi", ("doi_mon", 1): "Đổi món sớm hơn khi một món đã nói lâu",
       ("bao_gia", -1): "Giới thiệu món kỹ hơn trước khi báo giá", ("bao_gia", 1): "Nhắc giá và ưu đãi đều hơn",
       ("im_lang", -1): "Soạn sẵn vài câu hoặc câu hỏi của khách để lấp khoảng lặng",
       ("moi_comment", 1): "Mời khách để lại câu hỏi, chiều cao cân nặng thường xuyên hơn",
       ("moi_comment", -1): "Bớt câu mời tương tác, thay bằng thông tin của món"}


def num(x: float) -> str:
    return f"{x:g}".replace(".", ",")


def report(ss: list[Session], seed: int = 0) -> dict[str, Any]:
    ss = sorted(ss, key=lambda s: re.findall(r"\d{8}_\d{4}", s.sid) or [s.sid])
    rows: list[dict[str, Any]] = []

    def row(kind: str, title: str, suggest: str, check: str, numbers: dict[str, Any], sure: str = "đếm") -> None:
        rows.append({"id": f"I{len(rows) + 1}", "kind": kind, "title": title, "suggest": suggest, "check": check,
                     "numbers": numbers, "sure": sure})

    tests = effects(ss, seed)
    for r in tests:
        side = 1 if r["change"] > 0 else -1
        if not r["kept"] or (r["what"], side) not in TRY:
            continue
        up, unit = "tăng" if side > 0 else "giảm", "%" if r["on"] == "viewers" else " comment mỗi phút"
        a, b = sorted((abs(r["low"]), abs(r["high"])))
        who = "người xem trong 2 phút sau" if r["on"] == "viewers" else "comment trong 1 phút sau"
        row("effect", f"Sau khi {WHAT[r['what']]}, {who} {up} thêm {num(abs(r['change']))}{unit} so với bình thường của buổi "
            f"({r['n']} lần, khoảng tin cậy {num(a)} đến {num(b)})", TRY[r["what"], side],
            "Buổi tới làm thử ở một nửa số lần rồi xem lại dòng này", r, "có kiểm định")

    asked = [a for s in ss for a in replay(s, comment_intel.Room(s.sid)) if a["kind"] == "cau_hoi" and a["state"] != "xong"]
    if asked:
        # the same topic many times is worth a prepared answer: group by words, over all sessions
        groups: list[list] = []
        for a in asked:
            ws = set(comment_intel.subject(a["evidence"].get("text") or a["title"]))
            for g in groups:
                if ws and len(ws & g[0]) >= 0.5 * min(len(ws), len(g[0])):
                    g[1].append(a)
                    break
            else:
                groups.append([ws, [a]])
        groups.sort(key=lambda g: -len(g[1]))
        top = [{"question": g[1][0]["evidence"].get("text") or g[1][0]["title"], "times": len(g[1])} for g in groups[:3]]
        again = [f"“{x['question'][:80]}” ({x['times']} lần)" for x in top if x["times"] >= 2]
        row("cau_hoi", f"{len(asked)} câu hỏi không nghe thấy host trả lời trong 90 giây",
            "Soạn sẵn câu trả lời cho câu bị hỏi lại: " + "; ".join(again) if again else
            "Nhờ người trợ live đọc câu hỏi cho host mỗi vài phút", "Đếm lại số câu hỏi bị bỏ qua ở buổi tới",
            {"unanswered": len(asked), "wait_s": 90, "top": top})
    quiet, heard = [d for s in ss for _, d in s.silences()], sum(s.heard_s for s in ss)
    if quiet and heard and sum(quiet) / heard >= 0.02:
        row("im_lang", f"{len(quiet)} lần im lặng từ {SILENT_S:.0f} giây, dài nhất {max(quiet):.0f} giây", TRY["im_lang", -1],
            "Đếm lại số lần im lặng ở buổi tới", {"times": len(quiet), "at_least_s": int(SILENT_S), "longest_s": round(max(quiet))})
    said = [a for s in ss for a in (replay(s, speech_moderator.Room(s.sid)) if s.warned is None else s.warned)
            if a.get("state") != "huy"]
    for g, k in collections.Counter(a["evidence"]["group"] for a in said).most_common(3):
        same = sorted((x for x in said if x["evidence"]["group"] == g), key=lambda x: x["evidence"].get("level", 1))
        a, points = same[0], same[0]["evidence"].get("points")
        by = collections.Counter(x["evidence"].get("level", 1) for x in same)
        how = ", ".join(f"{by[i]} {name.lower()}" for i, name in speech_moderator.LEVELS.items() if by[i])
        row("tu_cam", f"{k} lần nói câu dễ vi phạm ({how}): {a['title']}", a["suggest"] + (
            f". TikTok trừ tối đa {points} điểm mỗi nội dung cho lỗi này" if points else ""), "Đếm lại ở buổi tới",
            {"times": k, "group": g, "example": a["evidence"]["text"], "rule": a["evidence"]["rule"], "title": a["title"],
             "levels": {str(i): by[i] for i in sorted(by)}, "points": points})
    hours, asked_in = sum(s.heard_s for s in ss) / 3600, sum(invites(s) for s in ss)
    if hours >= 0.5 and asked_in < INVITES_PER_HOUR * hours:
        nums = {"times": asked_in, "hours": round(hours, 1), "aim_per_hour": INVITES_PER_HOUR}
        row("giu_khach", f"Trong {num(nums['hours'])} giờ, host mời khách theo dõi hoặc nhắn tin cho shop {asked_in} lần",
            "Mời khách bấm theo dõi và nhắn trong khung chat của TikTok Shop khoảng 15 phút một lần: giữ được khách mà không "
            "phải kéo ra ngoài", "Đếm lại số lần mời và số người theo dõi mới ở buổi tới", nums)
    for s in ss[-1:]:
        best = peaks(s)
        if best:
            row("doan_hay", f"{best['n']} đoạn ra nhiều comment chốt và hỏi mua nhất: " + "; ".join(
                f"{m['from']} ({m['comments']} comment trong phút sau)" for m in best["moments"])
                + f". Bình thường {num(best['usual_per_min'])} mỗi phút",
                "Cắt lại các đoạn này để đăng ở kênh riêng của shop, và nói lại cách này ở buổi tới",
                "So số comment chốt khi nói lại đúng cách này", best)
        items = [p for p in products(s) if p["minutes"] >= 2]
        total = sum(p["chot"] for p in items)
        if len(items) >= 3 and items[0]["chot"] >= 3:
            p = items[0]
            nums = {**p, "chot_total": total, "products": len(items), "from": tc(p["first_t"])}
            row("mon", f"Món ghim lúc {nums['from']} có nhiều comment chốt nhất: {p['chot']} trên {total} của {len(items)} món, "
                f"trong {num(p['minutes'])} phút ghim", "Cho món này thêm thời lượng hoặc bán lại cuối buổi",
                "So số comment chốt mỗi phút của món này ở buổi tới", nums)
        rep = repeated(s)
        if rep["sentences"] >= 50 and rep["pct"] >= 10:
            row("lap", f"{rep['pct']}% câu dài ({rep['repeated']} trên {rep['sentences']}) nói lại gần như y nguyên",
                "Đổi cách nói giữa các vòng bán", "Xem lại tỉ lệ này ở buổi tới", rep)
    back = returning(ss)
    if back and back["seen_before"]:                         # 0 may also mean that the salt was changed in between
        row("khach_quen", f"{back['seen_before']} trên {back['commenters']} người comment buổi này đã comment ở {back['earlier_sessions']} buổi trước "
            f"({back['pct']}%)", "Gọi tên khách quen khi thấy họ vào", "Theo dõi tỉ lệ này qua từng buổi", back)
    return {"sessions": [{"stream_id": s.sid, "hours": round(s.end / 3600, 2), "transcript_hours": round(s.heard_s / 3600, 2),
                          "comments": len(s.comments), "viewers_median": round(statistics.median(v for _, v in s.viewers)) if s.viewers else None}
                         for s in ss],
            "insights": rows, "tests": tests, "products": products(ss[-1])[:20]}


def tc(t: float) -> str:
    return f"{int(t) // 3600}:{int(t) // 60 % 60:02d}:{int(t) % 60:02d}"


def markdown(r: dict[str, Any]) -> str:
    out = ["# Điều nên thử ở buổi tới", "", "Buổi đã xem: " + ", ".join(
        f"{s['stream_id']} ({num(s['hours'])} giờ, có lời chép {num(s['transcript_hours'])} giờ)" for s in r["sessions"]), ""]
    for x in r["insights"]:
        out += [f"**{x['id']}. {x['title']}.** ({x['sure']})", f"- Nên thử: {x['suggest']}.", f"- Cách kiểm: {x['check']}."]
        if x["kind"] == "doan_hay":
            out += [f"- {m['from']}: “{m['said']}”" for m in x["numbers"]["moments"]]
        out += [""]
    if not r["insights"]:
        out += ["Chưa có điều gì vượt mức nhiễu của buổi này.", ""]
    kept = sum(t["kept"] for t in r["tests"])
    return "\n".join([*out, f"Đã thử {len(r['tests'])} quan hệ trước và sau, giữ {kept}. “Có kiểm định” nghĩa là đi cùng nhau hơn mức "
                      "tình cờ trong chính các buổi này, chưa phải nguyên nhân.", ""])


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", nargs="+", type=Path, help="recorded sessions of one shop")
    ap.add_argument("--stream-id", nargs="+", help="sessions of one shop in Postgres")
    ap.add_argument("--pg-dsn", default=common.POSTGRES_DSN)
    ap.add_argument("--out", type=Path, help="write insight.json and insight.md here")
    args = ap.parse_args()
    if args.folder:
        ss = [Session(d.name, from_folder(d)) for d in args.folder]
    elif args.stream_id:
        with common.get_pg_conn(args.pg_dsn) as conn:
            ss = [Session(sid, from_pg(conn, sid), warned_pg(conn, sid)) for sid in args.stream_id]
    else:
        ap.error("give --folder or --stream-id")
    r = report(ss)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "insight.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
        (args.out / "insight.md").write_text(markdown(r), encoding="utf-8")
    print(markdown(r))


if __name__ == "__main__":
    main()
