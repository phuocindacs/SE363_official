"""v2 comment service (22/12): intent of every comment, and questions the host has not answered.

  1. Every comment gets a label from `intent.classify` -> `comment_labels` (no row when no rule is sure).
  2. Questions that ask the same thing within GROUP_S go in one group. Same thing = close character 3-grams (robust to
     chat spelling and missing marks) and no conflicting number: "mã 14" is not "mã 41".
  3. A group is answered when the host says something close to it after it was asked. No answer WAIT_S after the first
     comment -> alert `cau_hoi`. An answer that comes later turns the alert to `xong`.

Never uses the phase labels: KHAC mixes answering with small talk. Comments of the shop's own account (its greeting
bot) are labelled but never open a question.

    python stream/comment_intel.py            # Docker: service `comment_intel`, profile v2
"""
from __future__ import annotations

import bisect
import collections
import math
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
import alerts  # noqa: E402
import common  # noqa: E402
import intent  # noqa: E402
import v2_loop  # noqa: E402

SOURCE = "comment_intel@1"
TOPICS = [common.TOPIC_SESSIONS, common.TOPIC_COMMENTS, common.TOPIC_SENTENCES]
WAIT_S = 90.0        # the host has this long to answer
GROUP_S = 120.0      # a question joins a group whose last comment is at most this old
LATE_S = 300.0       # an answer this long after the alert still closes it
HOST_QUIET_S = 180.0  # no sentence for this long: ASR is off or behind, so "not answered" cannot be claimed
SAME = 0.5           # cosine of two questions that ask the same thing
ANSWERED = 0.5       # share of the question's weight found in what the host said (chosen with v2_check.py answers)
BOT_GREETINGS = 5    # an account with this many "@Name chào ..." is the shop itself

# words that carry no subject: kept out of the comparison
STOP = set(intent.strip_marks(" ".join(intent.CALLS)).split()) | set(
    "khong chua gi nao sao dau may bao nhieu the co duoc la thi ma cho con hay va cai muon hoi xin oi roi loai dung mua ban "
    "k nay do kia ay len ghim xem di giup gium minh nha cua tu van lam nhu khi ben ve voi de trong tren".split())
_NUM = re.compile(r"\d+(?:[.,]\d+)?")


def subject(text: str) -> list[str]:
    """Words that say what a text is about, without marks."""
    return [w for w in (intent.strip_marks(x) for x in intent.words(text)) if w not in STOP]


def grams(ws: list[str]) -> collections.Counter:
    """Character 3-grams inside each word; short words and numbers count whole."""
    c: collections.Counter = collections.Counter()
    for w in ws:
        if len(w) <= 3 or w[0].isdigit():
            c[f"={w}"] += 1
        else:
            p = f" {w} "
            c.update(p[i:i + 3] for i in range(len(p) - 2))
    return c


def numbers(ws: list[str]) -> set[str]:
    return {n for w in ws for n in _NUM.findall(w)}


class Weights:
    """idf of the n-grams, learnt from what this room has said so far."""

    def __init__(self) -> None:
        self.n = 0
        self.df: collections.Counter = collections.Counter()

    def learn(self, g: collections.Counter) -> None:
        self.n += 1
        self.df.update(g.keys())

    def __call__(self, g: str) -> float:
        return math.log((self.n + 1) / (self.df[g] + 0.5)) + 1.0

    def cosine(self, a: collections.Counter, b: collections.Counter) -> float:
        dot = sum(a[g] * b[g] * self(g) ** 2 for g in a.keys() & b.keys())
        na, nb = (math.sqrt(sum((n * self(g)) ** 2 for g, n in x.items())) for x in (a, b))
        return dot / (na * nb) if na and nb else 0.0

    def found(self, q: collections.Counter, said: set[str]) -> float:
        """Share of the question's weight that appears in `said`."""
        total = sum(self(g) for g in q)
        return sum(self(g) for g in q if g in said) / total if total else 0.0


class Group:
    """Comments that ask the same thing. `key` is the first comment, so a restart rebuilds the same alert_id."""

    def __init__(self, seq: int, t: float, label: str, text: str, ws: list[str], g: collections.Counter):
        self.seq, self.t, self.last_t, self.label, self.text = seq, t, t, label, text
        self.grams, self.numbers = g, numbers(ws)
        self.seqs: list[int] = []
        self.users: set[str] = set()
        self.answer: tuple[float, str] | None = None   # end of the host sentence, its text
        self.sent: tuple | None = None                 # what the last alert said


class Room(v2_loop.RoomClock):
    def __init__(self, stream_id: str):
        super().__init__(stream_id)
        self.seen: set[tuple[str, int]] = set()
        self.labels: dict[int, str] = {}      # not written yet
        self.groups: list[Group] = []
        self.host: list[tuple[float, float, str, set[str]]] = []  # end, start, text, n-grams of the last minutes
        self.greeted: collections.Counter = collections.Counter()
        self.weights = Weights()

    def add(self, topic: str, msg: dict[str, Any], recv: float) -> None:
        t = self.tick(topic, msg, recv)
        seq = int(msg.get("seq") or 0)
        if t is None or (topic, seq) in self.seen:
            return
        self.seen.add((topic, seq))
        text = str(msg.get("text") or "")
        if topic == common.TOPIC_SENTENCES:
            self.add_sentence(float(msg.get("start") or t), float(msg.get("end") or t), text)
        elif topic == common.TOPIC_COMMENTS:
            self.add_comment(seq, t, text, str(msg.get("user_hash") or f"#{seq}"))

    def add_comment(self, seq: int, t: float, text: str, user: str) -> None:
        label = intent.classify(text)
        if label is None:
            return
        self.labels[seq] = label
        if label == "chao" and text.lstrip().startswith("@"):
            self.greeted[user] += 1
        if label not in intent.QUESTIONS or self.greeted[user] >= BOT_GREETINGS:
            return
        ws = subject(text)
        if not ws:
            return                            # "có không ạ?": nothing to look for in what the host says
        g = grams(ws)
        self.weights.learn(g)
        nums = numbers(ws)
        best, score = None, SAME
        for q in self.groups:
            if t - q.last_t <= GROUP_S and not (nums and q.numbers and nums != q.numbers):
                s = self.weights.cosine(g, q.grams)
                if s >= score:
                    best, score = q, s
        if best is None:
            best = Group(seq, t, label, text, ws, g)
            self.groups.append(best)
            for i in range(len(self.host)):   # comments and sentences come from two topics, in any order
                self.check(best, i)
        best.seqs.append(seq)
        best.users.add(user)
        best.last_t = max(best.last_t, t)

    def add_sentence(self, start: float, end: float, text: str) -> None:
        g = grams(subject(text))
        self.weights.learn(g)
        item = (end, start, text, set(g))
        i = bisect.bisect(self.host, end, key=lambda h: h[0])
        self.host.insert(i, item)
        for q in self.groups:
            self.check(q, i)
        while self.host and self.host[0][0] < self.max_t - WAIT_S - LATE_S:
            self.host.pop(0)

    def check(self, q: Group, i: int) -> None:
        """Is sentence i, read with the one before it, an answer to q? The host often splits one over two sentences."""
        end, _, text, said = self.host[i]
        if q.answer is not None or not q.t < end <= q.t + WAIT_S + LATE_S:
            return
        if i and self.host[i - 1][0] > q.t:
            said = said | self.host[i - 1][3]
        if self.weights.found(q.grams, said) >= ANSWERED:
            q.answer = (end, text)

    def due(self, now: float) -> list[dict[str, Any]]:
        """Alerts that are new or changed."""
        t_now, out, keep = self.now_t(now), [], []
        heard = self.host[-1][0] if self.host else None
        for q in self.groups:
            deadline = q.t + WAIT_S
            if t_now < deadline:
                keep.append(q)
                continue
            if q.answer is not None and q.answer[0] <= deadline:
                continue                      # answered in time: nothing to say
            if q.sent is None:
                if t_now - deadline > v2_loop.STALE_S * max(self.speed, 1.0) or heard is None \
                        or heard < deadline - HOST_QUIET_S:
                    continue                  # too old after a restart, or we could not hear the host
            state = "xong" if q.answer is not None else "xac_nhan"
            said = (state, len(q.users))
            if said != q.sent:
                out.append(self.alert(q, state, now))
                q.sent = said
            if state != "xong" and t_now < deadline + LATE_S:
                keep.append(q)
        self.groups = keep
        return out

    def alert(self, q: Group, state: str, now: float) -> dict[str, Any]:
        n = len(q.users)
        short = q.text.strip() if len(q.text.strip()) <= 80 else q.text.strip()[:79] + "…"
        evidence = {"text": q.text.strip(), "n_users": n, "seqs": q.seqs, "label": q.label}
        if q.answer is not None:
            evidence["answer"], evidence["answer_t"] = q.answer[1], q.answer[0]
        return alerts.make_alert(
            self.stream_id, "cau_hoi", str(q.seq), q.t, f"{n} người hỏi chưa được trả lời: “{short}”" if n > 1
            else f"Chưa trả lời: “{short}”", SOURCE, state=state, severity=3 if n >= 4 else 2 if n >= 2 else 1,
            t_end=q.answer[0] if q.answer else None, evidence=evidence, ts_wall=self.wall_of(q.t + WAIT_S, now))


LABEL_UPSERT = (
    "INSERT INTO comment_labels (stream_id, seq, label, score, model) VALUES (%s, %s, %s, NULL, %s) "
    "ON CONFLICT (stream_id, seq) DO UPDATE SET label = EXCLUDED.label, score = EXCLUDED.score, model = EXCLUDED.model, "
    "updated_at = NOW() WHERE (comment_labels.label, comment_labels.model) IS DISTINCT FROM (EXCLUDED.label, EXCLUDED.model)"
)


class Service:
    def __init__(self, producer=None) -> None:
        self.rooms = v2_loop.Rooms(Room)
        self.out = v2_loop.AlertOut(producer)

    def flush(self, conn, now: float) -> str:
        rooms = self.rooms.active(now)
        rows = [(r.stream_id, seq, label, intent.MODEL) for r in rooms for seq, label in r.labels.items()]
        if rows:
            with conn.cursor() as cur:
                cur.executemany(LABEL_UPSERT, rows)
        for r in rooms:
            r.labels = {}
            for a in r.due(now):
                self.out.put(a)
        n = self.out.flush(conn)
        return f"{len(rows)} labels, {n} alerts" if rows or n else ""


def main() -> None:
    args = v2_loop.cli(__doc__).parse_args()
    svc = Service(v2_loop.alert_producer(args.bootstrap))
    v2_loop.run("comment_intel", TOPICS, svc.rooms.add, svc.flush, args.bootstrap, args.pg_dsn, args.lookback_hours, 1.0)


if __name__ == "__main__":
    main()
