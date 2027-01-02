"""Tests for the switches chosen room by room on the "Mở phòng" form (2/1, `stream/features.py`): what the form may ask for,
the way the choice travels (form -> API -> room script -> live.sessions -> J1 -> sessions.features -> J3), and two rooms at the
same time, one with the steps on and one with them off.

Made-up rooms, LLM answers written in advance: 0 API calls, no Kafka, no Postgres.

    python stream/test_cong_tac.py      # last line must be OK
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.pop("LIVECLIP_START_LAUNCHER", None)
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "stream"), str(ROOT / "stream" / "jobs"), str(ROOT / "stream" / "api"), str(ROOT / "collect")]
import common  # noqa: E402
import features as F  # noqa: E402
import j1_phase  # noqa: E402
import j3_product  # noqa: E402
import llm_gate  # noqa: E402
import manager  # noqa: E402
import server  # noqa: E402
import test_khai_mon as K  # noqa: E402  (the made-up room and its written answers)

common.ensure_repo_paths()
import danh_muc  # noqa: E402

check = K.check
LISTS = {"shopthu": 2, "shop.khac": 5}
ENV = ("LIVECLIP_WEB_FEATURES", "LIVECLIP_CATALOG", "LIVECLIP_ITEMIZE")


@contextlib.contextmanager
def env(**kw):
    old = {k: os.environ.pop(k, None) for k in ENV}
    os.environ.update(kw)
    try:
        yield
    finally:
        for k, v in old.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v


def refused(fn, *words) -> None:
    try:
        fn()
    except ValueError as ex:
        check(all(w in str(ex) for w in words), ex)
        return
    raise AssertionError(f"should be refused: {words}")


def test_choose() -> None:
    with env():
        check(F.shown() == [] and not F.on("catalog") and not F.on("itemize"), "nothing shown, nothing on by default")
        check(F.choose(None) is None and F.choose({}) is None and F.choose({"catalog": False}) is None, "nothing to store")
        refused(lambda: F.choose({"catalog": True}, "shopthu", "", LISTS), "không mở tính năng")
        check(F.on("itemize", {"itemize": True}) and not F.on("catalog", {"itemize": True}), "the room decides")
    with env(LIVECLIP_CATALOG="1", LIVECLIP_ITEMIZE="1"):
        check(F.on("catalog") and F.on("catalog", None) and F.on("catalog", {}), "a room that says nothing follows docker/.env")
        check(not F.on("catalog", {"catalog": False}) and F.on("itemize", {"catalog": False}), "off on the form wins over .env")
    with env(LIVECLIP_WEB_FEATURES=" Itemize , catalog,la_lung"):
        check(F.shown() == ["catalog", "itemize"], "known names only, fixed order")
        ok = {"catalog": True, "shop_list": "shopthu"}
        check(F.choose({"catalog": True}, "", "ShopThu", LISTS) == ok == F.choose({"catalog": True}, "@shopthu", "", LISTS),
              "the room's own list, or the one picked")
        check(F.choose({"catalog": False, "itemize": False}, "shopthu", "", {}) == {"catalog": False, "itemize": False},
              "both off is stored as off, no list needed")
        check(F.choose({"itemize": True}) == {"itemize": True}, "what was not asked is not stored")
        refused(lambda: F.choose({"catalog": True}, "", "kenhmoi", LISTS), "@kenhmoi", "chưa có danh mục")
        refused(lambda: F.choose({"catalog": True}, "", "", LISTS), "Chọn danh mục")
        refused(lambda: F.choose({"la_lung": True}, "", "", LISTS), "la_lung")
    with env(LIVECLIP_WEB_FEATURES="itemize"):
        refused(lambda: F.choose({"catalog": True, "itemize": True}, "shopthu", "", LISTS), "danh mục")
    print("  [PASS] only the switches named in LIVECLIP_WEB_FEATURES, only with a product list; else docker/.env decides")


def j1_rows(*events) -> list[tuple[str, tuple]]:
    conn = K.FakeConn()
    common._SCHEMA_DONE.clear()
    old = common.get_pg_conn_retry
    common.get_pg_conn_retry = lambda *_a, **_k: contextlib.nullcontext(conn)
    try:
        j1_phase.upsert_postgres([], list(events), [], "")
    finally:
        common.get_pg_conn_retry = old
    return conn.log


def test_j1() -> None:
    start = {"stream_id": "r1", "event": "start", "shop": "s", "channel": "c", "source": "live", "speed": 1.0, "video_t0_wall": 5}
    chosen = {"catalog": True, "shop_list": "shopthu", "itemize": False}
    for ev, want in ((dict(start, features=chosen), chosen), (start, None)):
        log = j1_rows(ev)
        ins = [i for i, (q, _) in enumerate(log) if q.startswith("INSERT INTO sessions")]
        add = [i for i, (q, _) in enumerate(log) if "ADD COLUMN IF NOT EXISTS features" in q]
        check(len(ins) == 1 and add and add[0] < ins[0], "an old database gets the column before the row is written")
        sql, args = log[ins[0]]
        check(sql.count("%s") == len(args) and "features=EXCLUDED.features" in sql, sql)
        check(args[:5] == ("r1", "s", "c", "live", 1.0) and args[6:] == (5.0, 5.0), args)
        check((json.loads(args[5]) if args[5] else None) == want, args[5])
    ended = [q for q, _ in j1_rows({"stream_id": "r1", "event": "end", "t": 10, "speed": 1.0}) if "sessions" in q
             and "ALTER" not in q]
    check(ended and not any("features" in q for q in ended), "the end of a room does not touch its choice")
    schema = (ROOT / "stream" / "sql" / "schema.sql").read_text(encoding="utf-8")
    table = schema.split("CREATE TABLE IF NOT EXISTS sessions", 1)[1].split(");", 1)[0]
    check("features        JSONB" in table, "a new database has the column")
    print("  [PASS] J1 stores the choice of the start event; no choice = NULL; the end event leaves it alone")


def gate_for(bodies: list):
    """Answers by question: itemize, catalog (line 1 = the product), card, clips."""
    def call(_a, _k, body):
        bodies.append(body)
        m = body["messages"]
        system = m[0]["content"] if m[0]["role"] == "system" else ""
        content = (K.ITEMIZE_ANSWER if system == K.khai_mon.SYSTEM
                   else '{"rieng": "mũ tháo rời", "ma_dm": 1, "name_dm": "Áo khoác dù có mũ"}' if system == danh_muc.PICK
                   else K.CARD_ANSWER if "Lời host khi bán món này" in m[-1]["content"] else "{}")
        return {"choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
    return llm_gate.LLMGate(call_fn=call, key_fn=lambda _a: "dummy", fallbacks={})


class Conn(K.FakeConn):
    """One connection of J3: the session row of its room, and the product lists of every channel."""
    asked_lists: list[str]

    def __init__(self, room):
        super().__init__({"FROM sessions": [("shopthu", room)], "FROM products": [("m02", K.NAMES["m02"], "closed")],
                          "FROM sentences": [(u["utt_id"], u["start"], u["end"], t, None, lab)
                                             for u, t, lab in zip(K.UTTS, K.TEXTS, K.LABELS)],
                          "FROM shop_products": [("11", "Áo khoác dù có mũ tháo rời", "", 259000, None)], "FROM raw_events": []})

    def lists(self) -> list[str]:
        return [args[0] for q, args in self.log if "FROM shop_products" in q]


def product(room, sid=K.SID, barrier=None):
    """What J3 does for one closed product of a room that was opened with `room`."""
    conn, bodies = Conn(room), []
    gate = gate_for(bodies)
    ctx = j3_product.load_session_ctx_pg(conn, sid)
    if barrier:
        barrier.wait(timeout=30)
    ev = {"stream_id": sid, "event": "close", "product": "m02", "version": 1, "name": K.NAMES["m02"],
          "segments": [["s0005", "s0012"]]}
    res = j3_product.process_product_event(ev, ctx, gate=gate, card_cfg=K.CARD_CFG, clip_cfg=K.CLIP_CFG,
                                           itemize_cfg=K.ITEMIZE_CFG)
    return SimpleNamespace(res=res, lists=conn.lists(), bodies=bodies, jobs=[r["job"] for r in gate.records])


def same_question(a, b) -> bool:
    """The same requests, apart from the two optional ones."""
    def plain(x):
        return sorted(json.dumps(y, ensure_ascii=False, sort_keys=True) for y in x.bodies
                      if y["messages"][0]["content"] not in (danh_muc.PICK, danh_muc.SUGGEST, K.khai_mon.SYSTEM))
    return plain(a) == plain(b) and bool(plain(a))


def test_two_rooms() -> None:
    both, none = {"catalog": True, "shop_list": "shop.khac", "itemize": True}, {"catalog": False, "itemize": False}
    for on_env in ("0", "1"):  # what docker/.env says must not matter once the rooms have chosen
        with env(LIVECLIP_CATALOG=on_env, LIVECLIP_ITEMIZE=on_env):
            rooms, out, gate = [both, none] * 4, {}, threading.Barrier(8)

            def work(i, room):
                out[i] = product(room, f"tt_shopthu_20270102_090{i}", gate)
            th = [threading.Thread(target=work, args=(i, r)) for i, r in enumerate(rooms)]
            [t.start() for t in th]
            [t.join(60) for t in th]
            check(len(out) == 8, f"{len(out)}/8 rooms done")
            for i, r in out.items():
                n = (r.jobs.count("catalog"), r.jobs.count("itemize"), r.lists)
                check(n == ((1, 1, ["shop.khac"]) if rooms[i] is both else (0, 0, [])), (i, on_env, n))
                check(bool(r.res["items"]) == (rooms[i] is both), (i, r.res["items"]))
                check((r.res["card"]["name"] == "Áo khoác dù có mũ") == (rooms[i] is both), (i, r.res["card"]["name"]))
            check(same_question(out[0], out[1]) and out[0].res["clips"] == out[1].res["clips"] != [],
                  "the card question, the clip questions and the clips do not depend on the switches")
    print("  [PASS] 8 products at once, rooms on and off side by side: each room gets its own steps, whatever docker/.env says")


def test_rooms_that_say_nothing() -> None:
    with env():
        off = product(None)
        check("catalog" not in off.jobs and "itemize" not in off.jobs and off.lists == [], off.jobs)
        check(same_question(off, product({"catalog": False, "itemize": False})), "off on the form = the room as before")
        one = product({"itemize": True})
        check("itemize" in one.jobs and "catalog" not in one.jobs, one.jobs)
    with env(LIVECLIP_CATALOG="1", LIVECLIP_ITEMIZE="1"):
        old = product(None)
        check(old.lists == ["shopthu"] and {"catalog", "itemize"} <= set(old.jobs), "follows docker/.env, list of its channel")
        half = product({"itemize": False})
        check("catalog" in half.jobs and "itemize" not in half.jobs, half.jobs)
    print("  [PASS] a room without a choice follows docker/.env, with its own channel's list")


def test_manager() -> None:
    cmds, keep = [], (manager.spawn, manager.ensure_launcher, manager.write_room, manager.VIDEO_DIRS, manager.UPLOADS,
                      manager.LOGS, manager.gdrive.download, manager.subprocess)
    manager.spawn, manager.ensure_launcher = (lambda _j, cmd: cmds.append(cmd)), (lambda: None)
    manager.write_room = lambda *_a: None
    feats = {"catalog": True, "shop_list": "shopthu", "itemize": False}
    import tempfile
    try:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "tt_shopthu_20270101_0900").mkdir()
            (Path(tmp) / "tt_shopthu_20270101_0900" / "video.mp4").write_bytes(b"x")
            manager.VIDEO_DIRS = {"raw": Path(tmp)}
            check([v["channel"] for v in manager.local_videos()] == ["shopthu"], "the form knows the channel of a recorded video")
            for f in (feats, None):
                manager.start_live(f"@thu_{bool(f)}", 30, feats=f)
                manager.start_local("raw/tt_shopthu_20270101_0900", 5, False, feats=f)
                manager.start_file(Path("v.mp4"), "up_x", 1, None, feats=f)
            # a link is downloaded in the background first, then opens its room
            def fetch(cmd, **_k):
                Path(cmd[-1]).write_bytes(b"x")
                return SimpleNamespace(returncode=0)
            manager.UPLOADS = manager.LOGS = Path(tmp)
            manager.subprocess = SimpleNamespace(run=fetch, STDOUT=None)
            manager.gdrive.download = lambda _id, out, _p: out.parent.mkdir(parents=True) or out.write_bytes(b"x")
            for f, link in ((feats, "https://x.vn/a.mp4"), (feats, "https://drive.google.com/file/d/1AbCdEfGhIjKlMnOpQrStUv/view")):
                n = len(cmds)
                manager.start_url(link, 1, f)
                for _ in range(200):
                    if len(cmds) > n:
                        break
                    time.sleep(0.05)
    finally:
        (manager.spawn, manager.ensure_launcher, manager.write_room, manager.VIDEO_DIRS, manager.UPLOADS,
         manager.LOGS, manager.gdrive.download, manager.subprocess) = keep
    check(len(cmds) == 8, f"{len(cmds)}/8 rooms opened")
    check([json.loads(c[c.index("--features") + 1]) for c in cmds[:3] + cmds[6:]] == [feats] * 5, "passed on to the room script")
    check(not any("--features" in c for c in cmds[3:6]), "no choice: the command line is the same as before")
    names = {"tt_cerave.vietnam_official_20261128_2251": "cerave.vietnam_official", "tt_a_b_20261128_2251_p2": "a_b",
             "up_buoi_toi_20270102_0100": "", "drive_1AbC__x": "", "prettyskin_0922": ""}
    check({n: manager.video_channel(n) for n in names} == names, "an uploaded video belongs to no channel")
    print("  [PASS] the choice goes with the command of every way to open a room: live, recorded, upload, link, Drive")


def test_room_scripts() -> None:
    import collect_live
    import file_room
    feats = {"catalog": True, "shop_list": "shopthu"}
    # a live room, and the part opened after ffmpeg stops: both carry the choice
    sent = []

    class Seg:
        t0 = 1.0

        def __init__(self, *_a, **_k): pass
        async def start(self): pass
    keep = collect_live.Segment, collect_live.pick_stream_url
    collect_live.Segment, collect_live.pick_stream_url = Seg, lambda *_a: ("http://x", "hd")
    try:
        for f in (feats, None):
            me = SimpleNamespace(part=0, base_id="tt_a_20270102_0900", ffmpeg="", channel={}, unique_id="a", quality_used="",
                                 args=argparse.Namespace(quality="hd", out="x", max_hours=1, features=f),
                                 kafka=SimpleNamespace(emit=lambda _t, sid, _s, body: sent.append((sid, body))))
            for _ in range(2):
                asyncio.run(collect_live.LiveSession.new_segment(me, {}))
    finally:
        collect_live.Segment, collect_live.pick_stream_url = keep
    check([s for s, _ in sent[:2]] == ["tt_a_20270102_0900", "tt_a_20270102_0900_p2"], sent)
    check([b.get("features") for _, b in sent] == [feats, feats, None, None] and "features" not in sent[2][1], sent)

    # a video room, run to the end with no Kafka and no ASR
    import thu_gipformer
    out, keep = [], (file_room.replay.make_kafka_sender, file_room.asr_worker.run_worker, thu_gipformer.recognizer, sys.argv)
    file_room.replay.make_kafka_sender = lambda _b: ((lambda topic, _k, msg: out.append((topic, msg))), lambda: None)
    file_room.asr_worker.run_worker = lambda *_a, **_k: []
    thu_gipformer.recognizer = lambda *_a: None
    try:
        for extra in (["--features", json.dumps(feats)], []):
            sys.argv = ["file_room.py", "--video", "v.mp4", "--stream-id", "up_x_20270102_0900", *extra]
            file_room.main()
    finally:
        (file_room.replay.make_kafka_sender, file_room.asr_worker.run_worker, thu_gipformer.recognizer, sys.argv) = keep
    starts = [m for t, m in out if t == common.TOPIC_SESSIONS and m["event"] == "start"]
    check(len(starts) == 2 and starts[0]["features"] == feats and "features" not in starts[1], starts)
    print("  [PASS] live rooms (and their second part) and video rooms send the choice in the start event")


def test_api() -> None:
    from fastapi.testclient import TestClient
    got, keep = [], {n: getattr(manager, n) for n in ("start_live", "start_local", "start_url", "start_file", "UPLOADS")}
    lists, slot = server._shop_lists, server._room_slot
    job = SimpleNamespace(to_dict=lambda: {"id": "j"})
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        try:
            manager.start_live = lambda *a, **_k: got.append(a[-1]) or job
            manager.start_local = lambda *a, **_k: got.append(a[-1]) or job
            manager.start_url = lambda *a, **_k: got.append(a[-1]) or job
            manager.start_file = lambda *_a, **k: got.append(k["feats"]) or job
            manager.UPLOADS = Path(tmp)
            server._shop_lists, server._room_slot = (lambda: dict(LISTS)), (lambda: None)
            c = TestClient(server.app)

            def post(path, **body):
                got.clear()
                r = c.post(f"/api/manager/{path}", json=body)
                return got[0] if r.status_code == 200 else (r.status_code, r.json()["detail"])

            def upload(query=""):
                got.clear()
                r = c.put(f"/api/manager/upload?name=a.mp4{query}", content=b"0" * 2000)
                return got[0] if r.status_code == 200 else (r.status_code, r.json()["detail"])
            with env():
                check(c.get("/api/features").json() == {"features": [], "lists": []}, "no switch on the page by default")
                check(post("live", link="@shopthu") is None and upload() is None, "an old page opens rooms as before")
                check(post("live", link="@shopthu", features={"catalog": True})[0] == 400, "hidden switches are refused here too")
                check(upload("&feats=catalog&shop_list=shopthu")[0] == 400 and not got, "also for an upload, before it is saved")
            with env(LIVECLIP_WEB_FEATURES="catalog,itemize", LIVECLIP_ITEMIZE="1"):
                d = c.get("/api/features").json()
                check([(x["id"], x["on"]) for x in d["features"]] == [("catalog", False), ("itemize", True)], d)
                check(all(x["name"] and x["about"] and "USD" in x["cost"] for x in d["features"]), "name, one line, cost")
                check(d["lists"] == [{"channel": "shopthu", "n": 2}, {"channel": "shop.khac", "n": 5}], d["lists"])
                on = {"catalog": True, "itemize": False}
                want = {**on, "shop_list": "shopthu"}
                check(post("live", link="https://www.tiktok.com/@shopthu/live", features=on) == want, got)
                check(post("local", key="raw/tt_shopthu_20270101_0900", features=on) == want, got)
                check(post("url", url="https://x/v.mp4", features=on, shop_list="shopthu") == want, got)
                check(upload("&feats=catalog&shop_list=shopthu") == want, got)
                check(upload("&feats=-") == {"catalog": False, "itemize": False}, got)
                bad = post("live", link="@kenhmoi", features=on)
                check(bad[0] == 400 and "@kenhmoi chưa có danh mục" in bad[1], bad)
                check(post("url", url="https://x/v.mp4", features=on)[0] == 400, "a video of no channel needs a list picked")
        finally:
            for n, v in keep.items():
                setattr(manager, n, v)
            server._shop_lists, server._room_slot = lists, slot
    print("  [PASS] the API shows only the declared switches and checks the choice again, for live, video, link and upload")


def test_settings_and_page() -> None:
    compose = (ROOT / "docker" / "compose.yml").read_text(encoding="utf-8")
    api = compose.split("container_name: liveclip-api", 1)[1].split("\n  airflow:", 1)[0]
    check(all(f"{k}: ${{{k}:-{d}}}" in api for k, d in zip(ENV, ("", "0", "0"))), "the api container gets the three settings")
    example = (ROOT / "docker" / ".env.example").read_text(encoding="utf-8")
    check("\nLIVECLIP_WEB_FEATURES=\n" in example.replace("\r\n", "\n"), "off in .env.example")
    page = (ROOT / "stream" / "web" / "index.html").read_text(encoding="utf-8")
    forms = page.split('class="op-pane"')[1:]
    check(len(forms) == 3 and all(f.count('<fieldset class="extras" hidden>') == 1 for f in forms), "one hidden block per form")
    js = (ROOT / "stream" / "web" / "app.js").read_text(encoding="utf-8")
    check(js.count("...extrasOf(f)") == 3 and "extrasOf(f), ids" in js, "all four ways to open a room send the choice")
    print("  [PASS] compose, .env.example and the page")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    test_choose()
    test_j1()
    test_two_rooms()
    test_rooms_that_say_nothing()
    test_manager()
    test_room_scripts()
    test_api()
    test_settings_and_page()
    print("OK")
