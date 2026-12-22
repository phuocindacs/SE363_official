"""Kiểm nhanh từ ngoài vào: trang, đăng nhập, danh sách phòng, snapshot, SSE, và (tuỳ chọn) chạy thử một phòng.

    python deploy/smoke_test.py --base http://127.0.0.1:8700 --code <mã truy cập>
    python deploy/smoke_test.py --base https://xxxx.trycloudflare.com --code <mã> --replay

Chạy được cả trên mock (stream/devtools/mock_api.py). Mã truy cập có thể đặt qua biến môi trường LIVECLIP_ACCESS_CODE
để khỏi gõ trên dòng lệnh. Không in mã ra.
"""
from __future__ import annotations

import argparse
import http.cookiejar
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

FAILS: list[str] = []


def check(ok: bool, name: str, detail: str = "") -> None:
    print(f"[{'OK' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


class Client:
    def __init__(self, base: str):
        self.base = base.rstrip("/")
        self.jar = http.cookiejar.CookieJar()
        self.op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.jar))

    def req(self, path: str, data: bytes | None = None, headers: dict | None = None, timeout: float = 15, method: str | None = None):
        r = urllib.request.Request(self.base + path, data=data, headers=headers or {}, method=method)
        try:
            return self.op.open(r, timeout=timeout)
        except urllib.error.HTTPError as ex:
            return ex

    def json(self, path: str, **kw):
        r = self.req(path, **kw)
        return r.status if hasattr(r, "status") else r.code, json.loads(r.read() or b"{}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8700")
    ap.add_argument("--code", default=os.environ.get("LIVECLIP_ACCESS_CODE", ""))
    ap.add_argument("--replay", action="store_true", help="mở một phòng từ video có sẵn và đợi tới khi có món đầu tiên")
    ap.add_argument("--replay-timeout", type=int, default=480)
    a = ap.parse_args()
    c = Client(a.base)

    st, health = c.json("/api/health")
    check(st == 200 and health.get("ok"), "health", f"gated={health.get('gated')}")
    gated = bool(health.get("gated"))
    if gated:
        st, _ = c.json("/api/rooms")
        check(st == 401, "API chặn khi chưa đăng nhập", f"HTTP {st}")
        if not a.code:
            check(False, "mã truy cập", "Server đòi mã: truyền --code hoặc đặt LIVECLIP_ACCESS_CODE")
            return 1
        bad = c.req("/login", data=urllib.parse.urlencode({"code": a.code + "x", "next": "/"}).encode(),
                    headers={"Content-Type": "application/x-www-form-urlencoded"})
        check(getattr(bad, "code", getattr(bad, "status", 0)) == 401, "mã sai bị từ chối")
        ok = c.req("/login", data=urllib.parse.urlencode({"code": a.code, "next": "/"}).encode(),
                   headers={"Content-Type": "application/x-www-form-urlencoded"})
        check(ok.status == 200 and any(k.name == "lc_auth" for k in c.jar), "đăng nhập bằng mã đúng")

    r = c.req("/")
    html = r.read().decode("utf-8", "replace")
    check(r.status == 200 and "LiveClip" in html and "/static/app.js" in html, "trang chủ")
    for asset in ("/static/app.js", "/static/style.css", "/static/vendor/hls.min.js"):
        rr = c.req(asset)
        check(rr.status == 200 and len(rr.read()) > 1000, asset)

    st, rooms = c.json("/api/rooms")
    check(st == 200 and isinstance(rooms, list), "danh sách phòng", f"{len(rooms)} phòng")
    if rooms:
        room = next((x for x in rooms if x.get("n_products")), rooms[0])
        sid = room["stream_id"]
        st, snap = c.json(f"/api/rooms/{urllib.parse.quote(sid)}/snapshot")
        need = {"session", "video", "sentences", "products", "comments", "stats", "health"}
        check(st == 200 and need <= set(snap), "snapshot đủ trường", sid)
        r = c.req(f"/api/rooms/{urllib.parse.quote(sid)}/stream", timeout=12)
        first = b""
        t0 = time.time()
        while time.time() - t0 < 10 and b"\n\n" not in first:
            first += r.read(256)
        check(b"event:" in first or b": ping" in first, "SSE có dữ liệu", f"{time.time() - t0:.1f}s")
        r.close()
        for p in snap.get("products", []):
            for cl in p.get("clips", []):
                if cl.get("url"):
                    rr = c.req(cl["url"], headers={"Range": "bytes=0-1023"})
                    check(rr.status in (200, 206), "clip tải được", cl["url"])
                    break
            else:
                continue
            break
    else:
        print("[INFO] Chưa có phòng nào, bỏ qua kiểm snapshot")

    if a.replay:
        st, vids = c.json("/api/manager/videos")
        if not vids:
            check(False, "video mẫu", "máy chủ chưa có video nào")
        else:
            v = next((x for x in vids if x.get("has_comments")), vids[0])
            st, job = c.json("/api/manager/local", data=json.dumps({"key": v["key"], "speed": 5, "with_events": True,
                             "start": 0, "end": 600}).encode(), headers={"Content-Type": "application/json"})
            check(st == 200, "mở phòng chạy thử", v["key"])
            if st == 200:
                t0, sid = time.time(), ""
                while time.time() - t0 < a.replay_timeout:
                    time.sleep(10)
                    _, jobs = c.json("/api/manager/jobs")
                    j = next((x for x in jobs if x["id"] == job["id"]), None)
                    sid = (j or {}).get("sid", "")
                    if j and j["status"] == "failed":
                        check(False, "phòng chạy thử", j.get("message", ""))
                        break
                    if sid:
                        _, snap = c.json(f"/api/rooms/{urllib.parse.quote(sid)}/snapshot")
                        if snap.get("products") and snap.get("sentences"):
                            check(True, "có câu và món đầu tiên", f"{len(snap['sentences'])} câu, {len(snap['products'])} món sau {int(time.time() - t0)}s")
                            break
                else:
                    check(False, "có món đầu tiên", f"quá {a.replay_timeout}s")
                if job.get("id"):
                    c.req(f"/api/manager/jobs/{job['id']}/stop", data=b"", method="POST")

    print(f"\n{'ĐẠT' if not FAILS else 'KHÔNG ĐẠT'}: {len(FAILS)} mục lỗi" + (": " + ", ".join(FAILS) if FAILS else ""))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
