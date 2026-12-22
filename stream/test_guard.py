"""Kiểm cổng truy cập và giới hạn của bản MVP (stream/api/guard.py). Không cần Docker hay Postgres.

    python stream/test_guard.py        # cần fastapi và httpx: pip install fastapi httpx
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "api"))
import guard  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


def make() -> TestClient:
    app = FastAPI()
    guard.install(app)

    @app.get("/")
    def index() -> dict:
        return {"page": 1}

    @app.get("/api/rooms")
    def rooms() -> list:
        return []

    return TestClient(app, follow_redirects=False)


def test_open_when_no_code() -> None:
    os.environ.pop("LIVECLIP_ACCESS_CODE", None)
    c = make()
    assert c.get("/").status_code == 200
    assert c.get("/api/health").json() == {"ok": True, "gated": False}


def test_gate_blocks_and_login_opens() -> None:
    os.environ["LIVECLIP_ACCESS_CODE"] = "abc123"
    guard._fails.clear()
    c = make()
    assert c.get("/api/health").json()["gated"] is True          # health luôn mở
    assert c.get("/api/rooms").status_code == 401                # API: 401 JSON
    r = c.get("/")
    assert r.status_code == 303 and r.headers["location"].startswith("/login")
    assert c.get("/login").status_code == 200
    bad = c.post("/login", content="code=sai&next=/", headers={"content-type": "application/x-www-form-urlencoded"})
    assert bad.status_code == 401 and "chưa đúng" in bad.text
    ok = c.post("/login", content="code=abc123&next=/", headers={"content-type": "application/x-www-form-urlencoded"})
    assert ok.status_code == 303 and guard.COOKIE in ok.headers["set-cookie"] and "HttpOnly" in ok.headers["set-cookie"]
    c.cookies.set(guard.COOKIE, guard.token_for("abc123"))
    assert c.get("/api/rooms").status_code == 200 and c.get("/").status_code == 200
    c.cookies.set(guard.COOKIE, "forged")
    assert c.get("/api/rooms").status_code == 401


def test_login_lockout_and_open_redirect() -> None:
    os.environ["LIVECLIP_ACCESS_CODE"] = "abc123"
    os.environ["LIVECLIP_LOGIN_MAX_FAILS"] = "3"
    guard._fails.clear()
    c = make()
    h = {"content-type": "application/x-www-form-urlencoded"}
    for _ in range(3):
        assert c.post("/login", content="code=x&next=/", headers=h).status_code == 401
    assert c.post("/login", content="code=abc123&next=/", headers=h).status_code == 429  # khoá cả khi đúng mã
    assert guard.safe_next("//evil.com") == "/" and guard.safe_next("https://evil.com") == "/" and guard.safe_next("/x") == "/x"
    os.environ.pop("LIVECLIP_LOGIN_MAX_FAILS")


def test_limits() -> None:
    os.environ["LIVECLIP_MAX_ROOMS"] = "2"
    os.environ["LIVECLIP_MAX_MINUTES"] = "60"
    guard.check_new_room(1)
    try:
        guard.check_new_room(2)
        raise AssertionError("phải chặn phòng thứ 3")
    except ValueError as ex:
        assert "tối đa 2" in str(ex)
    assert guard.cap_minutes(30) == 30 and guard.cap_minutes(0) == 60 and guard.cap_minutes(999) == 60
    os.environ["LIVECLIP_MAX_UPLOAD_MB"] = "10"
    assert guard.limits()["max_upload_bytes"] == 10 * 1024 * 1024


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
