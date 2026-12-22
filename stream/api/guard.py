"""Cổng truy cập và giới hạn cho bản MVP mở ra Internet (qua Cloudflare Tunnel).

Server gốc chạy cho một máy demo: ai mở được trang là bấm được "Mở phòng", tức là tốn tiền LLM và chạy tiến trình
trên máy. Khi đưa link cho thầy cô, cần ba thứ:

1. Mã truy cập chung (`LIVECLIP_ACCESS_CODE`). Đặt thì mọi trang và API đòi cookie đăng nhập; không đặt thì mở
   (chạy local). Cookie là HMAC của mã, không lưu mã. Sai quá `LIVECLIP_LOGIN_MAX_FAILS` lần trong 10 phút thì khoá IP.
2. Giới hạn tải: số phòng chạy cùng lúc, số phút tối đa mỗi phòng, dung lượng upload.
3. `/api/health` không cần đăng nhập, cho Cloudflare và script kiểm tra.

Biến môi trường (đều tuỳ chọn):
    LIVECLIP_ACCESS_CODE        mã truy cập chung; trống = không khoá
    LIVECLIP_MAX_ROOMS          số phòng chạy cùng lúc (mặc định 2)
    LIVECLIP_MAX_MINUTES        trần số phút theo dõi một phòng live (mặc định 60)
    LIVECLIP_MAX_UPLOAD_MB      trần dung lượng video tải lên (mặc định 1024)
    LIVECLIP_LOGIN_MAX_FAILS    số lần nhập sai cho phép (mặc định 8)
"""
from __future__ import annotations

import hashlib
import hmac
import os
import time
from collections import defaultdict, deque
from html import escape

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

COOKIE = "lc_auth"
COOKIE_MAX_AGE = 7 * 24 * 3600
OPEN_PREFIXES = ("/static/", "/api/health", "/login", "/favicon")
FAIL_WINDOW_S = 600.0


def access_code() -> str:
    return os.environ.get("LIVECLIP_ACCESS_CODE", "").strip()


def token_for(code: str) -> str:
    return hmac.new(code.encode("utf-8"), b"liveclip-v1", hashlib.sha256).hexdigest()


def is_authed(request: Request) -> bool:
    code = access_code()
    if not code:
        return True
    want = token_for(code)
    got = request.cookies.get(COOKIE, "") or request.headers.get("x-access-token", "")
    return hmac.compare_digest(got, want)


def limits() -> dict:
    def num(name: str, default: float) -> float:
        try:
            return float(os.environ.get(name, default))
        except ValueError:
            return default
    return {"max_rooms": int(num("LIVECLIP_MAX_ROOMS", 2)), "max_minutes": num("LIVECLIP_MAX_MINUTES", 60),
            "max_upload_bytes": int(num("LIVECLIP_MAX_UPLOAD_MB", 1024) * 1024 * 1024)}


def check_new_room(running_jobs: int) -> None:
    """Gọi trước khi mở phòng mới; ValueError có câu tiếng Việt cho người dùng."""
    lim = limits()
    if running_jobs >= lim["max_rooms"]:
        raise ValueError(f"Đang chạy {running_jobs} phòng, bản dùng thử cho tối đa {lim['max_rooms']} phòng cùng lúc. "
                         "Dừng một phòng ở danh sách bên dưới rồi mở lại.")


def cap_minutes(minutes: float) -> float:
    """0 (đến khi live tắt) và mọi giá trị vượt trần đều về trần: không cho phòng chạy vô hạn khi tốn tiền."""
    cap = limits()["max_minutes"]
    if minutes <= 0 or minutes > cap:
        return cap
    return minutes


_fails: dict[str, deque] = defaultdict(deque)


def client_ip(request: Request) -> str:
    return request.headers.get("cf-connecting-ip") or (request.client.host if request.client else "?")


def _blocked(ip: str, now: float) -> bool:
    q = _fails[ip]
    while q and now - q[0] > FAIL_WINDOW_S:
        q.popleft()
    try:
        cap = int(os.environ.get("LIVECLIP_LOGIN_MAX_FAILS", "8"))
    except ValueError:
        cap = 8
    return len(q) >= cap


LOGIN_HTML = """<!doctype html><html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>LiveClip - Đăng nhập</title>
<style>
:root{color-scheme:light dark;--bg:#fff;--ink:#0f0f0f;--ink2:#606060;--line:#d9d9d9;--red:#e50914}
@media (prefers-color-scheme:dark){:root{--bg:#0f0f0f;--ink:#f1f1f1;--ink2:#aaa;--line:#303030}}
*{box-sizing:border-box}body{margin:0;min-height:100vh;display:grid;place-items:center;background:var(--bg);color:var(--ink);
font:15px/1.5 "Be Vietnam Pro",system-ui,-apple-system,"Segoe UI",sans-serif}
main{width:min(380px,calc(100vw - 32px));border:1px solid var(--line);border-radius:16px;padding:32px 28px}
.logo{display:flex;align-items:center;gap:8px;font-weight:800;font-size:22px;letter-spacing:-.02em;margin-bottom:6px}
.logo i{width:28px;height:28px;border-radius:8px;background:linear-gradient(135deg,#0f9d8a,#1a73e8);position:relative;flex:none}
.logo i::before{content:"";position:absolute;inset:6px;background:linear-gradient(#fff,#fff) 0 55%/3px 40% no-repeat,linear-gradient(#fff,#fff) 50% 50%/3px 100% no-repeat,linear-gradient(#fff,#fff) 100% 45%/3px 60% no-repeat;border-radius:2px}
.logo b{font-weight:800;color:#0f9d8a}
p{margin:0 0 18px;color:var(--ink2)}label{display:block;font-size:13px;color:var(--ink2);margin-bottom:6px}
input{width:100%;font:inherit;color:inherit;background:transparent;border:1px solid var(--line);border-radius:10px;padding:11px 12px}
input:focus{outline:2px solid #065fd4;outline-offset:1px}
button{margin-top:14px;width:100%;font:inherit;font-weight:600;color:#fff;background:#065fd4;border:0;border-radius:999px;padding:11px;cursor:pointer}
.err{margin-top:12px;color:#d93025;font-size:13.5px}
</style></head><body><main>
<div class="logo"><i></i><span>Live<b>Clip</b></span></div>
<p>Nhập mã truy cập mà nhóm đã gửi để xem bản dùng thử.</p>
<form method="post" action="/login"><label for="c">Mã truy cập</label>
<input id="c" name="code" type="password" autocomplete="current-password" autofocus required>
<input type="hidden" name="next" value="__NEXT__"><button>Vào xem</button>__ERR__</form></main></body></html>"""


def login_page(error: str = "", next_url: str = "/", status: int = 200) -> HTMLResponse:
    err = f'<p class="err" role="alert">{escape(error)}</p>' if error else ""
    html = LOGIN_HTML.replace("__ERR__", err).replace("__NEXT__", escape(next_url, quote=True))
    return HTMLResponse(html, status_code=status, headers={"Cache-Control": "no-store"})


def safe_next(url: str) -> str:
    return url if url.startswith("/") and not url.startswith("//") else "/"


def install(app: FastAPI) -> None:
    @app.get("/api/health")
    def health() -> dict:
        return {"ok": True, "gated": bool(access_code())}

    @app.get("/login")
    def login_get(next: str = "/") -> Response:
        return login_page(next_url=safe_next(next))

    @app.post("/login")
    async def login_post(request: Request) -> Response:
        form = (await request.body()).decode("utf-8", "ignore")
        from urllib.parse import parse_qs
        data = {k: v[0] for k, v in parse_qs(form).items()}
        nxt = safe_next(data.get("next", "/"))
        ip, now = client_ip(request), time.time()
        if _blocked(ip, now):
            return login_page("Nhập sai quá nhiều lần. Thử lại sau 10 phút.", nxt, 429)
        code = access_code()
        if code and not hmac.compare_digest(data.get("code", "").encode(), code.encode()):
            _fails[ip].append(now)
            return login_page("Mã chưa đúng, kiểm tra lại.", nxt, 401)
        resp = RedirectResponse(nxt, status_code=303)
        if code:
            secure = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
            resp.set_cookie(COOKIE, token_for(code), max_age=COOKIE_MAX_AGE, httponly=True, samesite="lax", secure=secure)
        return resp

    @app.middleware("http")
    async def gate(request: Request, call_next):
        path = request.url.path
        if not access_code() or path.startswith(OPEN_PREFIXES) or is_authed(request):
            return await call_next(request)
        if path.startswith("/api/") or path.startswith("/media/"):
            return JSONResponse({"detail": "Cần đăng nhập"}, status_code=401)
        return RedirectResponse("/login?next=" + path, status_code=303)
