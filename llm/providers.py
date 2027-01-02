"""
Nhà cung cấp LLM dạng OpenAI (`/chat/completions`) cho llm/card.py và llm/segment.py. Chọn bằng `--provider`:

    deepseek   API DeepSeek `deepseek-flash` (trả tiền theo token; bản đầu 15/11)
    uit-qwen   LLM trường tự host: Qwen3.8-27B, https://llm.uit.edu.vn/qwen/v1, BẬT suy nghĩ (mặc định)
    uit-gemma  LLM trường: Gemma 4 26B-A4B, https://llm.uit.edu.vn/gemma/v1

LLM trường (theo trang giới thiệu, 17/11): chỉ vào được từ mạng nội bộ UIT (ở nhà thì phải VPN trường), một khoá
dùng cho cả hai model, tối đa 32.768 token mỗi request TÍNH CẢ câu hỏi lẫn câu trả lời (và phần suy nghĩ), tối đa
20 phút mỗi request. Dữ liệu không ra ngoài trường.

Khoá: biến môi trường của từng nhà (DEEPSEEK_API_KEY, UIT_LLM_API_KEY) hoặc file khoá ngoài repo
(~/.deepseek/api_key, ~/.uit_llm/api_key). Không in, không ghi khoá ra đâu cả.

Kiểm kết nối (liệt kê model, gọi thử một câu ngắn, báo phần suy nghĩ có tách riêng không):

    python llm/providers.py ping --provider uit-qwen

Suy nghĩ của Qwen3 qua máy chủ kiểu vLLM: bật/tắt bằng `chat_template_kwargs.enable_thinking`. Phần suy nghĩ trả ở
`reasoning_content` (hay `reasoning`) nếu máy chủ bật bộ tách, không thì nằm trong `content` dạng `<think>…</think>`;
`call_api` gom cả hai về `message.reasoning_content` và để `content` chỉ còn câu trả lời. Qwen khuyên không dùng
greedy khi suy nghĩ (dễ lặp vòng), nên preset dùng temperature 0.6, top_p 0.95, top_k 20: chạy lại sẽ lệch chút ít.
Không gửi `response_format` json cho LLM trường: ràng buộc json có thể bó cả phần suy nghĩ; prompt đã đòi json và
code đọc json trong câu trả lời.
"""

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Không đi theo chuyển hướng: llm.uit.edu.vn chuyển về trang chủ trường (302) khi request không qua được cổng
    (17/11, gọi không khoá từ máy ở nhà). Đi theo thì nhận trang HTML và lỗi đọc json khó hiểu."""

    def redirect_request(self, *a, **k):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def _redirect_error(ex: urllib.error.HTTPError) -> str | None:
    if 300 <= ex.code < 400:
        return (f"máy chủ chuyển hướng ({ex.code}) về {ex.headers.get('Location')}: có thể đang ở ngoài mạng UIT "
                "(cần mạng trường hoặc VPN), sai khoá, hay sai base URL")
    return None


PROVIDERS = {
    "deepseek": {"base_url": "https://api.deepseek.com", "model": "deepseek-flash", "key_env": "DEEPSEEK_API_KEY",
                 "key_file": "~/.deepseek/api_key", "key_file_env": "DEEPSEEK_KEY_FILE",
                 "thinking": "deepseek", "json_mode": True, "context": None,
                 "timeout": 300, "workers": 8, "sampling": {"temperature": 0}},
    "uit-qwen": {"base_url": "https://llm.uit.edu.vn/qwen/v1", "model": "qwen3.8-27b", "key_env": "UIT_LLM_API_KEY",
                 "key_file": "~/.uit_llm/api_key", "key_file_env": "UIT_LLM_KEY_FILE",
                 "thinking": "qwen", "thinking_default": True, "json_mode": False,
                 "context": 32768, "timeout": 1200, "workers": 4,
                 "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20}},
    "uit-gemma": {"base_url": "https://llm.uit.edu.vn/gemma/v1", "model": "gemma-4-26b", "key_env": "UIT_LLM_API_KEY",
                  "key_file": "~/.uit_llm/api_key", "key_file_env": "UIT_LLM_KEY_FILE",
                  "thinking": "none", "json_mode": False, "context": 32768,
                  "timeout": 1200, "workers": 4, "sampling": {"temperature": 0}},
    # 27/11: direct Google Gemini OpenAI-compatible API for live demo (Tier 1 billing); key in GEMINI_API_KEY or ~/.gemini/api_key
    "google": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
               "model": "gemini-3-flash-preview", "key_env": "GEMINI_API_KEY",
               "key_file": "~/.gemini/api_key", "key_file_env": "GEMINI_KEY_FILE",
               "thinking": "effort", "json_mode": False, "context": None,
               "timeout": 300, "workers": 8, "sampling": {"temperature": 0}},
    # 22/11: Model Proxy của Kaggle Benchmarks, dùng để thử và so model. Khoá ngắn hạn: lấy bằng
    # `kaggle b auth -y --env-file ~/.kaggle_benchmarks.env` (ngoài repo); URL + khoá đọc từ file đó. Khoá cục bộ chỉ
    # gọi được LLMS_AVAILABLE (`kaggle b init`): claude-sonnet-5, gemini-3-flash-preview, gpt-oss-120b, qwen3-next-80b…
    "kaggle": {"base_url": None, "model": "anthropic/claude-sonnet-5@default", "key_env": "MODEL_PROXY_API_KEY",
               # 24/11: proxy nhận reasoning_effort kiểu OpenAI (Gemini 3.1 Flash-Lite mặc định không suy nghĩ)
               "key_file": None, "env_file": "~/.kaggle_benchmarks.env", "env_file_env": "KAGGLE_BENCHMARKS_ENV",
               "thinking": "effort", "json_mode": False,
               # Claude Sonnet 5 báo 400 "temperature is deprecated": không gửi tham số lấy mẫu nào (no_sampling)
               "context": None, "timeout": 600, "workers": 8, "sampling": {}, "no_sampling": True},
}
# kaggle2–kaggle6: cùng proxy và cùng model với "kaggle", mỗi cấu hình đọc file khoá riêng ngoài repo (biến *_ENV,
# *_TOKEN_FILE). Kết quả cache chung thư mục với "kaggle".
PROVIDERS["kaggle2"] = {**PROVIDERS["kaggle"], "env_file": "~/.kaggle_benchmarks_2.env",
                        "env_file_env": "KAGGLE_BENCHMARKS_2_ENV",
                        "token_file": "~/.kaggle_2/access_token.txt", "token_file_env": "KAGGLE_2_TOKEN_FILE"}
PROVIDERS["kaggle3"] = {**PROVIDERS["kaggle"], "env_file": "~/.kaggle_benchmarks_3.env",
                        "env_file_env": "KAGGLE_BENCHMARKS_3_ENV",
                        "token_file": "~/.kaggle_3/access_token.txt", "token_file_env": "KAGGLE_3_TOKEN_FILE"}
PROVIDERS["kaggle4"] = {**PROVIDERS["kaggle"], "env_file": "~/.kaggle_benchmarks_4.env",
                        "env_file_env": "KAGGLE_BENCHMARKS_4_ENV",
                        "token_file": "~/.kaggle_4/access_token.txt", "token_file_env": "KAGGLE_4_TOKEN_FILE"}
PROVIDERS["kaggle5"] = {**PROVIDERS["kaggle"], "env_file": "~/.kaggle_benchmarks_5.env",
                        "env_file_env": "KAGGLE_BENCHMARKS_5_ENV",
                        "token_file": "~/.kaggle_5/access_token.txt", "token_file_env": "KAGGLE_5_TOKEN_FILE"}
PROVIDERS["kaggle6"] = {**PROVIDERS["kaggle"], "env_file": "~/.kaggle_benchmarks_6.env",
                        "env_file_env": "KAGGLE_BENCHMARKS_6_ENV",
                        "token_file": "~/.kaggle_6/access_token.txt", "token_file_env": "KAGGLE_6_TOKEN_FILE"}


def is_kaggle(name: str) -> bool:
    """Provider là proxy Kaggle Benchmarks (kaggle, kaggle2…)."""
    return bool(PROVIDERS.get(name, {}).get("env_file"))


def _secret_path(cfg: dict, field: str, env_field: str) -> str | None:
    override = os.environ.get(cfg.get(env_field, ""), "").strip() if cfg.get(env_field) else ""
    return override or cfg.get(field)


def kaggle_cli_env(cfg: dict) -> dict:
    """Biến môi trường cho lệnh `kaggle`: cấu hình có file token riêng thì truyền qua KAGGLE_API_TOKEN (không in, không ghi)."""
    env = dict(os.environ)
    tok_path = _secret_path(cfg, "token_file", "token_file_env")
    if tok_path:
        env["KAGGLE_API_TOKEN"] = Path(tok_path).expanduser().read_text(encoding="utf-8-sig").strip()
    return env


def kaggle_exe() -> str:
    local = Path(sys.executable).parent / "kaggle.exe"  # bản trong .venv trước: bản trên PATH có thể cũ, thiếu `b quota`
    return str(local) if local.exists() else (shutil.which("kaggle") or "kaggle")


def kaggle_config_dir(env: dict) -> Path:
    """Thư mục cấu hình mà CLI `kaggle` sẽ chọn với biến môi trường `env` (chép cách chọn của `KaggleApi` bản 2.2.5)."""
    if env.get("KAGGLE_CONFIG_DIR"):
        return Path(env["KAGGLE_CONFIG_DIR"])
    home = Path(os.path.expanduser("~"))
    if sys.platform.startswith("linux") and not (home / ".kaggle").exists():
        return Path(env.get("XDG_CONFIG_HOME") or home / ".config") / "kaggle"
    return home / ".kaggle"


AUTH_RETRY_S = 2.0  # nghỉ trước khi gọi lại `kaggle b auth` lần hai
# CLI in một trong hai câu này khi token sai, hết hạn hoặc thiếu quyền (lỗi mạng và lỗi 5xx in câu khác)
BAD_TOKEN = ("Authentication required", "Authentication failed")


def kaggle_auth(cfg: dict, env_file: str) -> subprocess.CompletedProcess:
    """Chạy `kaggle b auth` ghi khoá proxy vào `env_file`; lỗi thì nghỉ AUTH_RETRY_S giây rồi thử lại đúng một lần.
    Token sai thì không thử lại. Trả kết quả lần chạy cuối, nơi gọi tự báo lỗi.

    2/1: CLI kiểm thư mục cấu hình rồi mới tạo (không có exist_ok), nên hai tiến trình Spark xin khoá lần đầu cùng lúc
    thì một bên chết vì FileExistsError và J2 mất khúc đó. Tạo sẵn thư mục ở đây thì CLI không phải tạo nữa."""
    env = kaggle_cli_env(cfg)
    try:
        kaggle_config_dir(env).mkdir(parents=True, exist_ok=True)
    except OSError:
        pass  # không tạo được thì để CLI tự báo lỗi của nó
    for last in (False, True):
        r = subprocess.run([kaggle_exe(), "b", "auth", "-y", "--env-file", env_file], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", env=env)
        if r.returncode == 0 or last or any(x in f"{r.stdout}{r.stderr}" for x in BAD_TOKEN):
            return r
        print(f"kaggle b auth failed, retrying once: {(r.stderr or r.stdout).strip()[-200:]}", flush=True)
        time.sleep(AUTH_RETRY_S)


def env_file_path(cfg: dict) -> Path:
    """Env file of the Kaggle proxy key. In Docker the secrets dir is mounted read-only, but the key lives 1 hour and
    `kaggle b auth` must rewrite it: copy it once to a writable temp dir and use that copy from then on."""
    path = Path(_secret_path(cfg, "env_file", "env_file_env")).expanduser()
    # 2/12: `kaggle b auth --env-file` does not create the folder, so a missing folder meant no key at all
    # (Tân 29/11: /tmp/liveclip_secrets/ missing when the secrets dir had only the Kaggle token, not the key)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass  # read-only mount: use the temp copy below
    if path.parent.is_dir() and os.access(path.parent, os.W_OK):
        return path
    tmp = Path(tempfile.gettempdir()) / "liveclip_secrets" / path.name
    tmp.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not tmp.exists() and path.exists():
        shutil.copyfile(path, tmp)
        os.chmod(tmp, 0o600)
    return tmp


def kaggle_env(cfg: dict) -> dict:
    path = env_file_path(cfg)
    ef = str(path)
    why = ""
    if not path.exists() and cfg.get("token_file"):  # 27/11: có token Kaggle thì tự tạo khoá proxy lần đầu
        r = kaggle_auth(cfg, ef)
        why = f" (kaggle b auth: {(r.stderr or r.stdout).strip()[-300:]})" if r.returncode else ""
    if not path.exists():
        sys.exit(f"Chưa có {path}: chạy `.venv/Scripts/kaggle.exe b auth -y --env-file {ef}`{why}")
    # 8/12: Spark runs several Python workers; the file can be caught half-written by another process's refresh
    # (old refresh wrote in place; now it is atomic, see refresh_kaggle). Read again briefly before giving up.
    for attempt in range(10):
        env = dict(line.strip().split("=", 1) for line in path.read_text(encoding="utf-8").splitlines() if "=" in line)
        if env.get("MODEL_PROXY_URL") and env.get("MODEL_PROXY_API_KEY"):
            return env
        time.sleep(0.5)
    raise RuntimeError(f"{path} has no MODEL_PROXY_URL / MODEL_PROXY_API_KEY: run `kaggle b auth -y --env-file {ef}`")


def add_args(p: argparse.ArgumentParser, call: bool = True, max_tokens: int = 16384) -> None:
    """Thêm --provider, --model, --thinking; nếu `call` thì thêm cả phần gọi API."""
    p.add_argument("--provider", default="deepseek", choices=list(PROVIDERS),
                   help="nhà cung cấp LLM (xem llm/providers.py)")
    p.add_argument("--model", default=None, help="mặc định theo --provider")
    p.add_argument("--thinking", default="default", choices=["default", "enabled", "disabled", "minimal", "low"],
                   help="chế độ suy nghĩ (minimal/low: proxy Kaggle, reasoning_effort); default = mặc định của nhà cung cấp (uit-qwen: bật). Mỗi chế độ một thư mục")
    p.add_argument("--json", default="auto", choices=["auto", "on", "off"],
                   help="ép trả json (response_format); auto = theo --provider (deepseek bật, LLM trường tắt)")
    p.add_argument("--temperature", type=float, default=None, help="mặc định theo --provider (deepseek 0, uit 0.6)")
    p.add_argument("--top-p", type=float, default=None, help="mặc định theo --provider (uit 0.95)")
    p.add_argument("--top-k", type=int, default=None, help="mặc định theo --provider (uit 20)")
    if call:
        p.add_argument("--base-url", default=None, help="mặc định theo --provider")
        p.add_argument("--key-file", default=None, help="mặc định theo --provider")
        p.add_argument("--workers", type=int, default=None, help="số request song song, mặc định theo --provider")
        p.add_argument("--max-tokens", type=int, default=max_tokens,
                       help="trần token trả lời, gồm cả suy nghĩ; LLM trường tự hạ cho vừa 32.768 token cả request")


def resolve(args) -> None:
    """Điền mặc định theo provider vào args (gọi ngay sau parse_args)."""
    cfg = PROVIDERS[args.provider]
    args.cfg = cfg
    args.model = args.model or cfg["model"]
    if hasattr(args, "base_url"):
        if not args.base_url and cfg.get("env_file"):
            args.base_url = kaggle_env(cfg)["MODEL_PROXY_URL"].rstrip("/") + "/openapi"
        args.base_url = args.base_url or cfg["base_url"]
        args.key_file = args.key_file or _secret_path(cfg, "key_file", "key_file_env")
        args.workers = args.workers or cfg["workers"]


def api_key(args) -> str:
    cfg = getattr(args, "cfg", PROVIDERS["deepseek"])
    key = os.environ.get(cfg["key_env"], "").strip()
    if not key and cfg.get("env_file"):
        key = kaggle_env(cfg).get("MODEL_PROXY_API_KEY", "").strip()
    path = args.key_file if isinstance(args, argparse.Namespace) else args
    if not key and path and Path(path).expanduser().exists():
        key = Path(path).expanduser().read_text(encoding="utf-8-sig").strip()  # Notepad có thể ghi BOM
    if not key:
        sys.exit(f"Chưa có khoá API: đặt biến môi trường {cfg['key_env']}, hoặc lưu khoá vào {cfg['key_file']} "
                 "(ngoài repo, đừng commit)")
    return key


def thinking_fields(cfg: dict, thinking: str) -> dict:
    kind = cfg.get("thinking")
    if kind == "deepseek":  # tài liệu DeepSeek: thinking bật sẵn
        return {} if thinking == "default" else {"thinking": {"type": thinking}}
    if kind == "qwen":
        on = cfg.get("thinking_default", True) if thinking == "default" else thinking == "enabled"
        return {"chat_template_kwargs": {"enable_thinking": on}}
    if kind == "effort" and thinking == "enabled":  # Kaggle proxy; disabled = giữ mặc định của model (không gửi gì)
        return {"reasoning_effort": "medium"}
    if kind == "effort" and thinking in ("minimal", "low"):  # 27/11: Gemini 3 Flash không tắt hẳn được, chỉ hạ mức
        return {"reasoning_effort": thinking}
    return {}


def variant(args) -> str:
    """Hậu tố thư mục kết quả khi đổi --json / --temperature khỏi mặc định của provider, để không ghi đè kết quả cũ."""
    out = ""
    if getattr(args, "json", "auto") != "auto":
        out += f"_json-{args.json}"
    if getattr(args, "temperature", None) is not None:
        out += f"_t{args.temperature:g}"
    if getattr(args, "top_p", None) is not None:
        out += f"_p{args.top_p:g}"
    if getattr(args, "top_k", None) is not None:
        out += f"_k{args.top_k}"
    return out


def make_body(args, messages: list[dict], max_tokens: int | None = None) -> dict:
    cfg = getattr(args, "cfg", PROVIDERS["deepseek"])
    body = {"model": args.model, **cfg["sampling"], "max_tokens": max_tokens or args.max_tokens,
            "messages": messages}
    for k in ("temperature", "top_p", "top_k"):
        # send_sampling (25/12): proxy Kaggle nhận temperature cho Gemini, chỉ Claude báo lỗi (cham_clip.steady)
        if getattr(args, k, None) is not None and (not cfg.get("no_sampling") or getattr(args, "send_sampling", False)):
            body[k] = getattr(args, k)
    mode = getattr(args, "json", "auto")
    if mode == "on" or (mode == "auto" and cfg["json_mode"]):
        body["response_format"] = {"type": "json_object"}
    body.update(thinking_fields(cfg, args.thinking))
    return body


def no_thinking(args, body: dict) -> dict:
    """Cùng request nhưng tắt suy nghĩ (segment v2 gọi lại khúc bị chạm trần)."""
    cfg = getattr(args, "cfg", PROVIDERS["deepseek"])
    out = {k: v for k, v in body.items() if k not in ("thinking", "chat_template_kwargs", "reasoning_effort")}
    out.update(thinking_fields(cfg, "disabled"))
    return out


def can_drop_thinking(args) -> bool:
    cfg = getattr(args, "cfg", PROVIDERS["deepseek"])
    return args.thinking != "disabled" and cfg.get("thinking") in ("deepseek", "qwen")


def split_think(msg: dict) -> dict:
    """Gom phần suy nghĩ về message.reasoning_content; content chỉ còn câu trả lời."""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    content = msg.get("content") or ""
    if "</think>" in content:  # máy chủ không tách: template Qwen3 mở <think> sẵn nên có khi chỉ thấy thẻ đóng
        head, _, content = content.rpartition("</think>")
        reasoning = (reasoning + "\n" + head.replace("<think>", "")).strip()
    msg["content"] = content.strip()
    msg["reasoning_content"] = reasoning
    msg.pop("reasoning", None)
    return msg


def _prompt_tokens_from_error(detail: str) -> int | None:
    """Số token câu hỏi trong lỗi vượt ngữ cảnh của vLLM (hai kiểu câu báo lỗi)."""
    for pat in (r"\((\d+) in the messages", r"has (\d+) input tokens", r"(\d+) tokens in the messages",
                r"prompt (?:contains|has) (\d+) tokens"):
        m = re.search(pat, detail)
        if m:
            return int(m.group(1))
    return None


def fit_context(body: dict, context: int | None) -> dict:
    """Hạ max_tokens để câu hỏi + trả lời không vượt `context` (ước lượng thô ~2 ký tự/token, nghiêng về an toàn;
    nếu máy chủ vẫn báo vượt thì call_api đọc số token thật trong lỗi rồi gọi lại)."""
    if not context:
        return body
    est = len(json.dumps(body["messages"], ensure_ascii=False)) // 2 + 64
    room = context - est
    if body["max_tokens"] > room:
        body = {**body, "max_tokens": max(512, room)}
    return body


BUSY_TRIES = 30  # số lần chờ khi máy chủ báo 429 (quá số request cùng lúc), tối đa ~25 phút


def call_api(base: str, key: str, body: dict, tries: int = 4, timeout: int = 300, context: int | None = None) -> dict:
    """POST /chat/completions. Thử lại khi lỗi mạng, 429, 5xx, hay nội dung rỗng (chế độ json của DeepSeek trả toàn
    dấu cách khi không ra được json hợp lệ). Vượt ngữ cảnh thì hạ max_tokens theo số token máy chủ báo."""
    body = fit_context(body, context)
    last, busy, attempt = None, 0, -1
    while attempt + 1 < tries:
        attempt += 1
        req = urllib.request.Request(f"{base.rstrip('/')}/chat/completions", method="POST",
                                     data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        try:
            with _OPENER.open(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", "replace")
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                raise RuntimeError(f"máy chủ không trả json: {raw[:200]!r}") from None
            choice = (data.get("choices") or [{}])[0]
            msg = split_think(choice.setdefault("message", {}))
            if msg["content"]:
                return data
            last = (f"nội dung rỗng (finish_reason {choice.get('finish_reason')}, "
                    f"token ra {data.get('usage', {}).get('completion_tokens')})")
            if choice.get("finish_reason") == "length":  # hết max_tokens (thường do suy nghĩ dài): thử lại vô ích
                raise RuntimeError(last + ": tăng --max-tokens hoặc --thinking disabled")
        except urllib.error.HTTPError as ex:
            if _redirect_error(ex):
                raise RuntimeError(_redirect_error(ex)) from None
            detail = ex.read().decode("utf-8", "replace")[:500]
            n_in = _prompt_tokens_from_error(detail) if ex.code == 400 and context else None
            if n_in is not None and n_in + 256 < context and attempt + 1 < tries:
                body = {**body, "max_tokens": context - n_in - 16}
                last = f"vượt ngữ cảnh, hạ max_tokens còn {body['max_tokens']}"
                continue
            if ex.code in (400, 401, 402, 403, 404, 422):  # lỗi phía mình: thử lại vô ích
                raise RuntimeError(f"API trả {ex.code}: {detail}") from None
            last = f"HTTP {ex.code}: {detail}"
            if ex.code == 429 and busy < BUSY_TRIES:
                # 17/11: LLM trường giới hạn 40 request cùng lúc mỗi khoá (dùng chung cả nhóm): chờ lâu rồi thử lại,
                # không tính vào số lần thử
                busy += 1
                attempt -= 1
                time.sleep(min(60, 5 * busy) + random.uniform(0, 5))
                continue
        except (urllib.error.URLError, TimeoutError, ConnectionError) as ex:
            last = f"{type(ex).__name__}: {ex}"
        time.sleep(2 ** attempt * 2)
    raise RuntimeError(f"Gọi API thất bại sau {tries} lần: {last}")


_REFRESH = threading.Lock()
_FRESH: dict[str, str] = {}  # khoá Kaggle proxy mới nhất (cả các luồng dùng chung)


def refresh_kaggle(cfg: dict, stale: str) -> str:
    """24/11: khoá Model Proxy của Kaggle chỉ sống 1 giờ. Hết hạn thì gọi lại `kaggle b auth` (dùng token Kaggle đã
    đăng nhập ở ~/.kaggle, ngoài repo) rồi đọc khoá mới từ env file. Một luồng làm, các luồng khác dùng lại."""
    env_file = str(env_file_path(cfg))
    with _REFRESH:  # 27/11: khoá mới giữ theo từng file khoá (env file), một tiến trình có thể dùng nhiều cấu hình
        if _FRESH.get(env_file) and _FRESH[env_file] != stale:
            return _FRESH[env_file]
        # 8/12: write to a file of this process, then rename over the shared one (atomic): Spark's Python workers are
        # separate processes refreshing at the same moment, and a reader caught the file half-written (KeyError
        # 'MODEL_PROXY_URL' killed J2 when the key from 27/11 had expired)
        tmp = f"{env_file}.{os.getpid()}.tmp"
        r = kaggle_auth(cfg, tmp)
        if r.returncode != 0 or not Path(tmp).exists():
            Path(tmp).unlink(missing_ok=True)
            raise RuntimeError(f"kaggle b auth failed: {(r.stderr or r.stdout)[-300:]}")
        os.replace(tmp, env_file)
        _FRESH[env_file] = kaggle_env(cfg).get("MODEL_PROXY_API_KEY", "").strip()
        print("Kaggle proxy key refreshed", flush=True)
        return _FRESH[env_file]


def call(args, key: str, body: dict) -> dict:
    cfg = getattr(args, "cfg", PROVIDERS["deepseek"])
    if not cfg.get("env_file"):
        return call_api(args.base_url, key, body, timeout=cfg["timeout"], context=cfg["context"])
    key = _FRESH.get(str(env_file_path(cfg))) or key
    try:
        return call_api(args.base_url, key, body, timeout=cfg["timeout"], context=cfg["context"])
    except RuntimeError as ex:
        if "expired" not in str(ex).lower() and "API trả 401" not in str(ex):
            raise
    return call_api(args.base_url, refresh_kaggle(cfg, key), body, timeout=cfg["timeout"], context=cfg["context"])


def cmd_ping(args) -> None:
    key = api_key(args)
    req = urllib.request.Request(f"{args.base_url.rstrip('/')}/models", headers={"Authorization": f"Bearer {key}"})
    try:
        with _OPENER.open(req, timeout=30) as resp:
            models = [m.get("id") for m in json.loads(resp.read().decode("utf-8")).get("data", [])]
        print(f"{args.base_url}: model có {models}")
    except urllib.error.HTTPError as ex:
        if _redirect_error(ex):
            sys.exit(_redirect_error(ex))
        print(f"/models trả {ex.code}: {ex.read().decode('utf-8', 'replace')[:300]}")
    except (urllib.error.URLError, TimeoutError) as ex:
        sys.exit(f"Không vào được {args.base_url} ({ex}). LLM trường chỉ vào được từ mạng UIT hoặc VPN trường.")
    body = make_body(args, [{"role": "user", "content": 'Giá "một trăm chín chín nghìn" là bao nhiêu đồng? '
                                                         'Trả lời json {"gia": số}.'}], max_tokens=args.max_tokens)
    t0 = time.time()
    try:
        data = call(args, key, body)
    except RuntimeError as ex:
        sys.exit(f"Gọi thử lỗi: {ex}")
    msg = data["choices"][0]["message"]
    print(f"{args.model}, suy nghĩ {args.thinking}: {time.time() - t0:.1f}s, usage {data.get('usage')}")
    print(f"  suy nghĩ: {len(msg['reasoning_content'])} ký tự"
          + (f" ({msg['reasoning_content'][:150]!r}…)" if msg["reasoning_content"] else ""))
    print(f"  trả lời: {msg['content'][:300]!r}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    add_args(sub.add_parser("ping", help="kiểm kết nối, khoá, chế độ suy nghĩ"), max_tokens=2048)
    km = sub.add_parser("kaggle-models", help="list models the Kaggle proxy allows, plus today's quota")
    km.add_argument("--provider", default="kaggle", choices=[k for k, v in PROVIDERS.items() if v.get("env_file")])
    args = ap.parse_args()
    if args.cmd == "kaggle-models":
        cmd_kaggle_models(args)
        return
    resolve(args)
    cmd_ping(args)


def cmd_kaggle_models(args) -> None:
    """`kaggle b init` prints LLMS_AVAILABLE but also writes an example file, so run it in a temp folder."""
    import tempfile
    cfg = PROVIDERS[args.provider]
    env = kaggle_cli_env(cfg)
    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run([kaggle_exe(), "b", "init", "-y", "--env-file", str(Path(tmp) / ".env"),
                            "--example-file", str(Path(tmp) / "example_task.py")], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", env=env, cwd=tmp)
        envs = Path(tmp) / ".env"
        if r.returncode != 0 or not envs.exists():
            sys.exit(f"kaggle b init failed: {(r.stderr or r.stdout)[-300:]}")
        vals = dict(x.split("=", 1) for x in envs.read_text(encoding="utf-8").splitlines() if "=" in x)
    print(f"Models available ({args.provider}):")
    for m in vals.get("LLMS_AVAILABLE", "").split(","):
        if m.strip():
            print("  " + m.strip())
    q = subprocess.run([kaggle_exe(), "b", "quota"], capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=env)
    print("\n".join(x for x in (q.stdout + q.stderr).splitlines() if "outdated" not in x).strip())


if __name__ == "__main__":
    main()
