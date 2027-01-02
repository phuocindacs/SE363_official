"""Shared configuration, Kafka topic definitions, Postgres helpers, and model_registry reader.

Used by stream/init_topics.py, stream/replay.py, Spark jobs (stream/jobs/j*.py),
stream/export_worker.py, stream/dashboard.py, and stream/asr_worker.py.

Environment variables:
    KAFKA_BOOTSTRAP   Kafka broker address (default: localhost:9092)
    POSTGRES_DSN      PostgreSQL connection string
                      (default: postgresql://liveclip:liveclip@localhost:5432/liveclip)
    LIVECLIP_DATA     Data directory path (default: <repo>/data)
    LIVECLIP_PHOBERT_RUN  PhoBERT 3-group fold run dir name (default: 20261125_0105)
    LIVECLIP_TARGET_LUFS  Export audio loudness target in LUFS (default: -14.0)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("LIVECLIP_DATA", str(ROOT / "data")))
RAW_DIR = DATA_DIR / ".cache" / "gdrive_LiveClip_raw"
STREAM_DIR = DATA_DIR / "stream"
CLIPS_DIR = STREAM_DIR / "clips"
CHECKPOINTS_DIR = STREAM_DIR / "checkpoints"
REPORTS_DIR = STREAM_DIR / "report"

KAFKA_BOOTSTRAP = os.environ.get("KAFKA_BOOTSTRAP", "localhost:9092")
POSTGRES_DSN = os.environ.get("POSTGRES_DSN", "postgresql://liveclip:liveclip@localhost:5432/liveclip")
PHOBERT_RUN = os.environ.get("LIVECLIP_PHOBERT_RUN", "20261125_0105")

# Kafka topics (plan section 2): key = stream_id, value = JSON UTF-8, 6 partitions, 7-day retention
TOPIC_SESSIONS = "live.sessions"
TOPIC_SENTENCES = "live.sentences"
TOPIC_COMMENTS = "live.comments"
TOPIC_VIEWERS = "live.viewers"
TOPIC_SHOP_EVENTS = "live.shop_events"
TOPIC_ENGAGEMENT = "live.engagement"
TOPIC_PHASE = "live.phase"
TOPIC_PRODUCTS = "live.products"
TOPIC_CLIPS = "live.clips"

TOPICS = [
    TOPIC_SESSIONS,
    TOPIC_SENTENCES,
    TOPIC_COMMENTS,
    TOPIC_VIEWERS,
    TOPIC_SHOP_EVENTS,
    TOPIC_ENGAGEMENT,
    TOPIC_PHASE,
    TOPIC_PRODUCTS,
    TOPIC_CLIPS,
]

TOPIC_PARTITIONS = 6
TOPIC_RETENTION_MS = 7 * 24 * 3600 * 1000  # 7 days

# Fallback defaults when Postgres model_registry is unavailable (e.g. offline tests)
DEFAULT_REGISTRY = {
    ("phobert", "phase_g3"): {
        "version": f"phobert_g3x5@{PHOBERT_RUN}",
        "path": f"data/phase_runs/{PHOBERT_RUN}/runs",
        "params": {"groups": "3", "prev": 2, "next": 2, "cmt": 0, "folds": 5},
    },
    ("lightgbm", "stack_g3"): {
        "version": f"stackF50@{PHOBERT_RUN}",
        "path": "model/stack_g3.json",
        "params": {"set": "F", "rounds": 50},
    },
    ("prompt", "segment"): {
        "version": "seg_v2c_c300_split240",
        "path": "llm/segment.py",
        "params": {
            "provider": os.environ.get("LIVECLIP_SEG_PROVIDER", "kaggle"),
            "model": os.environ.get("LIVECLIP_SEG_MODEL", "google/gemini-3-flash-preview"),
            "method": "v2c",
            "chunk_seconds": 300,
            "split_seconds": 240,
            "temperature": 0.0,
            "min_run": 30.0,
        },
    },
    ("prompt", "card"): {
        "version": "card_v7",
        "path": "llm/card.py",
        "params": {
            "provider": os.environ.get("LIVECLIP_CARD_PROVIDER", "kaggle"),
            "model": os.environ.get("LIVECLIP_CARD_MODEL", "google/gemini-3-flash-preview"),
            "prompt": os.environ.get("LIVECLIP_CARD_PROMPT", "v7"),
            "max_tokens": 32768,
        },
    },
    ("prompt", "clip_judge"): {
        "version": "clip_j2_minimal",
        "path": "highlight/cham_clip.py",
        "params": {
            "provider": os.environ.get("LIVECLIP_CLIP_PROVIDER", "kaggle"),
            "model": os.environ.get("LIVECLIP_CLIP_MODEL", "google/gemini-3-flash-preview"),
            "prompt": "clip_j2",
            "thinking": "minimal",
        },
    },
    # 18/12: itemize pass (llm/khai_mon.py), runs only with LIVECLIP_ITEMIZE=1
    ("prompt", "itemize"): {
        "version": "khai_v6_minimal",
        "path": "llm/khai_mon.py",
        "params": {
            # 21/12: empty = the card's account (LIVECLIP_CARD_PROVIDER); a fixed "kaggle" failed auth on a machine
            # whose .env points the card at kaggle2
            "provider": (os.environ.get("LIVECLIP_ITEMIZE_PROVIDER", "").strip()
                         or os.environ.get("LIVECLIP_CARD_PROVIDER", "").strip() or "kaggle"),
            "model": os.environ.get("LIVECLIP_ITEMIZE_MODEL", "google/gemini-3-flash-preview"),
            "prompt": "khai_v6",
            "thinking": "minimal",
            "with_prev": True,
            "max_tokens": 8192,
        },
    },
}


def ensure_repo_paths() -> None:
    """Add repo module directories to sys.path so existing functions can be imported cleanly."""
    for sub in ("", "model", "llm", "highlight", "pipeline", "collect", "asr", "video"):
        p = str(ROOT / sub) if sub else str(ROOT)
        if p not in sys.path:
            sys.path.insert(0, p)


def phase_labels_g3() -> list[str]:
    """Return canonical 3-group phase label order from model/phase.py (never hardcode)."""
    ensure_repo_paths()
    import phase  # noqa: E402
    return phase.group_labels("3")


def make_envelope(stream_id: str, t: float, seq: int, payload: dict[str, Any]) -> dict[str, Any]:
    """Build a Kafka message dict carrying required envelope fields (stream_id, t, seq)."""
    out = dict(payload)
    out["stream_id"] = stream_id
    out["t"] = round(float(t), 3)
    out["seq"] = int(seq)
    return out


def encode_json(obj: dict[str, Any]) -> bytes:
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")


def decode_json(raw: bytes | str) -> dict[str, Any]:
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    return json.loads(raw)


# 2/12: không đặt timeout thì Postgres tắt làm một lần kết nối trên Windows chờ ~260 s (đo bằng _registry_row),
# nên đường lùi DEFAULT_REGISTRY / ghi log trong bộ nhớ không bao giờ tới kịp: J3 treo vài phút mỗi món.
PG_CONNECT_TIMEOUT = int(os.environ.get("PG_CONNECT_TIMEOUT", "3"))


def get_pg_conn(dsn: str | None = None, autocommit: bool = True):
    """Open a PostgreSQL connection using psycopg (v3) or psycopg2 (connect timeout PG_CONNECT_TIMEOUT seconds per
    address; "localhost" tries ::1 and 127.0.0.1)."""
    conn_str = dsn or POSTGRES_DSN
    try:
        import psycopg  # type: ignore
        return psycopg.connect(conn_str, autocommit=autocommit, connect_timeout=PG_CONNECT_TIMEOUT)
    except ImportError:
        import psycopg2  # type: ignore
        conn = psycopg2.connect(conn_str, connect_timeout=PG_CONNECT_TIMEOUT)
        conn.autocommit = autocommit
        return conn


# 8/12: the short timeout above is right for the LLM gate and the registry (they have a fallback), but in a Spark batch
# one slow connect (Docker VM short of RAM: connect took > 3 s) raised ConnectionTimeout, the query died and took the
# whole spark container with it, so the room never got "ended". Streaming jobs wait and retry instead.
PG_JOB_RETRY_S = float(os.environ.get("PG_JOB_RETRY_S", "300"))


def get_pg_conn_retry(dsn: str | None = None, autocommit: bool = True, total_s: float | None = None,
                      sleep=time.sleep, label: str = "pg"):
    """get_pg_conn that retries a failed connect (backoff 2 s doubling to 30 s) for up to total_s seconds
    (PG_JOB_RETRY_S, default 300), then raises the last error. For the Spark jobs' batch writes."""
    budget = PG_JOB_RETRY_S if total_s is None else total_s
    deadline = time.monotonic() + budget
    wait = 2.0
    while True:
        try:
            return get_pg_conn(dsn, autocommit=autocommit)
        except Exception as ex:  # noqa: BLE001
            left = deadline - time.monotonic()
            if left <= 0:
                raise
            pause = min(wait, 30.0, left)
            print(f"[{label}] Postgres connect failed ({type(ex).__name__}: {ex}), retrying in {pause:.0f}s",
                  flush=True)
            sleep(pause)
            wait *= 2


# Columns added after a team member's Postgres volume was created: schema.sql only runs on an empty volume, so the
# writers (J1, J3) and the reader (API) add them on first use. Idempotent.
SCHEMA_UPDATES = [
    "ALTER TABLE cards ADD COLUMN IF NOT EXISTS claim_sources JSONB NOT NULL DEFAULT '[]'::jsonb",  # 2/12
    # 8/12: price quote check (harness layer 2) and the v7 price fields the page shows
    "ALTER TABLE cards ADD COLUMN IF NOT EXISTS sale_quote TEXT NOT NULL DEFAULT ''",
    "ALTER TABLE cards ADD COLUMN IF NOT EXISTS sale_quote_ok BOOLEAN",
    "ALTER TABLE cards ADD COLUMN IF NOT EXISTS sale_quote_t DOUBLE PRECISION",
    "ALTER TABLE cards ADD COLUMN IF NOT EXISTS prices JSONB NOT NULL DEFAULT '[]'::jsonb",
    # 18/12: items the host sold in the product's segment (llm/khai_mon.py, LIVECLIP_ITEMIZE=1)
    "ALTER TABLE cards ADD COLUMN IF NOT EXISTS items JSONB NOT NULL DEFAULT '[]'::jsonb",
    # 26/12: product list of a channel (stream/shop_catalog.py, LIVECLIP_CATALOG=1) and the product a card matched
    "ALTER TABLE cards ADD COLUMN IF NOT EXISTS catalog JSONB NOT NULL DEFAULT '{}'::jsonb",
    "CREATE TABLE IF NOT EXISTS shop_products (channel TEXT NOT NULL, product_id TEXT NOT NULL, title TEXT NOT NULL, "
    "brand TEXT NOT NULL DEFAULT '', price BIGINT, list_price BIGINT, url TEXT NOT NULL DEFAULT '', "
    "source TEXT NOT NULL DEFAULT '', active BOOLEAN NOT NULL DEFAULT TRUE, "
    "fetched_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), PRIMARY KEY (channel, product_id))",
    # 2/1: the name the shop chose on the page for a product of a room; kept apart from `cards` so a new card version
    # made by J3 never undoes it
    "CREATE TABLE IF NOT EXISTS name_choices (stream_id TEXT NOT NULL, product TEXT NOT NULL, "
    "choice TEXT NOT NULL DEFAULT '', name TEXT NOT NULL DEFAULT '', "
    "updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), PRIMARY KEY (stream_id, product))",
    # 2/1: optional steps chosen when the room was opened (stream/features.py); NULL = follow docker/.env
    "ALTER TABLE sessions ADD COLUMN IF NOT EXISTS features JSONB",
]
# The name to show for a card: `c` = cards, `h` = name_choices. 'pick' = a product of the shop's list, 'host' = the name
# from the host's words instead of the matched product.
CARD_NAME = """CASE h.choice WHEN 'pick' THEN h.name
    WHEN 'host' THEN COALESCE(NULLIF(c.catalog->>'host_name', ''), c.name) ELSE c.name END"""
CARD_NAME_JOIN = "LEFT JOIN name_choices h ON h.stream_id = p.stream_id AND h.product = p.product"
_SCHEMA_DONE: set[str] = set()


# Order of a product's clips on the web page and in the report. clip_j5 (score out of 100): Đạt first, then Tạm, by score
# within a level, because a high score alone is not Đạt (it also needs two reasons to buy). Other versions: by segment.
CLIP_ORDER = """product,
    CASE WHEN scores->'points' IS NULL THEN 3 WHEN status = 'dat' THEN 0 WHEN status = 'tam' THEN 1 ELSE 2 END,
    (scores->'points'->>'tong')::numeric DESC NULLS LAST, seg_no,
    CASE status WHEN 'dat' THEN 0 WHEN 'tam' THEN 1 ELSE 2 END, rank"""


def ensure_schema_updates(conn) -> None:
    """Run SCHEMA_UPDATES once per process and database (an open connection with autocommit)."""
    key = str(getattr(getattr(conn, "info", None), "dsn", "") or id(conn))
    if key in _SCHEMA_DONE:
        return
    with conn.cursor() as cur:
        cur.execute("SELECT pg_advisory_lock(363)")  # J3 and the API can start at once: two ALTER TABLE together can fail
        try:
            for sql in SCHEMA_UPDATES:
                cur.execute(sql)
        finally:
            cur.execute("SELECT pg_advisory_unlock(363)")
    _SCHEMA_DONE.add(key)


# Env vars set in docker/.env win over the registry row, so switching provider (kaggle -> kaggle3, google) or
# prompt does not need a SQL update. Keys: (kind, name) -> {param: env var}.
ENV_OVERRIDES = {
    ("prompt", "segment"): {"provider": "LIVECLIP_SEG_PROVIDER", "model": "LIVECLIP_SEG_MODEL",
                            "min_run": "LIVECLIP_SEG_MIN_RUN"},
    ("prompt", "card"): {"provider": "LIVECLIP_CARD_PROVIDER", "model": "LIVECLIP_CARD_MODEL",
                         "prompt": "LIVECLIP_CARD_PROMPT"},
    ("prompt", "clip_judge"): {"provider": "LIVECLIP_CLIP_PROVIDER", "model": "LIVECLIP_CLIP_MODEL",
                               "prompt": "LIVECLIP_CLIP_PROMPT"},
    ("prompt", "itemize"): {"provider": "LIVECLIP_ITEMIZE_PROVIDER", "model": "LIVECLIP_ITEMIZE_MODEL"},
}


def _apply_env(kind: str, name: str, cfg: dict[str, Any]) -> dict[str, Any]:
    params = dict(cfg.get("params") or {})
    for key, var in ENV_OVERRIDES.get((kind, name), {}).items():
        val = os.environ.get(var, "").strip()
        if val:
            params[key] = val
    # 23/12: itemize follows the card's account unless it has its own. DEFAULT_REGISTRY says so too, but a new database
    # has an itemize row with "kaggle" (schema.sql) that hid it, and every itemize call failed auth.
    card = os.environ.get("LIVECLIP_CARD_PROVIDER", "").strip()
    if (kind, name) == ("prompt", "itemize") and card and not os.environ.get("LIVECLIP_ITEMIZE_PROVIDER", "").strip():
        params["provider"] = card
    return {**cfg, "params": params}


def get_active_model(kind: str, name: str, dsn: str | None = None) -> dict[str, Any]:
    """Read active model/prompt config from Postgres `model_registry` (fallback DEFAULT_REGISTRY); env vars in
    ENV_OVERRIDES win over both."""
    return _apply_env(kind, name, _registry_row(kind, name, dsn))


# Dòng model_registry đọc được (hay đường lùi khi Postgres không gọi được) nhớ trong tiến trình REGISTRY_TTL_S giây:
# J3 đọc bảng 2 lần mỗi món; Postgres tắt thì chỉ chờ timeout một lần mỗi phút. Đổi cấu hình bằng SQL có hiệu lực
# sau tối đa chừng ấy giây.
REGISTRY_TTL_S = float(os.environ.get("LIVECLIP_REGISTRY_TTL", "60"))
_REGISTRY_CACHE: dict[tuple, tuple[float, dict[str, Any]]] = {}


def _registry_row(kind: str, name: str, dsn: str | None = None) -> dict[str, Any]:
    key = (kind, name, dsn or POSTGRES_DSN)
    hit = _REGISTRY_CACHE.get(key)
    if hit and time.monotonic() - hit[0] < REGISTRY_TTL_S:
        return dict(hit[1])
    row = _registry_row_uncached(kind, name, dsn)
    _REGISTRY_CACHE[key] = (time.monotonic(), row)
    return dict(row)


def _registry_row_uncached(kind: str, name: str, dsn: str | None = None) -> dict[str, Any]:
    fallback = dict(DEFAULT_REGISTRY.get((kind, name), {"version": "default", "path": "", "params": {}}))
    try:
        with get_pg_conn(dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT version, path, params, metrics FROM model_registry "
                    "WHERE kind = %s AND name = %s AND active = TRUE "
                    "ORDER BY created_at DESC LIMIT 1",
                    (kind, name),
                )
                row = cur.fetchone()
                if row:
                    ver, path, params, metrics = row
                    if isinstance(params, str):
                        params = json.loads(params)
                    if isinstance(metrics, str):
                        metrics = json.loads(metrics)
                    return {"version": ver, "path": path or "", "params": params or {}, "metrics": metrics or {}}
    except Exception:  # noqa: BLE001
        pass
    return fallback


def phobert_run_dirs(base_run: str | None = None) -> list[Path]:
    """Return sorted list of fold run directories containing saved PhoBERT weights."""
    run_name = base_run or PHOBERT_RUN
    runs_root = DATA_DIR / "phase_runs" / run_name / "runs"
    return sorted(d for d in runs_root.glob("g3oof_f*") if (d / "model").exists())


def resolve_shop(stream_id: str) -> str:
    """Resolve shop_group for a stream_id from manifest.csv or stream_id prefix."""
    import csv
    manifest = DATA_DIR / "manifest.csv"
    if manifest.exists():
        with manifest.open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r.get("stream_id") == stream_id:
                    return r.get("shop_group") or ""
    # Strip synthetic suffix like __r01 before matching
    base = stream_id.split("__", 1)[0]
    if base != stream_id and manifest.exists():
        with manifest.open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r.get("stream_id") == base:
                    return r.get("shop_group") or ""
    return ""


def log_llm_call(conn, stream_id: str, job: str, provider: str, model: str,
                 tokens_in: int = 0, tokens_out: int = 0, cost_usd: float | None = None,
                 seconds: float = 0.0, error: str | None = None) -> None:
    """Insert one LLM API call record into Postgres `llm_calls`."""
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO llm_calls (stream_id, job, provider, model, tokens_in, tokens_out, "
            "cost_usd, seconds, error) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
            (stream_id, job, provider, model, int(tokens_in or 0), int(tokens_out or 0),
             cost_usd, round(float(seconds), 3), error),
        )
