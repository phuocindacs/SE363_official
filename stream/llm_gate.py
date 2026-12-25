"""Shared LLM gateway (`llm_gate.py`) for online Spark jobs J2 and J3.

Wraps `llm/providers.py` with:
  - Per-provider concurrency limit (default 16) + priority ordering (segment > card > clip_judge > itemize, phase_read)
  - Circuit breaker & fallback chain once 3 errors fall within 2 minutes (the first two errors are raised to the job):
      segment/resplit: primary -> google/gemini-3.1-flash-lite-preview -> uit-qwen/qwen3.8-27b
      card: primary -> google/gemini-3.1-flash-lite-preview -> uit-qwen/qwen3.8-27b; clip_judge: primary -> google/gemini-3.1-flash-lite-preview
      itemize (18/12, optional list of the items in a product's segment): no fallback, a failure leaves it empty
      phase_read (25/12, optional, model/doc_pha.py): no fallback, a failure keeps the phases of the usual model
      questions (26/12, optional, stream/viewer_questions.py, after the room): no fallback, the report skips the section
    A fallback with no key (GEMINI_API_KEY / UIT_LLM_API_KEY, or their key files) is skipped.
  - Per-call timeout cap (default 60s for streaming jobs)
  - Optional disk cache keyed by input_hash (for zero-cost load tests & replay parity)
  - Call logging to Postgres `llm_calls` (or in-memory list when dsn is None)
  - Strictly NO rotating across multiple Kaggle proxy accounts (plan rule 6.5).
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
import common  # noqa: E402

common.ensure_repo_paths()
import providers  # noqa: E402

PRIORITY = {"segment": 0, "resplit": 0, "card": 1, "clip_judge": 2, "itemize": 3, "phase_read": 3, "questions": 4}

# Approximate USD per 1M tokens (input, output) for cost tracking when the provider does not return the cost.
# 8/12: the Kaggle proxy returns the cost of each call (usage.cost, nanodollars) and `reported_cost` uses it. The
# table had Gemini 3 Flash at 0.15/0.60, 3-5x under the price the proxy bills (0.50/3.00, from data/llm/*/v7 usage),
# so every llm_calls cost logged before 8/12 is too low by about that much. Sonnet 5 likewise 2/10 (proxy), not 3/15.
COST_PER_M: dict[str, tuple[float, float]] = {
    "gemini-3-flash-preview": (0.50, 3.00),
    "gemini-3.1-flash-lite-preview": (0.075, 0.30),  # not checked against a billed call
    "deepseek-flash": (0.28, 0.42),
    "claude-sonnet-5": (2.00, 10.00),
    "qwen3.8-27b": (0.0, 0.0),
    "gemma-4-26b": (0.0, 0.0),
}

DEFAULT_FALLBACKS: dict[str, list[tuple[str, str]]] = {
    "segment": [
        ("google", "gemini-3.1-flash-lite-preview"),
        ("uit-qwen", "qwen3.8-27b"),
    ],
    "resplit": [
        ("google", "gemini-3.1-flash-lite-preview"),
        ("uit-qwen", "qwen3.8-27b"),
    ],
    # 19/12: thêm Gemini flash-lite để thẻ món cũng có đường lùi khi chỉ có một khoá Gemini riêng (không có khoá UIT)
    "card": [
        ("google", "gemini-3.1-flash-lite-preview"),
        ("uit-qwen", "qwen3.8-27b"),
    ],
    "clip_judge": [
        ("google", "gemini-3.1-flash-lite-preview"),
    ],
}


def estimate_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    m = (model or "").lower()
    for pat, (cin, cout) in COST_PER_M.items():
        if pat in m:
            return round((tokens_in * cin + tokens_out * cout) / 1_000_000.0, 6)
    return 0.0


def reported_cost(usage: dict) -> float | None:
    """USD the provider billed for one call, when it says (Kaggle proxy: usage.cost in nanodollars), else None."""
    c = (usage or {}).get("cost")
    if not isinstance(c, dict):
        return None
    nano = sum(float(v) for k, v in c.items() if k.endswith("_nanodollars") and isinstance(v, (int, float)))
    return round(nano / 1e9, 6)


class _PriorityLimiter:
    """Thread-safe concurrency limiter that grants slots in priority order."""

    def __init__(self, max_concurrent: int):
        self._max = max(1, int(max_concurrent))
        self._active = 0
        self._seq = 0
        self._waiters: list[tuple[int, int, threading.Event]] = []
        self._lock = threading.Lock()

    def acquire(self, priority: int) -> None:
        with self._lock:
            if self._active < self._max and not self._waiters:
                self._active += 1
                return
            self._seq += 1
            ev = threading.Event()
            heapq.heappush(self._waiters, (priority, self._seq, ev))
        ev.wait()

    def release(self) -> None:
        with self._lock:
            if self._waiters:
                _, _, ev = heapq.heappop(self._waiters)
                ev.set()
            else:
                self._active = max(0, self._active - 1)


class LLMGate:
    """Shared LLM gateway with concurrency control, fallback circuit breaker, caching, and call logging."""

    def __init__(self, *, max_concurrent: int = 16, timeout_s: int = 60,
                 fail_threshold: int = 3, fail_window_s: float = 120.0,
                 dsn: str | None = None, cache_dir: Path | None = None,
                 call_fn: Callable[[Any, str, dict], dict] | None = None,
                 key_fn: Callable[[Any], str] | None = None,
                 fallbacks: dict[str, list[tuple[str, str]]] | None = None):
        self.max_concurrent = max_concurrent
        self.timeout_s = timeout_s
        self.fail_threshold = fail_threshold
        self.fail_window_s = fail_window_s
        self.dsn = dsn
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._call_fn = call_fn or providers.call
        self._key_fn = key_fn or providers.api_key
        self.fallbacks = fallbacks if fallbacks is not None else DEFAULT_FALLBACKS

        self._lock = threading.Lock()
        self._limiters: dict[str, _PriorityLimiter] = {}
        self._failures: dict[str, deque[float]] = {}
        self._tripped_until: dict[str, float] = {}
        self.records: list[dict[str, Any]] = []
        self._pg_skip_until = 0.0  # ghi llm_calls hỏng thì chỉ giữ trong self.records 30 s rồi mới thử lại

    def _limiter(self, provider: str) -> _PriorityLimiter:
        with self._lock:
            if provider not in self._limiters:
                self._limiters[provider] = _PriorityLimiter(self.max_concurrent)
            return self._limiters[provider]

    def _is_tripped(self, provider: str, now: float) -> bool:
        with self._lock:
            return now < self._tripped_until.get(provider, 0.0)

    def _record_failure(self, provider: str, now: float) -> bool:
        """Record an error; returns True if circuit breaker just tripped (> fail_threshold errors in window)."""
        with self._lock:
            q = self._failures.setdefault(provider, deque())
            q.append(now)
            while q and now - q[0] > self.fail_window_s:
                q.popleft()
            if len(q) >= self.fail_threshold:
                self._tripped_until[provider] = now + self.fail_window_s
                return True
            return False

    def _record_success(self, provider: str) -> None:
        with self._lock:
            self._failures.pop(provider, None)

    def _cache_key(self, job: str, body: dict) -> str:
        clean = {k: v for k, v in body.items() if k != "max_tokens"}
        raw = json.dumps({"job": job, "body": clean}, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]

    def _log(self, stream_id: str, job: str, provider: str, model: str,
             tokens_in: int, tokens_out: int, seconds: float, error: str | None,
             billed: float | None = None) -> None:
        cost = billed if billed is not None else estimate_cost(model, tokens_in, tokens_out)
        rec = {
            "stream_id": stream_id, "job": job, "provider": provider, "model": model,
            "tokens_in": tokens_in, "tokens_out": tokens_out, "cost_usd": cost,
            "seconds": round(seconds, 3), "error": error,
        }
        with self._lock:
            self.records.append(rec)
        if self.dsn and time.monotonic() >= self._pg_skip_until:
            try:
                with common.get_pg_conn(self.dsn) as conn:
                    common.log_llm_call(conn, stream_id, job, provider, model,
                                        tokens_in, tokens_out, cost, seconds, error)
            except Exception:  # noqa: BLE001 - Postgres tắt: đừng bắt mỗi lần gọi LLM chờ timeout kết nối
                self._pg_skip_until = time.monotonic() + 30

    def _make_args(self, base_args, provider: str, model: str):
        ns = argparse.Namespace(**vars(base_args))
        ns.provider = provider
        ns.model = model
        ns.base_url = None
        ns.key_file = None
        ns.workers = None
        if provider == "uit-qwen" and getattr(ns, "thinking", "default") == "default":
            ns.thinking = "disabled"
        providers.resolve(ns)
        # Cap timeout for online streaming safety
        ns.cfg = {**ns.cfg, "timeout": min(int(ns.cfg.get("timeout", self.timeout_s)), self.timeout_s)}
        return ns

    def call(self, args, key: str | None, body: dict, *, job: str = "segment", stream_id: str = "") -> dict:
        """Invoke LLM with caching, priority concurrency limiting, logging, and fallback chain."""
        digest = self._cache_key(job, body) if self.cache_dir else ""
        if self.cache_dir:
            cf = self.cache_dir / f"{job}_{digest}.json"
            if cf.exists():
                return json.loads(cf.read_text(encoding="utf-8"))

        prio = PRIORITY.get(job, 2)
        candidates: list[tuple[str, str, bool]] = [(args.provider, args.model, True)]
        for fb_prov, fb_model in self.fallbacks.get(job, []):
            if (fb_prov, fb_model) != (args.provider, args.model):
                candidates.append((fb_prov, fb_model, False))

        last_err: Exception | None = None
        now = time.time()
        for prov, model, is_primary in candidates:
            if is_primary and self._is_tripped(prov, now) and len(candidates) > 1:
                continue
            call_args = args if is_primary else self._make_args(args, prov, model)
            if is_primary and hasattr(call_args, "cfg"):
                call_args = argparse.Namespace(**vars(call_args))
                call_args.cfg = {**call_args.cfg, "timeout": min(int(call_args.cfg.get("timeout", self.timeout_s)), self.timeout_s)}
            call_body = body if is_primary else providers.make_body(call_args, body["messages"], body.get("max_tokens"))

            limiter = self._limiter(prov)
            limiter.acquire(prio)
            t0 = time.time()
            try:
                try:
                    use_key = key if (is_primary and key) else self._key_fn(call_args)
                except SystemExit as ex:  # providers.api_key exits when a key is missing: skip this provider
                    raise RuntimeError(f"no API key for {prov}: {ex}") from None
                data = self._call_fn(call_args, use_key, call_body)
                elapsed = time.time() - t0
                usage = data.get("usage") or {}
                self._record_success(prov)
                self._log(stream_id, job, prov, model,
                          int(usage.get("prompt_tokens") or 0),
                          int(usage.get("completion_tokens") or 0),
                          elapsed, None, billed=reported_cost(usage))
                if self.cache_dir:
                    (self.cache_dir / f"{job}_{digest}.json").write_text(
                        json.dumps(data, ensure_ascii=False), encoding="utf-8"
                    )
                return data
            except Exception as ex:  # noqa: BLE001
                elapsed = time.time() - t0
                last_err = ex
                tripped = self._record_failure(prov, time.time())
                err_msg = f"{ex}" + (" [circuit tripped -> fallback]" if tripped else "")
                self._log(stream_id, job, prov, model, 0, 0, elapsed, err_msg[:400])
                if is_primary and not tripped:
                    # Only fall back once circuit trips or on repeated errors
                    raise
            finally:
                limiter.release()

        raise RuntimeError(f"All LLM providers failed for job={job}: {last_err}")
