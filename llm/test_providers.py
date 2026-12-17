"""Kaggle proxy key path (`providers.env_file_path`): the folder must exist before `kaggle b auth --env-file` writes it.

Tân 29/11: in the J2 container the secrets dir held only the Kaggle token, so the key had to be created in the temp
copy folder, which nobody had made; `kaggle b auth` failed and J2 stopped with "Chưa có ...env". No network needed.

Run:
    .venv/Scripts/python.exe llm/test_providers.py
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import providers  # noqa: E402


def cfg_for(path: Path) -> dict:
    return {"env_file": str(path)}


def test_missing_folder_is_created() -> None:
    with tempfile.TemporaryDirectory() as d:
        want = Path(d) / "a" / "b" / "kaggle_benchmarks_9.env"
        got = providers.env_file_path(cfg_for(want))
        assert got == want and got.parent.is_dir(), got
    print("  [PASS] missing key folder is created")


def test_read_only_folder_uses_temp_copy() -> None:
    real_access = providers.os.access
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as tmp:
        ro = Path(d) / "secrets"
        ro.mkdir()
        old_tmp = tempfile.tempdir
        providers.os.access = lambda p, mode: False if Path(p) == ro else real_access(p, mode)
        tempfile.tempdir = tmp
        try:
            # only the token in the read-only dir, no key yet: the temp folder must still exist for `kaggle b auth`
            got = providers.env_file_path(cfg_for(ro / "kaggle_benchmarks_9.env"))
            assert got == Path(tmp) / "liveclip_secrets" / "kaggle_benchmarks_9.env", got
            assert got.parent.is_dir() and not got.exists(), got
            # a key in the read-only dir is copied once, then the copy is used (it gets rewritten on refresh)
            (ro / "kaggle_benchmarks_8.env").write_text("MODEL_PROXY_API_KEY=k1\n", encoding="utf-8")
            got8 = providers.env_file_path(cfg_for(ro / "kaggle_benchmarks_8.env"))
            assert got8.parent == got.parent and got8.read_text(encoding="utf-8") == "MODEL_PROXY_API_KEY=k1\n"
            got8.write_text("MODEL_PROXY_API_KEY=k2\n", encoding="utf-8")
            again = providers.env_file_path(cfg_for(ro / "kaggle_benchmarks_8.env"))
            assert again.read_text(encoding="utf-8").endswith("k2\n"), "refreshed copy was overwritten"
        finally:
            providers.os.access = real_access
            tempfile.tempdir = old_tmp
    print("  [PASS] read-only secrets dir -> temp folder made even with no key yet; key copied once")


def env_text(**kv) -> str:
    return "".join(f"{k}={v}\n" for k, v in kv.items())


def test_refresh_is_atomic_and_reads_retry() -> None:
    """8/12: Spark's Python workers refreshed the shared key file in place at the same moment; one read it half-written
    and J2 died on KeyError 'MODEL_PROXY_URL'. Now `kaggle b auth` writes a per-process file renamed over the shared
    one, and a read that misses the URL or key waits and reads again."""
    real_run, real_sleep = providers.subprocess.run, providers.time.sleep
    with tempfile.TemporaryDirectory() as d:
        env = Path(d) / "kaggle_benchmarks_9.env"
        env.write_text(env_text(MODEL_PROXY_URL="https://old", MODEL_PROXY_API_KEY="stale"), encoding="utf-8")
        seen = []

        class R:
            returncode, stdout, stderr = 0, "", ""

        def fake_run(cmd, **kw):
            target = Path(cmd[cmd.index("--env-file") + 1])
            seen.append(target)
            assert target != env, "kaggle b auth must not write the shared file in place"
            target.write_text(env_text(MODEL_PROXY_URL="https://new", MODEL_PROXY_API_KEY="fresh"), encoding="utf-8")
            return R()

        providers.subprocess.run = fake_run
        providers._FRESH.clear()
        try:
            assert providers.refresh_kaggle(cfg_for(env), "stale") == "fresh"
            assert providers.kaggle_env(cfg_for(env))["MODEL_PROXY_API_KEY"] == "fresh"
            assert not list(Path(d).glob("*.tmp")), seen
            # half-written file (no URL yet): kaggle_env waits and reads again instead of a KeyError
            env.write_text(env_text(MODEL_PROXY_API_KEY="x"), encoding="utf-8")
            calls = {"n": 0}

            def sleep_then_fix(s):
                calls["n"] += 1
                env.write_text(env_text(MODEL_PROXY_URL="https://u", MODEL_PROXY_API_KEY="x"), encoding="utf-8")

            providers.time.sleep = sleep_then_fix
            got = providers.kaggle_env(cfg_for(env))
            assert got["MODEL_PROXY_URL"] == "https://u" and calls["n"] == 1, (got, calls)
            env.write_text("garbage", encoding="utf-8")
            providers.time.sleep = lambda s: None
            try:
                providers.kaggle_env(cfg_for(env))
                raise AssertionError("a file without the URL must raise")
            except RuntimeError as ex:
                assert "MODEL_PROXY_URL" in str(ex)
        finally:
            providers.subprocess.run, providers.time.sleep = real_run, real_sleep
            providers._FRESH.clear()
    print("  [PASS] key refresh renames a per-process file over the shared one; half-written file is read again")

if __name__ == "__main__":
    test_missing_folder_is_created()
    test_read_only_folder_uses_temp_copy()
    test_refresh_is_atomic_and_reads_retry()
    print("OK")
