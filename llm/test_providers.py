"""Kaggle proxy key path (`providers.env_file_path`): the folder must exist before `kaggle b auth --env-file` writes it.

Tân 29/11: in the J2 container the secrets dir held only the Kaggle token, so the key had to be created in the temp
copy folder, which nobody had made; `kaggle b auth` failed and J2 stopped with "Chưa có ...env". No network needed.

Run:
    .venv/Scripts/python.exe llm/test_providers.py
"""
from __future__ import annotations

import contextlib
import os
import subprocess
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
            with environ(KAGGLE_CONFIG_DIR=Path(d) / "cfg"):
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


@contextlib.contextmanager
def environ(**kv):
    """Set (or unset with None) environment variables for the block."""
    old = {k: os.environ.get(k) for k in kv}
    try:
        for k, v in kv.items():
            os.environ.pop(k, None) if v is None else os.environ.update({k: str(v)})
        yield
    finally:
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.update({k: v})


def test_config_dir_same_as_cli() -> None:
    """The folder we create must be the one the CLI picks (KaggleApi.config_dir, kaggle 2.2.5)."""
    real = sys.platform
    with tempfile.TemporaryDirectory() as d, \
            environ(HOME=d, USERPROFILE=d, XDG_CONFIG_HOME=None, KAGGLE_CONFIG_DIR=None):
        home, pick = Path(d), lambda: providers.kaggle_config_dir(dict(os.environ))
        try:
            sys.platform = "linux"
            assert pick() == home / ".config" / "kaggle", pick()
            with environ(XDG_CONFIG_HOME=home / "xdg"):
                assert pick() == home / "xdg" / "kaggle", pick()
            (home / ".kaggle").mkdir()  # an old ~/.kaggle wins over XDG
            assert pick() == home / ".kaggle", pick()
            (home / ".kaggle").rmdir()
            sys.platform = "win32"
            assert pick() == home / ".kaggle", pick()
            with environ(KAGGLE_CONFIG_DIR=home / "own"):
                assert pick() == home / "own", pick()
        finally:
            sys.platform = real
    print("  [PASS] config folder is the one the kaggle CLI picks")


# Stand-in for `kaggle b auth`: picks and creates the config folder the way kaggle 2.2.5 does (check, then makedirs
# without exist_ok). Both processes wait for each other between the check and makedirs, so the race always happens.
FAKE_CLI = """
import os, sys, time
from pathlib import Path
meet = Path(os.environ["FAKE_MEET"])
d = os.environ.get("KAGGLE_CONFIG_DIR") or ""
if not d:
    d = os.path.join(os.path.expanduser("~"), ".kaggle")
    if sys.platform.startswith("linux") and not os.path.exists(d):
        d = os.path.join(os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config"), "kaggle")
(meet / f"{os.getpid()}.call").touch()
if not os.path.exists(d):
    (meet / f"{os.getpid()}.here").touch()
    end = time.time() + 10
    while len(list(meet.glob("*.here"))) < 2 and time.time() < end:
        time.sleep(0.01)
    os.makedirs(d)
Path(sys.argv[sys.argv.index("--env-file") + 1]).write_text(
    "MODEL_PROXY_URL=https://new\\nMODEL_PROXY_API_KEY=fresh\\n", encoding="utf-8")
"""

# One Spark Python worker asking for a key: argv = llm folder, fake CLI, "refresh" or "first", key file, token file
WORKER = """
import subprocess, sys
sys.path.insert(0, sys.argv[1])
import providers
real = subprocess.run
providers.subprocess.run = lambda cmd, **kw: real([sys.executable, sys.argv[2], *cmd[1:]], **kw)
cfg = {"env_file": sys.argv[4], "token_file": sys.argv[5]}
if sys.argv[3] == "refresh":
    print("KEY", providers.refresh_kaggle(cfg, "stale"))
else:
    print("KEY", providers.kaggle_env(cfg)["MODEL_PROXY_API_KEY"])
"""


def test_two_processes_first_auth() -> None:
    """2/1: two rooms opened 1 s apart on a new Spark container; both ran `kaggle b auth`, both saw no config folder,
    one died on FileExistsError and its room lost the whole chunk. `_REFRESH` only locks threads of one process."""
    for mode in ("refresh", "first"):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "home").mkdir()
            (root / "meet").mkdir()
            (root / "fake_kaggle.py").write_text(FAKE_CLI, encoding="utf-8")
            (root / "token.txt").write_text("token-gia", encoding="utf-8")
            with environ(HOME=root / "home", USERPROFILE=root / "home", XDG_CONFIG_HOME=None, KAGGLE_CONFIG_DIR=None,
                         FAKE_MEET=root / "meet", PYTHONUTF8="1"):
                ps = [subprocess.Popen([sys.executable, "-c", WORKER, str(Path(providers.__file__).parent),
                                        str(root / "fake_kaggle.py"), mode, str(root / f"key_{i}.env"),
                                        str(root / "token.txt")], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, encoding="utf-8") for i in (1, 2)]
                outs = [p.communicate(timeout=60)[0] for p in ps]
            assert all(p.returncode == 0 and "KEY fresh" in o for p, o in zip(ps, outs)), (mode, outs)
            # one call each: the folder is there before the CLI looks, so nobody needs the second try
            calls = list((root / "meet").glob("*.call"))
            assert len(calls) == 2 and not any("retrying" in o for o in outs), (mode, len(calls), outs)
    print("  [PASS] two processes asking for the first key at the same moment both get it")


RACE = "FileExistsError: [Errno 17] File exists: '/root/.config/kaggle'"


@contextlib.contextmanager
def scripted_cli(results: list[tuple[int, str, str]]):
    """`kaggle b auth` answers `results` in turn: (return code, stdout, stderr). Yields a config and what happened."""
    real_run, real_sleep = providers.subprocess.run, providers.time.sleep
    with tempfile.TemporaryDirectory() as d:
        root, log = Path(d), {"calls": 0, "sleeps": []}
        (root / "token.txt").write_text("token-gia", encoding="utf-8")

        def fake_run(cmd, **kw):
            code, out, err = results[log["calls"]]
            log["calls"] += 1
            if code == 0:
                Path(cmd[cmd.index("--env-file") + 1]).write_text(
                    env_text(MODEL_PROXY_URL="https://new", MODEL_PROXY_API_KEY="fresh"), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, code, out, err)

        providers.subprocess.run, providers.time.sleep = fake_run, log["sleeps"].append
        providers._FRESH.clear()
        try:
            with environ(KAGGLE_CONFIG_DIR=root / "cfg"):
                yield {"env_file": str(root / "key.env"), "token_file": str(root / "token.txt")}, log
        finally:
            providers.subprocess.run, providers.time.sleep = real_run, real_sleep
            providers._FRESH.clear()


def test_auth_fails_once_then_works() -> None:
    for first in (False, True):
        with scripted_cli([(1, "", RACE), (0, "", "")]) as (cfg, log):
            got = providers.kaggle_env(cfg)["MODEL_PROXY_API_KEY"] if first else providers.refresh_kaggle(cfg, "stale")
            assert got == "fresh" and log == {"calls": 2, "sleeps": [providers.AUTH_RETRY_S]}, (first, got, log)
    print("  [PASS] auth fails once -> short wait, second try gives the key")


def auth_error(cfg: dict, first: bool) -> BaseException:
    try:
        providers.kaggle_env(cfg) if first else providers.refresh_kaggle(cfg, "stale")
    except (RuntimeError, SystemExit) as ex:
        return ex
    raise AssertionError("auth failed but no error was raised")


def test_auth_fails_twice_reports_as_before() -> None:
    for first in (False, True):
        with scripted_cli([(1, "", "loi thu nhat"), (1, "", RACE)]) as (cfg, log):
            key = Path(cfg["env_file"])
            if not first:
                key.write_text(env_text(MODEL_PROXY_URL="https://old", MODEL_PROXY_API_KEY="stale"), encoding="utf-8")
            ex = auth_error(cfg, first)
            assert log["calls"] == 2, log
            if first:
                assert isinstance(ex, SystemExit) and "Chưa có" in str(ex) and RACE in str(ex), repr(ex)
            else:
                assert isinstance(ex, RuntimeError) and str(ex) == f"kaggle b auth failed: {RACE}", repr(ex)
                assert "stale" in key.read_text(encoding="utf-8"), "a failed refresh must not touch the shared key file"
            assert not list(key.parent.glob("*.tmp"))
    print("  [PASS] auth fails twice -> same error as before, no third try")


def test_bad_token_is_not_retried() -> None:
    for out, err in (("Authentication required to call the Kaggle API.\n", ""),
                     ("", "Authentication failed (403). Possible causes:\n")):
        for first in (False, True):
            with scripted_cli([(1, out, err)]) as (cfg, log):
                ex = auth_error(cfg, first)
                assert log == {"calls": 1, "sleeps": []} and "Authentication" in str(ex), (log, repr(ex))
    print("  [PASS] bad token -> reported right away, no second try")


if __name__ == "__main__":
    test_missing_folder_is_created()
    test_read_only_folder_uses_temp_copy()
    test_refresh_is_atomic_and_reads_retry()
    test_config_dir_same_as_cli()
    test_two_processes_first_auth()
    test_auth_fails_once_then_works()
    test_auth_fails_twice_reports_as_before()
    test_bad_token_is_not_retried()
    print("OK")
