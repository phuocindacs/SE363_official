"""The online_session Airflow DAG without Airflow (8/12): Airflow does not install on the Windows host, so this stubs the three
Airflow names the DAG file uses, renders every task's bash command with Jinja the way Airflow does (StrictUndefined,
params, ts_nodash, run_id), and checks what can be checked offline:

  - the DAG, its tasks, order and trigger rules
  - every rendered command is valid bash (`bash -n`)
  - every `$LC_PY <script> ...` line names a repo script and the script's own argparse accepts the arguments
    (parse_args runs for real, then the script is stopped before it does anything)
  - skips: replay=false skips the replay, push_drive=false the Drive push
    (exit 99 before any script); the report waits with trigger_rule none_failed so a skipped replay does not skip it
  - the airflow_run.json the DAG writes is valid JSON; a replay gets its own stream id <id>__af<run time>

The real run (Docker, Kafka, Spark) is the evidence that the DAG works; this only catches mistakes before it.

Run:
    .venv/Scripts/python.exe airflow/test_dags.py
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import runpy
import shlex
import subprocess
import sys
import types
from pathlib import Path

import jinja2

ROOT = Path(__file__).resolve().parents[1]
DAGS = ROOT / "airflow" / "dags"


# ---------------------------------------------------------------- Airflow stubs

class _Dag:
    current = None

    def __init__(self, dag_id, params=None, **kw):
        self.dag_id, self.params, self.kw, self.tasks = dag_id, params or {}, kw, {}

    def __enter__(self):
        _Dag.current = self
        return self

    def __exit__(self, *a):
        _Dag.current = None
        return False


class _Param:
    def __init__(self, default=None, **kw):
        self.value, self.kw = default, kw


class _Bash:
    def __init__(self, task_id, bash_command, trigger_rule="all_success", **kw):
        self.task_id, self.bash_command, self.trigger_rule, self.kw = task_id, bash_command, trigger_rule, kw
        self.downstream: list[str] = []
        _Dag.current.tasks[task_id] = self

    def __rshift__(self, other):
        self.downstream.append(other.task_id)
        return other


def load_dags() -> dict[str, _Dag]:
    mods = {"airflow": types.ModuleType("airflow"), "airflow.models": types.ModuleType("airflow.models"),
            "airflow.models.param": types.ModuleType("airflow.models.param"),
            "airflow.operators": types.ModuleType("airflow.operators"),
            "airflow.operators.bash": types.ModuleType("airflow.operators.bash")}
    mods["airflow"].DAG = _Dag
    mods["airflow.models.param"].Param = _Param
    mods["airflow.operators.bash"].BashOperator = _Bash
    sys.modules.update(mods)
    out = {}
    for f in sorted(DAGS.glob("*.py")):
        ns = runpy.run_path(str(f))
        out[ns["dag"].dag_id] = ns["dag"]
    return out


# ---------------------------------------------------------------- rendering

ENV = jinja2.Environment(undefined=jinja2.StrictUndefined)


def render(dag: _Dag, task: _Bash, **conf) -> str:
    params = {k: (v.value if isinstance(v, _Param) else v) for k, v in dag.params.items()}
    params.update(conf)
    ctx = {"params": params, "ts_nodash": "20261208T120000", "ts": "2026-12-08T12:00:00+00:00",
           "run_id": "manual__2026-12-08T12:00:00+00:00", "dag": dag}
    return ENV.from_string(task.bash_command).render(**ctx)


def bash_ok(cmd: str) -> None:
    r = subprocess.run(["bash", "-n", "-c", cmd], capture_output=True, text=True)
    assert r.returncode == 0, f"bash syntax: {r.stderr}\n{cmd}"


class _Parsed(Exception):
    pass


ENV_VALUES = {"$KAFKA_BOOTSTRAP": "kafka:29092", "$POSTGRES_DSN": "postgresql://liveclip:liveclip@postgres:5432/liveclip"}


def script_lines(cmd: str) -> list[list[str]]:
    """`$LC_PY <script> args` lines of a rendered command, split like bash would (env vars filled in)."""
    out = []
    for line in first_action_body(cmd).splitlines():
        line = line.strip()
        if not line.startswith("$LC_PY ") or line.startswith("$LC_PY -c"):
            continue
        for k, v in ENV_VALUES.items():
            line = line.replace(f'"{k}"', v).replace(k, v)
        out.append(shlex.split(line)[1:])
    return out


def check_args(argv: list[str]) -> None:
    """Run the script's own argparse on argv for real; stop the script right after it parsed."""
    script = ROOT / argv[0]
    assert script.is_file(), f"no script {argv[0]}"
    real = argparse.ArgumentParser.parse_args

    def parse_then_stop(self, args=None, namespace=None):
        ns = real(self, args, namespace)
        raise _Parsed(ns)

    old_argv, old_path = sys.argv, list(sys.path)
    argparse.ArgumentParser.parse_args = parse_then_stop
    sys.argv = [str(script), *argv[1:]]
    sys.path.insert(0, str(script.parent))
    try:
        runpy.run_path(str(script), run_name="__main__")
        raise AssertionError(f"{argv[0]} never parsed its arguments")
    except _Parsed:
        pass
    except SystemExit as ex:
        raise AssertionError(f"{' '.join(argv)}: argparse rejected the arguments ({ex})") from None
    finally:
        argparse.ArgumentParser.parse_args = real
        sys.argv, sys.path[:] = old_argv, old_path


PREFIX = "set -euo pipefail; cd /app/src; export PYTHONPATH=/app/src PYTHONIOENCODING=utf-8; "


def first_action_body(cmd: str) -> str:
    """The command after the shared prefix every task starts with."""
    assert cmd.startswith(PREFIX), cmd[:80]
    return cmd[len(PREFIX):]


def first_action(cmd: str) -> str:
    """First line after the shared prefix that does something."""
    return next(line for line in first_action_body(cmd).splitlines() if line.strip())


# ---------------------------------------------------------------- tests

def test_structure(dags: dict) -> None:
    assert set(dags) == {"online_session"}, set(dags)
    on = dags["online_session"]
    assert list(on.tasks) == ["check_services", "replay_session", "wait_and_report", "llm_cost_check",
                              "push_report_to_drive", "save_full_video"]
    names = list(on.tasks)
    for x, y in zip(names, names[1:]):
        assert on.tasks[x].downstream == [y], (x, on.tasks[x].downstream)
    assert on.kw.get("schedule") is None and on.kw.get("max_active_runs") == 1
    assert on.tasks["wait_and_report"].trigger_rule == "none_failed"
    print("  [PASS] online_session, tasks in order, report waits with none_failed")


def test_online(dags: dict) -> None:
    dag = dags["online_session"]
    run_sid = "tt_prettyskin.vietnam_20261027_0922__af20261208t120000"
    cases = [{}, {"replay": False, "stream_id": "tt_cerave.vietnam_official_20261208_2000", "push_drive": True},
             {"text": "gip", "start": "600", "end": "1800", "push_drive": True}]
    n_scripts = 0
    for conf in cases:
        for t in dag.tasks.values():
            cmd = render(dag, t, **conf)
            bash_ok(cmd)
            for argv in script_lines(cmd):
                check_args(argv)
                n_scripts += 1
    default = {t: render(dag, dag.tasks[t]) for t in dag.tasks}
    assert f"--stream-suffix \"__af20261208t120000\"" in default["replay_session"]
    assert "--speed 5 " in default["replay_session"] and "--start" not in default["replay_session"]
    assert f'--stream-id "{run_sid}"' in default["wait_and_report"]
    assert "--timeout 5400" in default["wait_and_report"]
    assert f'--stream-id "{run_sid}" --out "data/stream/report/{run_sid}/llm_cost.txt"' in default["llm_cost_check"]
    assert first_action(default["push_report_to_drive"]).startswith('echo "push_drive=false')
    assert "exit 99" in default["push_report_to_drive"].split("rclone")[0]
    heredoc = default["llm_cost_check"].split("<<'EOF'\n", 1)[1].split("\nEOF", 1)[0]
    meta = json.loads(heredoc)
    assert meta["stream_id"] == run_sid and meta["replay"] is True and meta["speed"] == 5, meta

    live = {t: render(dag, dag.tasks[t], replay=False, stream_id="room_x", push_drive=True) for t in dag.tasks}
    assert first_action(live["replay_session"]).startswith('echo "replay=false') and "exit 99" in live["replay_session"]
    assert '--stream-id "room_x" --wait' in live["wait_and_report"] and "__af" not in live["wait_and_report"]
    assert 'rclone copy "data/stream/report/room_x" "gdrive:LiveClip/online/room_x"' in live["push_report_to_drive"]
    assert 'rclone copy "data/stream/clips/room_x" "gdrive:LiveClip/online/room_x/clips"' in live["push_report_to_drive"]
    assert "exit 99" not in live["push_report_to_drive"]
    assert "exit 99" in default["save_full_video"].split("$LC_PY")[0]
    assert "exit 99" not in live["save_full_video"] and ('--stream-id "room_x" --remote '
                                                         '"gdrive:LiveClip/online/room_x/raw"') in live["save_full_video"]
    off = render(dag, dag.tasks["save_full_video"], replay=False, stream_id="room_x", push_drive=True, push_video=False)
    assert "exit 99" in off.split("$LC_PY")[0]
    assert json.loads(live["llm_cost_check"].split("<<'EOF'\n", 1)[1].split("\nEOF", 1)[0])["replay"] is False
    gip = render(dag, dag.tasks["replay_session"], text="gip", start="600", end="1800")
    assert gip.rstrip().endswith("--start 600 --end 1800"), gip
    assert "sentences_gip.json" in render(dag, dag.tasks["check_services"], text="gip")
    print(f"  [PASS] online_session: {len(cases)} confs render, bash -n OK, {n_scripts} script calls accepted by "
          f"their argparse; replay id {run_sid}")


def test_checker_catches_bad_args() -> None:
    for bad in (["model/stack.py", "save", "--run", "x", "--set", "F", "--rounds", "50", "--bogus", "1"],
                ["stream/replay.py", "--sessions", "x", "--speed", "fast"],
                ["model/kaggle_run.py", "run", "--mode", "quick"]):
        try:
            with contextlib.redirect_stderr(io.StringIO()):  # argparse prints its usage there
                check_args(bad)
        except AssertionError:
            continue
        raise AssertionError(f"bad arguments accepted: {bad}")
    print("  [PASS] the argument check rejects unknown options and bad values")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    os.chdir(ROOT)
    found = load_dags()
    test_checker_catches_bad_args()
    test_structure(found)
    test_online(found)
    print("ALL DAG TESTS PASSED")
