"""List, add and activate rows of Postgres `model_registry` (8/12).

J1 reads the active `phobert/phase_g3` row (folder with the 5 PhoBERT folds), J3 the active `lightgbm/stack_g3` row
(stack model .json + .txt) and the prompt rows; `common.get_active_model` takes the newest active row of each name.
The Airflow DAG `offline_train_phase` adds a retrained model as an INACTIVE row; a person reads its CV numbers and
turns it on with `activate`, which leaves exactly one active row for that name. Running jobs pick the change up within
`LIVECLIP_REGISTRY_TTL` seconds (60) for prompts and paths read per call; J1/J3 load model files once, so restart them
(`docker compose restart spark`) after activating a new phobert or lightgbm row.

  list      every row (or one --name): version, kind, active, path, created_at, metrics
  add       insert or update a row, inactive; --params defaults to the params of the active row of the same name
            (or common.DEFAULT_REGISTRY), --metrics-from-cv reads `model/stack.py cv` output (cv.md) for metrics
  activate  make one version active and every other version of that name inactive, in one transaction

Run (host, Postgres published on 15432; inside Docker leave --pg-dsn out, POSTGRES_DSN is set):
    .venv/Scripts/python.exe stream/registry.py --pg-dsn postgresql://liveclip:liveclip@localhost:15432/liveclip list
    .venv/Scripts/python.exe stream/registry.py add --name stack_g3 --kind lightgbm --version stackF50@af_20261208T1200 \\
        --path data/phase_runs/af_20261208T1200/stack_candidate.json --metrics-from-cv data/phase_runs/af_20261208T1200/stack/cv.md
    .venv/Scripts/python.exe stream/registry.py activate --name stack_g3 --version stackF50@af_20261208T1200
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream"))
import common  # noqa: E402

COLS = ["name", "version", "kind", "path", "params", "metrics", "active", "created_at"]


def _json(v) -> dict:
    if v is None:
        return {}
    return v if isinstance(v, dict) else json.loads(v)


def fetch(conn, name: str | None = None) -> list[dict]:
    sql = f"SELECT {', '.join(COLS)} FROM model_registry"
    params: tuple = ()
    if name:
        sql += " WHERE name = %s"
        params = (name,)
    with conn.cursor() as cur:
        cur.execute(sql + " ORDER BY name, created_at", params)
        rows = [dict(zip(COLS, r)) for r in cur.fetchall()]
    for r in rows:
        r["params"], r["metrics"] = _json(r["params"]), _json(r["metrics"])
    return rows


def cv_metrics(path: Path, set_name: str = "F", rounds: int = 50) -> dict:
    """Metrics of one set/rounds row of `model/stack.py cv` output (cv.md): macro-F1, minus PhoBERT, PhoBERT OOF."""
    text = path.read_text(encoding="utf-8")
    out: dict = {"cv_report": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)}
    m = re.search(r"PhoBERT out-of-fold argmax: macro-F1 ([0-9.]+)", text)
    if m:
        out["cv_phobert_oof_macro_f1"] = float(m.group(1))
    m = re.search(rf"^\| {re.escape(set_name)} \| {rounds} \| \d+ \| ([0-9.]+) \| ([+-][0-9.]+) "
                  rf"\[([+-][0-9.]+), ([+-][0-9.]+)\]", text, re.M)
    if not m:
        sys.exit(f"no row for set {set_name}, {rounds} rounds in {path}")
    out["cv_macro_f1"] = float(m.group(1))
    out["cv_minus_phobert"] = float(m.group(2))
    out["cv_minus_phobert_ci"] = [float(m.group(3)), float(m.group(4))]
    return out


def cmd_list(conn, args) -> None:
    rows = fetch(conn, args.name)
    if not rows:
        print("model_registry: no rows" + (f" for {args.name}" if args.name else ""))
        return
    for r in rows:
        flag = "ACTIVE" if r["active"] else "      "
        print(f"{flag} {r['name']:12s} {r['version']:36s} {r['kind']:9s} {str(r['created_at'])[:19]}  {r['path']}")
        if r["metrics"]:
            print(f"       metrics {json.dumps(r['metrics'], ensure_ascii=False)}")


def cmd_add(conn, args) -> None:
    if args.params:
        params = json.loads(args.params)
    else:  # same context/fold settings as the model it would replace
        active = [r for r in fetch(conn, args.name) if r["active"]]
        params = active[-1]["params"] if active else dict(common.DEFAULT_REGISTRY.get((args.kind, args.name), {})
                                                        .get("params") or {})
    metrics = json.loads(args.metrics) if args.metrics else {}
    if args.metrics_from_cv:
        metrics.update(cv_metrics(Path(args.metrics_from_cv), args.cv_set, args.cv_rounds))
    path = args.path
    if not Path(path).is_absolute() and not (ROOT / path).exists() and not args.allow_missing:
        sys.exit(f"{path} does not exist under {ROOT} (add --allow-missing to register it anyway)")
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO model_registry (name, version, kind, path, params, metrics, active) "
            "VALUES (%s, %s, %s, %s, %s::jsonb, %s::jsonb, FALSE) "
            "ON CONFLICT (name, version) DO UPDATE SET kind = EXCLUDED.kind, path = EXCLUDED.path, "
            "params = EXCLUDED.params, metrics = EXCLUDED.metrics",
            (args.name, args.version, args.kind, path, json.dumps(params, ensure_ascii=False),
             json.dumps(metrics, ensure_ascii=False)))
    conn.commit()
    print(f"Registered {args.name} {args.version} ({args.kind}) -> {path}, inactive; params {json.dumps(params)}; "
          f"metrics {json.dumps(metrics)}")


def cmd_activate(conn, args) -> None:
    rows = fetch(conn, args.name)
    if not any(r["version"] == args.version for r in rows):
        conn.rollback()
        sys.exit(f"no row {args.name} {args.version}; versions: {', '.join(r['version'] for r in rows) or 'none'}")
    with conn.cursor() as cur:
        cur.execute("UPDATE model_registry SET active = (version = %s) WHERE name = %s", (args.version, args.name))
    conn.commit()
    print(f"Active {args.name}: {args.version} ({len(rows) - 1} other version(s) now inactive). "
          "J1/J3 load model files once: restart the spark service for a new phobert/lightgbm model.")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pg-dsn", default=common.POSTGRES_DSN)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list")
    p.add_argument("--name")
    p = sub.add_parser("add")
    p.add_argument("--name", required=True, help="phase_g3, stack_g3, segment, card, clip_judge, ...")
    p.add_argument("--version", required=True)
    p.add_argument("--kind", required=True, help="phobert, lightgbm, prompt")
    p.add_argument("--path", required=True, help="relative to the repo root, as J1/J3 resolve it")
    p.add_argument("--params", help="JSON; default: params of the active row of this name")
    p.add_argument("--metrics", help="JSON")
    p.add_argument("--metrics-from-cv", help="model/stack.py cv output (cv.md)")
    p.add_argument("--cv-set", default="F")
    p.add_argument("--cv-rounds", type=int, default=50)
    p.add_argument("--allow-missing", action="store_true")
    p = sub.add_parser("activate")
    p.add_argument("--name", required=True)
    p.add_argument("--version", required=True)
    args = ap.parse_args(argv)
    conn = common.get_pg_conn(args.pg_dsn, autocommit=False)
    try:
        {"list": cmd_list, "add": cmd_add, "activate": cmd_activate}[args.cmd](conn, args)
    finally:
        conn.close()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
