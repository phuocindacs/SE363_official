"""Test phần không cần mạng của collect/kaggle_chain.py: notebook sinh ra đủ placeholder, các cell code biên dịch được,
và bước đẩy phiên kế tiếp (sửa dòng CHAIN, giữ MODE) chạy đúng trên chính notebook đó.

    python collect/test_kaggle_chain.py      # dòng cuối phải là OK
"""
import ast
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kaggle_chain as K  # noqa: E402


def code_cells(nb: dict) -> list[str]:
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_build() -> None:
    nb = K.build_notebook({"slot": "a", "gen": 1, "prev_run": None}, "test")
    for text in code_cells(nb):
        assert "@" not in re.sub(r"[\w.]+@[\w.-]+|@\w+\(", "", text) or "@CHAIN" not in text, "placeholder left"
        assert not re.search(r"@[A-Z_]+@", text), re.search(r"@[A-Z_]+@", text).group(0)
        ast.parse("\n".join(line for line in text.splitlines() if not line.startswith("!")))
    cfg = code_cells(nb)[0]
    assert "CHAIN = {'slot': 'a', 'gen': 1, 'prev_run': None}" in cfg
    assert 'MODE = "test"' in cfg


def test_successor_patch() -> None:
    """Chạy đúng đoạn sửa notebook của push_successor (lấy từ cell RUN) trên notebook nguồn."""
    nb_src = K.build_notebook({"slot": "a", "gen": 1, "prev_run": None}, "full")
    run_cell = code_cells(nb_src)[2]
    tree = ast.parse(run_cell)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "push_successor")
    # cắt phần sửa notebook (tới trước khi ghi stage) để chạy không cần Kaggle
    body = ast.get_source_segment(run_cell, fn)
    patch = body.split("    stage = Path")[0].replace("def push_successor():", "def patch(nb):")
    patch = patch.replace("    nb = json.load(open(NB_SRC, encoding=\"utf-8\"))\n", "") + "    return nb\n"
    env = {"CHAIN": {"slot": "a", "gen": 1, "prev_run": None}, "RUN_ID": "20261125_1200_a1", "MODE": "test",
           "re": re, "json": json}
    exec(patch, env)
    out = env["patch"](json.loads(json.dumps(nb_src)))
    cfg = code_cells(out)[0]
    assert "CHAIN = {'slot': 'b', 'gen': 2, 'prev_run': '20261125_1200_a1'}" in cfg, cfg[:400]
    assert 'MODE = "test"' in cfg  # chế độ thử phải truyền sang đời sau
    ast.parse(cfg)


def test_notebook_file_matches() -> None:
    """collect/kaggle_chain.ipynb phải là bản sinh mới nhất (đời 1, MODE full)."""
    on_disk = json.loads(K.NOTEBOOK.read_text(encoding="utf-8"))
    fresh = K.build_notebook({"slot": "a", "gen": 1, "prev_run": None}, "full")
    assert code_cells(on_disk) == code_cells(fresh), "run `python collect/kaggle_chain.py notebook`"


FAKE_COLLECT = r'''
import argparse, json, os, sys, time
ap = argparse.ArgumentParser()
ap.add_argument("--out"); ap.add_argument("--stop-after-hours", type=float); ap.add_argument("--chunk-seconds", type=float)
a, _ = ap.parse_known_args()
assert a.chunk_seconds and a.chunk_seconds > 0, "notebook must pass --chunk-seconds"
t_end = time.time() + a.stop_after_hours * 3600
d = os.path.join(a.out, f"tt_fake_{int(time.time() * 1000)}")
os.makedirs(os.path.join(d, "parts"))
k = 0
while time.time() < t_end - 1:  # mỗi giây một mảnh, ghi dòng parts.csv khi mảnh xong
    name = f"part_{k:05d}.ts"
    open(os.path.join(d, "parts", name), "w").write("x" * 10)
    open(os.path.join(d, "comments.jsonl"), "a").write(json.dumps({"t": k}) + "\n")
    time.sleep(1)
    open(os.path.join(d, "parts.csv"), "a").write(f"{name},{k}.0,{k + 1}.0\n")
    k += 1
json.dump({"stream_id": os.path.basename(d), "n_parts": k}, open(os.path.join(d, "meta.json"), "w"))
print("fake collector recorded", os.path.basename(d), k, "parts", flush=True)
'''

FAKE_KAGGLE = r'''
import os, shutil, sys
args = sys.argv[1:]
src = args[args.index("-p") + 1]
dst = os.path.join(os.environ["FAKE_PUSHED"], str(len(os.listdir(os.environ["FAKE_PUSHED"]))))
shutil.copytree(src, dst)
print("Kernel version 1 successfully pushed.")
'''


def fake_rc(root: Path):
    """rclone giả: gdrive:X → root/X trên máy."""
    import subprocess
    import types

    def local(path: str) -> Path:
        return root / path.split(":", 1)[1] if ":" in path else Path(path)

    def rc(*args):
        cmd, rest = args[0], [a for a in args[1:] if not a.startswith("--")]
        out, code = "", 0
        if cmd == "copyto":
            local(rest[1]).parent.mkdir(parents=True, exist_ok=True)
            import shutil
            shutil.copy2(rest[0], local(rest[1]))
        elif cmd == "cat":
            p = local(rest[0])
            out, code = (p.read_text(encoding="utf-8"), 0) if p.exists() else ("", 3)
        elif cmd == "lsf":
            p = local(rest[0])
            out = p.name if p.is_file() else ("\n".join(x.name for x in p.iterdir()) if p.is_dir() else "")
            code = 0 if p.exists() else 3
        elif cmd in ("touch", "mkdir"):
            p = local(rest[0])
            if cmd == "touch":
                p.parent.mkdir(parents=True, exist_ok=True)
                p.touch()
            else:
                p.mkdir(parents=True, exist_ok=True)
        elif cmd == "move":
            import shutil
            if "--files-from" in args:  # chỉ chuyển các file có tên trong danh sách
                names = Path(args[args.index("--files-from") + 1]).read_text(encoding="utf-8").split()
                dst = local(rest[1])
                dst.mkdir(parents=True, exist_ok=True)
                for n in names:
                    shutil.move(str(Path(rest[0]) / n), str(dst / n))
            else:
                local(rest[1]).parent.mkdir(parents=True, exist_ok=True)
                shutil.move(rest[0], local(rest[1]))
        elif cmd == "copy":  # thư mục → thư mục, bỏ parts/ và meta.json như notebook dùng
            import shutil
            dst = local(rest[1])
            dst.mkdir(parents=True, exist_ok=True)
            for f in Path(rest[0]).iterdir():
                if f.is_file() and f.name != "meta.json":
                    shutil.copy2(f, dst / f.name)
        elif cmd == "about":
            out = json.dumps({"free": 10 ** 12})
        return types.SimpleNamespace(returncode=code, stdout=out, stderr="")
    return rc


def run_generation(tmp: Path, chain: dict, run_id: str, max_gen: int) -> None:
    import datetime as dtm
    import os
    import shutil
    import signal
    import subprocess
    import threading
    import time
    nb = K.build_notebook({"slot": "a", "gen": 1, "prev_run": None}, "full")
    nb_src = tmp / "kaggle_chain.ipynb"
    nb_src.write_text(json.dumps(nb), encoding="utf-8")
    cells = code_cells(nb)
    import tempfile
    env = {"tempfile": tempfile, "time": time, "json": json, "os": os, "re": re, "shutil": shutil, "signal": signal,
           "subprocess": subprocess, "sys": sys, "threading": threading, "datetime": dtm.datetime, "Path": Path,
           "T0": time.time(), "CHAIN": chain, "MODE": "full", "KERNELS": K.KERNELS,
           "CODE_DATASET": K.CODE_DATASET, "CREDS_DATASET": K.CREDS_DATASET, "QUALITY": "ld", "MAX_CONCURRENT": 1,
           "MAX_HOURS": 1, "CHECK_GAP": 8, "DRIVE_DIR": "gdrive:raw", "CHAIN_DIR": "gdrive:chain",
           "RUN_HOURS": 0.004, "HANDOFF_MIN": 0.1, "CHUNK_SECONDS": 1, "BATON_WAIT_MIN": 0.2, "UPLOAD_EVERY_MIN": 5, "MIN_FREE_GB": 1,
           "MAX_GEN": max_gen, "UNTIL": "", "OWNER": "tester", "KAGGLE": str(tmp / "kaggle.cmd"),
           "KAGGLE_ENV": {**os.environ, "FAKE_PUSHED": str(tmp / "pushed")}, "SCRIPT": str(tmp / "fake_collect.py"),
           "CHANNELS": "channels.csv", "NB_SRC": str(nb_src), "RUN_ID": run_id, "rc": fake_rc(tmp / "drive")}
    setup_src = "\n".join(line for line in cells[1].splitlines() if not line.startswith("!"))
    for fn in ast.parse(setup_src).body:  # chỉ lấy các hàm drive_* của cell SETUP, chạy trên rclone giả
        if isinstance(fn, ast.FunctionDef) and fn.name.startswith("drive_"):
            exec(ast.get_source_segment(setup_src, fn), env)
    os.environ["CHAIN_OUT"] = str(tmp / "out")
    exec(cells[2], env)
    exec(cells[3], env)


def test_simulated_chain() -> None:
    """Hai đời liên tiếp trên Drive giả và Kaggle giả (~30 giây): đời 1 đẩy đời 2 rồi trả gậy, đời 2 nhận gậy ngay."""
    import os
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="chain_test_"))
    (tmp / "pushed").mkdir()
    (tmp / "fake_collect.py").write_text(FAKE_COLLECT, encoding="utf-8")
    (tmp / "fake_kaggle.py").write_text(FAKE_KAGGLE, encoding="utf-8")
    if os.name == "nt":
        (tmp / "kaggle.cmd").write_text(f'@"{sys.executable}" "{tmp / "fake_kaggle.py"}" %*\n', encoding="utf-8")
    else:
        (tmp / "kaggle.cmd").write_text(f'#!/bin/sh\n"{sys.executable}" "{tmp / "fake_kaggle.py"}" "$@"\n')
        (tmp / "kaggle.cmd").chmod(0o755)
    drive = tmp / "drive"
    run_generation(tmp, {"slot": "a", "gen": 1, "prev_run": None}, "sim_a1", max_gen=2)
    baton = json.loads((drive / "chain" / "baton.json").read_text(encoding="utf-8"))
    assert baton["released_by"] == "sim_a1", baton
    run1 = json.loads((drive / "chain" / "runs" / "sim_a1.json").read_text(encoding="utf-8"))
    assert run1["status"] == "done" and str(run1["handoff"]).startswith("pushed"), run1
    assert run1["uploaded"] >= 1 and list((drive / "raw").glob("tt_fake_*/meta.json")), run1
    sess = next((drive / "raw").glob("tt_fake_*"))
    n_parts = json.loads((sess / "meta.json").read_text(encoding="utf-8"))["n_parts"]
    assert len(list((sess / "parts").glob("*.ts"))) == n_parts >= 5, n_parts
    assert (sess / "parts.csv").exists() and (sess / "comments.jsonl").exists()
    pushed = tmp / "pushed" / "0"
    meta = json.loads((pushed / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "tester/liveclip-collect-b" and meta["enable_internet"] and not meta["enable_gpu"]
    assert meta["dataset_sources"] == ["tester/liveclip-collect-code", "tester/liveclip-chain-creds"]
    nb2 = json.loads((pushed / "liveclip-collect-b.ipynb").read_text(encoding="utf-8"))
    assert "CHAIN = {'slot': 'b', 'gen': 2, 'prev_run': 'sim_a1'}" in code_cells(nb2)[0]
    t = __import__("time").time()
    run_generation(tmp, {"slot": "b", "gen": 2, "prev_run": "sim_a1"}, "sim_b2", max_gen=2)
    run2 = json.loads((drive / "chain" / "runs" / "sim_b2.json").read_text(encoding="utf-8"))
    assert any("Baton released by sim_a1" in n for n in run2["notes"]), run2["notes"]
    assert run2["handoff"].startswith("skipped: MAX_GEN"), run2
    assert len(list((tmp / "pushed").iterdir())) == 1  # đời 2 không đẩy thêm
    assert json.loads((drive / "chain" / "baton.json").read_text(encoding="utf-8"))["released_by"] == "sim_b2"
    print(f"simulated chain OK ({__import__('time').time() - t:.0f} s for gen 2)")


def test_incremental_upload() -> None:
    """Mảnh đã có tên trong parts.csv lên Drive ngay khi phiên còn quay; mảnh đang ghi ở lại; phiên xong thì lên hết."""
    import datetime as dtm
    import os
    import shutil
    import tempfile
    import threading
    tmp = Path(tempfile.mkdtemp(prefix="chain_up_"))
    out = tmp / "out"
    sess = out / "tt_x_20261125_1800"
    (sess / "parts").mkdir(parents=True)
    for k in range(3):
        (sess / "parts" / f"part_{k:05d}.ts").write_text("x")
    (sess / "parts.csv").write_text("part_00000.ts,0,300\npart_00001.ts,300,600\n", encoding="utf-8")
    (sess / "comments.jsonl").write_text('{"t": 1}\n', encoding="utf-8")
    nb = K.build_notebook({"slot": "a", "gen": 1, "prev_run": None}, "full")
    env = {"tempfile": tempfile, "json": json, "os": os, "re": re, "shutil": shutil, "threading": threading,
           "datetime": dtm.datetime, "Path": Path, "time": __import__("time"), "T0": 0, "RUN_HOURS": 1,
           "HANDOFF_MIN": 1, "DRIVE_DIR": "gdrive:raw", "CHAIN_DIR": "gdrive:chain", "RUN_ID": "x", "CHAIN": {},
           "MODE": "full", "rc": fake_rc(tmp / "drive")}
    os.environ["CHAIN_OUT"] = str(out)
    exec(code_cells(nb)[2], env)
    drive = tmp / "drive" / "raw" / sess.name
    env["upload_finished"](small=False)
    assert sorted(p.name for p in (drive / "parts").iterdir()) == ["part_00000.ts", "part_00001.ts"]
    assert (sess / "parts" / "part_00002.ts").exists() and not (drive / "comments.jsonl").exists()
    env["upload_finished"](small=True)
    assert (drive / "comments.jsonl").exists() and (drive / "parts.csv").exists() and not (drive / "meta.json").exists()
    (sess / "meta.json").write_text("{}", encoding="utf-8")
    env["upload_finished"]()
    assert len(list((drive / "parts").iterdir())) == 3 and (drive / "meta.json").exists() and not sess.exists()
    assert env["RUN"]["uploaded"] == 1 and env["RUN"]["parts_uploaded"] == 3


if __name__ == "__main__":
    test_build()
    test_successor_patch()
    test_notebook_file_matches()
    test_incremental_upload()
    test_simulated_chain()
    print("OK")
