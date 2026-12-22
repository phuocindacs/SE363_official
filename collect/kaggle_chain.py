"""
Quay TikTok Live trên Kaggle liên tục (25/11, Daniel). Mỗi phiên Kaggle bị giới hạn 12 giờ, nên notebook gần hết giờ
tự gọi API Kaggle đẩy phiên kế tiếp. Hai notebook xen kẽ `liveclip-collect-a` → `-b` → `-a` …, để không đẩy version
mới đè lên notebook đang chạy. Phiên sau khởi động trước khoảng 30 phút rồi chờ "gậy tiếp sức" trên Drive
(`chain/baton.json`). Phiên trước dừng quay, lưu gọn file và ghi gậy, phiên sau quay tiếp ngay, nên khoảng hở chỉ
còn vài chục giây.

Khoá truyền qua một Kaggle Dataset riêng tư, không qua Secrets: Kaggle không cấp Secrets cho lần chạy kích hoạt bằng
API (13/11, `get_secret` báo ConnectionError). Các khoá gồm token Drive của rclone, salt băm user id và token API
Kaggle của chính tài khoản đó.

    python collect/kaggle_chain.py notebook                    # sinh collect/kaggle_chain.ipynb (không cần mạng)
    python collect/kaggle_chain.py creds                       # gom khoá → dataset riêng tư liveclip-chain-creds
    python collect/kaggle_chain.py code                        # collect_live.py + channels + notebook → liveclip-collect-code
    python collect/kaggle_chain.py start [--mode test]         # xoá cờ dừng, đẩy notebook a (đời 1) và chạy
    python collect/kaggle_chain.py status                      # trạng thái 2 notebook, gậy, nhật ký từng phiên trên Drive
    python collect/kaggle_chain.py stop [--now]                # cờ dừng: không nối phiên mới; --now: dừng quay ngay

Tài khoản Kaggle: token để chỗ khác thì thêm `--token-file <file>` trước tên lệnh (mặc định ~/.kaggle). Mọi lệnh
phải cùng một tài khoản: dataset riêng tư chỉ chủ của nó gắn được vào notebook.

Chế độ thử (`start --mode test`): mỗi phiên quay 18 phút, đẩy phiên sau ở phút 8, dừng sau 2 đời, chất lượng ld, canh
kênh của channels_v2.csv, ghi vào gdrive:LiveClip/chain_test. Dùng để kiểm cả vòng nối trong khoảng 40 phút trước khi chạy thật.
"""

import argparse
import configparser
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "model"))
import kaggle_run  # noqa: E402  (dùng lại kaggle(), owner(), wait_dataset(), kernel_status())

NOTEBOOK = HERE / "kaggle_chain.ipynb"
KERNELS = {"a": "liveclip-collect-a", "b": "liveclip-collect-b"}
CODE_DATASET = "liveclip-collect-code"
CREDS_DATASET = "liveclip-chain-creds"
CREDS_FILE = "liveclip_chain_creds.json"
CHAIN_DIR = "gdrive:LiveClip/chain"
CODE_FILES = ["collect_live.py", "kaggle_chain.ipynb", *sorted(p.name for p in HERE.glob("channels*.csv"))]
STAGE = ROOT / "data" / "handoff" / "kaggle_cli" / "collect_chain"

# ------------------------------------------------------------------------------------------------ notebook

INTRO = """\
# Quay TikTok Live liên tục trên Kaggle (vòng tự nối phiên)

Notebook do `collect/kaggle_chain.py` sinh ra, **đừng sửa tay**. Sửa cấu hình ở `kaggle_chain.py` rồi chạy
`python collect/kaggle_chain.py code` để phiên kế tiếp dùng bản mới.

Mỗi phiên: chờ gậy của phiên trước (nếu có) → quay theo `CHANNELS_FILE` → cứ `UPLOAD_EVERY_MIN` phút đẩy các phiên đã
xong lên Drive → trước giờ dừng `HANDOFF_MIN` phút thì đẩy notebook còn lại (a ↔ b) chạy → hết `RUN_HOURS` thì dừng
quay, ghi gậy `chain/baton.json`, đẩy nốt lên Drive. Nhật ký từng phiên ở `chain/runs/<run>.json` trên Drive.

Dừng vòng: `python collect/kaggle_chain.py stop` (tạo `chain/STOP`: phiên đang chạy quay nốt rồi không nối phiên
mới) hoặc `stop --now` (`chain/STOP_NOW`: dừng quay trong khoảng 1 phút). Drive còn dưới `MIN_FREE_GB` thì vòng tự dừng.
"""

CONFIG = r'''import time
T0 = time.time()  # giới hạn 12 giờ của Kaggle tính từ lúc máy khởi động, cell này chạy sau đó vài giây

# ===== kaggle_chain.py điền khi đẩy notebook, đừng sửa tay =====
CHAIN = @CHAIN@
MODE = "@MODE@"   # "full" = chạy thật; "test" = vòng ngắn để kiểm cơ chế nối phiên

# ===== Cấu hình (sửa ở collect/kaggle_chain.py) =====
KERNELS = @KERNELS@
CODE_DATASET = "@CODE_DATASET@"
CREDS_DATASET = "@CREDS_DATASET@"
CHANNELS_FILE = "channels_v4.csv"   # cùng thư mục với collect_live.py trong dataset code
QUALITY = "hd"            # 720p ~850 MB/giờ/kênh; "sd"/"ld" nhẹ hơn
MAX_CONCURRENT = 6        # số live quay cùng lúc
CHUNK_SECONDS = 300       # 25/11: quay thành mảnh ~5 phút (một ffmpeg, không hở), mảnh xong là đẩy lên Drive
MAX_HOURS = 12            # không cắt phiên nữa (trước 2 giờ, mỗi lần cắt hở ~63 giây); phiên dài bằng live hoặc lượt Kaggle
CHECK_GAP = 8             # giây giữa 2 lượt hỏi TikTok kênh có live không (429 nếu dồn)
DRIVE_DIR = "gdrive:LiveClip/raw_chain"   # tách khỏi raw/ cũ (dữ liệu đã gán nhãn)
CHAIN_DIR = "@CHAIN_DIR@"
RUN_HOURS = 11.3          # dừng quay sau bấy nhiêu giờ (Kaggle cắt ở 12 giờ, chừa thời gian đẩy nốt lên Drive)
HANDOFF_MIN = 30          # đẩy phiên kế tiếp trước giờ dừng bấy nhiêu phút (đủ cho xếp hàng + cài đặt)
BATON_WAIT_MIN = 60       # phiên sau chờ gậy tối đa bấy nhiêu phút rồi quay luôn (phiên trước có thể đã chết)
UPLOAD_EVERY_MIN = 5
MIN_FREE_GB = 30          # Drive còn ít hơn thì dừng vòng (ghi cờ STOP), không quay đầy Drive
MAX_GEN = 0               # 0 = không giới hạn số đời
UNTIL = ""                # "2026-12-15": sau ngày này (giờ VN) không nối phiên mới; "" = không giới hạn

if MODE == "test":        # cả vòng ~40 phút: đời 1 quay 18 phút, đẩy đời 2 ở phút 8, đời 2 không nối tiếp
    RUN_HOURS, HANDOFF_MIN, BATON_WAIT_MIN, MAX_GEN = 0.3, 10, 20, 2
    QUALITY, MAX_CONCURRENT, MAX_HOURS, CHUNK_SECONDS = "ld", 2, 0.25, 60
    CHANNELS_FILE = "channels_v2.csv"   # nhiều kênh cũ, dễ gặp kênh đang live để thử cả phần quay + đẩy Drive
    DRIVE_DIR, CHAIN_DIR = "gdrive:LiveClip/chain_test/raw", "gdrive:LiveClip/chain_test"
'''

SETUP = r'''!pip install -q TikTokLive==7.0.1 imageio-ffmpeg kaggle==@KAGGLE_VERSION@

import glob, json, os, re, shutil, signal, stat, subprocess, sys, tempfile, threading, urllib.request, zipfile
from datetime import datetime
from pathlib import Path

os.environ["TZ"] = "Asia/Ho_Chi_Minh"   # tên thư mục phiên theo giờ VN
time.tzset()
os.environ["PYTHONUNBUFFERED"] = "1"

# rclone (downloads.rclone.org trả 403 với User-Agent mặc định của urllib)
for url in ("https://downloads.rclone.org/rclone-current-linux-amd64.zip",
            "https://github.com/rclone/rclone/releases/download/v1.75.2/rclone-v1.75.2-linux-amd64.zip"):
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp, open("/tmp/rclone.zip", "wb") as f:
            shutil.copyfileobj(resp, f)
        break
    except Exception as ex:
        print("rclone download failed:", url, ex)
else:
    raise RuntimeError("cannot download rclone")
shutil.rmtree("/tmp/rclone", ignore_errors=True)
with zipfile.ZipFile("/tmp/rclone.zip") as z:
    z.extractall("/tmp/rclone")
RCLONE = glob.glob("/tmp/rclone/rclone-*-linux-amd64/rclone")[0]
os.chmod(RCLONE, os.stat(RCLONE).st_mode | stat.S_IEXEC)


def find_input(name):
    found = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not found:
        raise RuntimeError(f"{name} not found in /kaggle/input: attach datasets {CODE_DATASET} and {CREDS_DATASET}")
    return found[0]


# Khoá: dataset riêng tư (Kaggle không cấp Secrets cho lần chạy bằng API). Không in giá trị nào ra log.
CREDS = json.load(open(find_input("@CREDS_FILE@"), encoding="utf-8"))
OWNER = CREDS["owner"]
os.environ["RCLONE_CONFIG_GDRIVE_TYPE"] = "drive"
os.environ["RCLONE_CONFIG_GDRIVE_SCOPE"] = "drive.file"
for key in ("token", "client_id", "client_secret"):
    if CREDS["gdrive"].get(key):
        os.environ[f"RCLONE_CONFIG_GDRIVE_{key.upper()}"] = CREDS["gdrive"][key]
os.environ["LIVECLIP_SALT"] = CREDS["salt"]
KAGGLE_ENV = {**os.environ, "KAGGLE_API_TOKEN": CREDS["kaggle_token"]}
KAGGLE_ENV.pop("KAGGLE_API_V1_TOKEN", None)   # token sẵn có của notebook có thể không đủ quyền đẩy notebook
KAGGLE = shutil.which("kaggle") or os.path.expanduser("~/.local/bin/kaggle")

SCRIPT = find_input("collect_live.py")
CHANNELS = os.path.join(os.path.dirname(SCRIPT), CHANNELS_FILE)
NB_SRC = find_input("kaggle_chain.ipynb")
if not os.path.exists(CHANNELS):
    raise RuntimeError(f"{CHANNELS_FILE} not found next to collect_live.py (run `kaggle_chain.py code`)")


def rc(*args):
    return subprocess.run([RCLONE, *args], capture_output=True, text=True)


def drive_write_json(path, obj):
    # mỗi lần một file tạm riêng: nhiều luồng (nhật ký, gậy) có thể ghi cùng lúc
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
        tmp = f.name
    r = rc("copyto", tmp, path)
    os.unlink(tmp)
    if r.returncode != 0:
        print("Drive write failed:", path, r.stderr[-200:], flush=True)


def drive_read_json(path):
    r = rc("cat", path)
    try:
        return json.loads(r.stdout) if r.returncode == 0 and r.stdout.strip() else None
    except json.JSONDecodeError:
        return None


def drive_has(path):
    r = rc("lsf", path)
    return r.returncode == 0 and bool(r.stdout.strip())


def drive_free_gb():
    r = rc("about", "gdrive:", "--json")
    try:
        free = json.loads(r.stdout).get("free")
        return free / 1e9 if free is not None else None
    except Exception:
        return None


r = rc("mkdir", DRIVE_DIR)
if r.returncode != 0:
    raise RuntimeError("cannot write to Google Drive: refresh the Drive token and rerun `kaggle_chain.py creds` "
                       "(OAuth app in Testing mode: tokens expire after 7 days)")
rc("mkdir", f"{CHAIN_DIR}/runs")
RUN_ID = f"{datetime.now():%Y%m%d_%H%M}_{CHAIN['slot']}{CHAIN['gen']}"
print(f"Run {RUN_ID}: owner {OWNER}, mode {MODE}, chain {CHAIN}, channels {CHANNELS_FILE}, Drive {DRIVE_DIR}")
print(f"Drive free: {drive_free_gb() or '?'} GB")
'''

RUN = r'''from pathlib import Path

OUT = os.environ.get("CHAIN_OUT", "/kaggle/working/raw")   # CHAIN_OUT: chỉ để test trên máy
stop_at = T0 + RUN_HOURS * 3600
handoff_at = stop_at - HANDOFF_MIN * 60
stop_evt = threading.Event()        # STOP_NOW hoặc Drive gần đầy: dừng quay ngay
upload_lock = threading.Lock()
proc = {"p": None}
RUN = {"run_id": RUN_ID, "chain": CHAIN, "mode": MODE, "started": datetime.now().isoformat(timespec="seconds"),
       "stop_at": datetime.fromtimestamp(stop_at).isoformat(timespec="seconds"), "status": "starting",
       "uploaded": 0, "upload_errors": 0, "collector_restarts": 0, "handoff": None, "notes": []}


def save_run(status=None, note=None):
    if status:
        RUN["status"] = status
    if note:
        RUN["notes"].append(f"{datetime.now():%m-%d %H:%M} {note}")
        print(note, flush=True)
    RUN["updated"] = datetime.now().isoformat(timespec="seconds")
    # phiên đang quay (chưa có meta.json) và dung lượng, để `status` thấy kênh nào đang được quay
    RUN["recording_now"] = [f"{d.name}: {len(listed_parts(d))} parts done, "
                            f"{sum(f.stat().st_size for f in d.rglob('*') if f.is_file()) / 1e6:.0f} MB still on Kaggle"
                            for d in sorted(Path(OUT).glob("*")) if d.is_dir() and not (d / "meta.json").exists()]
    drive_write_json(f"{CHAIN_DIR}/runs/{RUN_ID}.json", RUN)


def why_not_continue():
    if drive_has(f"{CHAIN_DIR}/STOP") or drive_has(f"{CHAIN_DIR}/STOP_NOW"):
        return "STOP flag on Drive"
    if MAX_GEN and CHAIN["gen"] >= MAX_GEN:
        return f"MAX_GEN {MAX_GEN} reached"
    if UNTIL and datetime.now().strftime("%Y-%m-%d") > UNTIL:
        return f"past UNTIL {UNTIL}"
    free = drive_free_gb()
    if free is not None and free < MIN_FREE_GB:
        return f"Drive free {free:.0f} GB < {MIN_FREE_GB} GB"
    return None


def listed_parts(folder):
    """Mảnh đã ghi xong = có tên trong parts.csv (muxer segment chỉ ghi dòng khi đóng mảnh)."""
    csv_path = folder / "parts.csv"
    if not csv_path.exists():
        return []
    return [line.split(",")[0] for line in csv_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def upload_finished(small=True):
    """Phiên quay mảnh (có parts/): mỗi lần gọi chuyển các mảnh đã xong lên Drive; small=True thì chép thêm các
    file sự kiện (comments, viewers, engagement…, ghi đè bản trên Drive). Phiên xong (có meta.json, ghi sau cùng):
    chuyển hết rồi ghi meta.json, xoá khỏi Kaggle. Phiên kiểu cũ (một video.mp4): chuyển cả thư mục khi xong."""
    with upload_lock:
        for folder in sorted(p for p in Path(OUT).iterdir() if p.is_dir()):
            dest = f"{DRIVE_DIR}/{folder.name}"
            done = (folder / "meta.json").exists()
            parts = folder / "parts"
            if not parts.exists():
                if not done:
                    continue
                r = rc("move", str(folder), dest, "--delete-empty-src-dirs")
                ok = r.returncode == 0
            else:
                names = sorted(p.name for p in parts.glob("*.ts")) if done else \
                    [n for n in listed_parts(folder) if (parts / n).exists()]
                ok = True
                if names:
                    lst = folder.parent / f"_{folder.name}_move.txt"
                    lst.write_text("\n".join(names) + "\n", encoding="utf-8")
                    r = rc("move", str(parts), f"{dest}/parts", "--files-from", str(lst))
                    lst.unlink()
                    ok = r.returncode == 0
                    if ok:
                        RUN["parts_uploaded"] = RUN.get("parts_uploaded", 0) + len(names)
                if ok and (small or done):
                    r = rc("copy", str(folder), dest, "--exclude", "parts/**", "--exclude", "meta.json")
                    ok = r.returncode == 0
                if ok and done:
                    r = rc("copyto", str(folder / "meta.json"), f"{dest}/meta.json")
                    ok = r.returncode == 0
            if not ok:
                RUN["upload_errors"] += 1
                print("Upload failed, kept on Kaggle:", folder.name, r.stderr[-300:], flush=True)
            elif done:
                shutil.rmtree(folder, ignore_errors=True)
                RUN["uploaded"] += 1
                print("Uploaded:", folder.name, flush=True)


def stop_collector():
    p = proc["p"]
    if p is not None and p.poll() is None:
        p.send_signal(signal.SIGINT)   # collect_live.py dừng ffmpeg êm, remux, ghi meta.json


def watcher():
    """Mỗi phút: cờ STOP_NOW, Drive gần đầy; mỗi UPLOAD_EVERY_MIN phút: đẩy phiên đã xong, ghi nhật ký."""
    tick = 0
    while not stop_evt.wait(60):
        tick += 1
        if drive_has(f"{CHAIN_DIR}/STOP_NOW"):
            stop_evt.set()
            save_run(note="STOP_NOW flag: stopping recording")
            stop_collector()
            return
        upload_finished(small=False)   # mảnh video đã xong: lên Drive mỗi phút
        if tick % UPLOAD_EVERY_MIN == 0:
            free = drive_free_gb()
            if free is not None and free < MIN_FREE_GB:
                rc("touch", f"{CHAIN_DIR}/STOP")
                stop_evt.set()
                save_run(note=f"Drive free {free:.0f} GB < {MIN_FREE_GB} GB: wrote STOP, stopping recording")
                stop_collector()
                return
            upload_finished()
            save_run()


def push_successor():
    nxt = "b" if CHAIN["slot"] == "a" else "a"
    nb = json.load(open(NB_SRC, encoding="utf-8"))
    new_chain = {"slot": nxt, "gen": CHAIN["gen"] + 1, "prev_run": RUN_ID}
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        text = "".join(c["source"])
        text, n1 = re.subn(r"^CHAIN = .*$", f"CHAIN = {new_chain!r}", text, count=1, flags=re.M)
        text, n2 = re.subn(r'^MODE = "\w+"', f'MODE = "{MODE}"', text, count=1, flags=re.M)
        if n1:
            c["source"] = text.splitlines(keepends=True)
            break
    else:
        raise RuntimeError("CHAIN line not found in notebook source")
    stage = Path(tempfile.gettempdir()) / "chain_push"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    name = f"{KERNELS[nxt]}.ipynb"
    (stage / name).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    meta = {"id": f"{OWNER}/{KERNELS[nxt]}", "title": KERNELS[nxt], "code_file": name, "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": True, "dataset_sources": [f"{OWNER}/{CODE_DATASET}", f"{OWNER}/{CREDS_DATASET}"],
            "competition_sources": [], "kernel_sources": [], "model_sources": []}
    (stage / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    r = subprocess.run([KAGGLE, "kernels", "push", "-p", str(stage)], env=KAGGLE_ENV, capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip()
    if r.returncode != 0 or "error" in out.lower():
        raise RuntimeError(f"kaggle kernels push failed: {out[-300:]}")
    return f"{OWNER}/{KERNELS[nxt]} gen {new_chain['gen']}"


def handoff():
    while time.time() < handoff_at:
        if stop_evt.wait(max(0.1, min(30, handoff_at - time.time()))):
            return
    reason = why_not_continue()
    if reason:
        RUN["handoff"] = f"skipped: {reason}"
        save_run(note=f"No successor: {reason}")
        return
    for attempt in range(1, 4):
        try:
            RUN["handoff"] = f"pushed {push_successor()}"
            save_run(note=f"Handoff: {RUN['handoff']}")
            return
        except Exception as ex:
            save_run(note=f"Handoff attempt {attempt} failed: {ex}")
            if stop_evt.wait(120):
                return
    RUN["handoff"] = "failed"
    save_run(status="handoff_failed")


def wait_baton():
    if not CHAIN.get("prev_run"):
        return
    save_run(status="waiting_baton")
    deadline = time.time() + BATON_WAIT_MIN * 60
    while time.time() < deadline:
        baton = drive_read_json(f"{CHAIN_DIR}/baton.json") or {}
        if baton.get("released_by") == CHAIN["prev_run"]:
            save_run(note=f"Baton released by {CHAIN['prev_run']}")
            return
        if drive_has(f"{CHAIN_DIR}/STOP_NOW"):
            stop_evt.set()
            return
        time.sleep(30)
    save_run(note=f"No baton from {CHAIN['prev_run']} after {BATON_WAIT_MIN} min: starting anyway")


def collector_loop():
    """Chạy collect_live.py tới stop_at; chết sớm thì chạy lại sau 1 phút."""
    while not stop_evt.is_set():
        left_h = (stop_at - time.time()) / 3600
        if left_h * 3600 < 5:
            return
        p = subprocess.Popen([sys.executable, SCRIPT, "--channels", CHANNELS, "--out", OUT, "--quality", QUALITY,
                              "--max-concurrent", str(MAX_CONCURRENT), "--max-hours", str(MAX_HOURS),
                              "--check-gap", str(CHECK_GAP), "--stop-after-hours", f"{left_h:.3f}",
                              "--chunk-seconds", str(CHUNK_SECONDS)],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                             errors="replace")
        proc["p"] = p
        for line in p.stdout:
            print(line, end="", flush=True)
        code = p.wait()
        if stop_evt.is_set() or time.time() > stop_at - 120:
            return
        RUN["collector_restarts"] += 1
        save_run(note=f"collect_live.py exited early (code {code}), restarting in 60 s")
        if stop_evt.wait(60):
            return


'''

MAIN = r'''Path(OUT).mkdir(parents=True, exist_ok=True)
wait_baton()
save_run(status="recording")
threading.Thread(target=watcher, daemon=True).start()
threading.Thread(target=handoff, daemon=True).start()
try:
    if not stop_evt.is_set():
        collector_loop()
finally:
    stop_evt.set()
    # gậy: phiên sau (đang chờ) quay tiếp ngay; đẩy nốt lên Drive không đụng tới việc quay
    drive_write_json(f"{CHAIN_DIR}/baton.json",
                     {"released_by": RUN_ID, "at": datetime.now().isoformat(timespec="seconds")})
    upload_finished()
    left = sorted(p.name for p in Path(OUT).iterdir())
    save_run(status="done", note=f"Done; left on Kaggle (not uploaded): {left or 'none'}")
'''


def cell(kind: str, text: str) -> dict:
    c = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def kaggle_cli_version() -> str:
    try:
        from importlib.metadata import version
        return version("kaggle")
    except Exception:
        return "2.2.5"


def build_notebook(chain: dict, mode: str) -> dict:
    sub = {"@CHAIN@": repr(chain), "@MODE@": mode, "@KERNELS@": repr(KERNELS), "@CODE_DATASET@": CODE_DATASET,
           "@CREDS_DATASET@": CREDS_DATASET, "@CHAIN_DIR@": CHAIN_DIR, "@CREDS_FILE@": CREDS_FILE,
           "@KAGGLE_VERSION@": kaggle_cli_version()}

    def fill(text: str) -> str:
        for k, v in sub.items():
            text = text.replace(k, v)
        return text
    cells = [cell("markdown", INTRO), cell("code", fill(CONFIG)), cell("code", fill(SETUP)), cell("code", fill(RUN)),
             cell("code", fill(MAIN))]
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i}"
    return {"cells": cells,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def write_notebook(path: Path, chain: dict, mode: str) -> None:
    path.write_text(json.dumps(build_notebook(chain, mode), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def cmd_notebook(args) -> None:
    write_notebook(NOTEBOOK, {"slot": "a", "gen": 1, "prev_run": None}, "full")
    print(f"Wrote {NOTEBOOK.relative_to(ROOT)}")


# ------------------------------------------------------------------------------------------------ rclone, Drive

_RCLONE: list[str] = []


def rclone_config(args) -> list[str]:
    """Lệnh rclone kèm --config nếu cần: tự tìm file thấy được remote gdrive (terminal chạy trong app dạng MSIX
    trên Windows ghi rclone.conf vào LocalCache của app đó, terminal khác không thấy nếu không chỉ đường dẫn)."""
    if _RCLONE:
        return _RCLONE
    exe = shutil.which("rclone")
    if not exe:
        sys.exit("rclone not found on PATH")
    cands = [args.rclone_config, os.environ.get("RCLONE_CONFIG"), None,
             *glob.glob(os.path.expandvars(r"%LOCALAPPDATA%\Packages\*\LocalCache\Roaming\rclone\rclone.conf"))]
    for c in cands:
        opt = ["--config", c] if c else []
        r = subprocess.run([exe, *opt, "listremotes"], capture_output=True, text=True)
        if r.returncode == 0 and "gdrive:" in r.stdout.split():
            _RCLONE.extend([exe, *opt])
            return _RCLONE
    sys.exit("No rclone config with remote 'gdrive' found: pass --rclone-config <path to rclone.conf>")


def rclone(args, *cmd: str, check: bool = True) -> subprocess.CompletedProcess:
    r = subprocess.run([*rclone_config(args), *cmd], capture_output=True, text=True, encoding="utf-8")
    if check and r.returncode != 0:
        sys.exit(f"rclone {cmd[0]} failed: {r.stderr.strip()[-300:]}")
    return r


def drive_json(args, path: str):
    r = rclone(args, "cat", path, check=False)
    try:
        return json.loads(r.stdout) if r.returncode == 0 and r.stdout.strip() else None
    except json.JSONDecodeError:
        return None


# ------------------------------------------------------------------------------------------------ lệnh

def upload_dataset(slug: str, files: dict[str, bytes | Path], message: str, secret: bool = False) -> None:
    """Tạo hoặc lên version dataset riêng tư từ các file phẳng. Khoá thì ghi vào thư mục tạm rồi xoá ngay."""
    dataset = kaggle_run.ref(slug)
    stage = Path(tempfile.mkdtemp(prefix="liveclip_")) if secret else STAGE / slug
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    try:
        for name, src in files.items():
            if isinstance(src, Path):
                shutil.copy2(src, stage / name)
            else:
                (stage / name).write_bytes(src)
        meta = {"title": slug, "id": dataset, "licenses": [{"name": "unknown"}]}
        (stage / "dataset-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        if kaggle_run.dataset_exists(dataset):
            print(f"New version of private dataset {dataset}")
            kaggle_run.kaggle("datasets", "version", "-p", str(stage), "-r", "skip", "-m", message)
        else:
            print(f"Creating private dataset {dataset}")
            kaggle_run.kaggle("datasets", "create", "-p", str(stage), "-r", "skip")
    finally:
        if secret:
            shutil.rmtree(stage, ignore_errors=True)
    kaggle_run.wait_dataset(dataset)


def token_owner(token: str) -> str | None:
    """Tên tài khoản của token khi CLI KHÔNG được dùng đăng nhập OAuth trên máy (giống trong notebook Kaggle)."""
    with tempfile.TemporaryDirectory() as home:
        env = {**os.environ, "HOME": home, "USERPROFILE": home, "KAGGLE_API_TOKEN": token,
               "KAGGLE_CONFIG_DIR": home, "PYTHONIOENCODING": "utf-8"}
        exe = shutil.which("kaggle", path=str(Path(sys.executable).parent)) or "kaggle"
        r = subprocess.run([exe, "config", "view"], env=env, capture_output=True, text=True, encoding="utf-8")
    m = re.search(r"username:\s*(\S+)", r.stdout)
    return m.group(1) if m and "OAUTH" not in r.stdout else None


def cmd_creds(args) -> None:
    r = rclone(args, "config", "show", "gdrive")
    cfg = configparser.ConfigParser(interpolation=None)
    cfg.read_string(r.stdout)
    if not cfg.has_section("gdrive") or not cfg["gdrive"].get("token"):
        sys.exit("rclone remote 'gdrive' has no token: run `rclone config reconnect gdrive:` first")
    g = cfg["gdrive"]
    salt = os.environ.get("LIVECLIP_SALT") or ""
    if not salt:
        salt_file = HERE / ".salt"
        if not salt_file.exists():
            sys.exit("No LIVECLIP_SALT env var and no collect/.salt: set LIVECLIP_SALT (the team's shared salt)")
        salt = salt_file.read_text(encoding="utf-8").strip()
        print("Salt taken from collect/.salt; it must match the LIVECLIP_SALT secret used on Kaggle before, "
              "otherwise user hashes of the new sessions will not match the old ones")
    owner = kaggle_run.owner()
    # Cần token API tạo ở kaggle.com/settings/api ("Generate New Token"). Đăng nhập kiểu OAuth (`kaggle auth login`)
    # để lại ~/.kaggle/access_token chỉ sống ~1 giờ; token sinh từ OAuth cũng không dùng độc lập được (thử 25/11).
    token_file = Path(args.kaggle_token or "~/.kaggle/access_token").expanduser()
    if not token_file.exists():
        sys.exit(f"Kaggle API token file not found: {token_file}")
    kaggle_token = token_file.read_text(encoding="utf-8-sig").strip()
    who = token_owner(kaggle_token)
    if who != owner:
        sys.exit(f"{token_file} does not work without the local OAuth login (user {who!r}, expected {owner!r}). "
                 f"Log in to kaggle.com as {owner}, Settings → API → Generate New Token, save it to a file outside the "
                 "repo and pass it with `creds --kaggle-token <file>`")
    print(f"Kaggle token checked without OAuth fallback: user {who}")
    creds = {"owner": owner, "salt": salt, "kaggle_token": kaggle_token,
             "gdrive": {"token": g.get("token"), "client_id": g.get("client_id", ""),
                        "client_secret": g.get("client_secret", "")},
             "made": datetime.now().isoformat(timespec="seconds")}
    upload_dataset(CREDS_DATASET, {CREDS_FILE: json.dumps(creds).encode("utf-8")},
                   f"credentials {datetime.now():%Y-%m-%d %H:%M}", secret=True)
    try:
        expiry = json.loads(g.get("token")).get("expiry", "?")
    except Exception:
        expiry = "?"
    print(f"Done (owner {owner}). Drive access token expiry {expiry}; the refresh token of an OAuth app in "
          "'Testing' mode dies after 7 days: rerun `rclone config reconnect gdrive:` + `kaggle_chain.py creds` "
          "before that, or publish the OAuth app.")


def cmd_code(args) -> None:
    cmd_notebook(args)
    missing = [f for f in CODE_FILES if not (HERE / f).exists()]
    if missing:
        sys.exit(f"Missing files in collect/: {missing}")
    head = kaggle_run.git("rev-parse", "--short", "HEAD").strip()
    dirty = kaggle_run.git("status", "--porcelain", "collect").strip()
    upload_dataset(CODE_DATASET, {f: HERE / f for f in CODE_FILES},
                   f"git {head}{' + uncommitted' if dirty else ''}, {datetime.now():%Y-%m-%d %H:%M}")
    print(f"Uploaded {len(CODE_FILES)} files: {', '.join(CODE_FILES)}")


def push_kernel(slot: str, chain: dict, mode: str) -> str:
    owner = kaggle_run.owner()
    kernel = f"{owner}/{KERNELS[slot]}"
    stage = STAGE / f"kernel_{slot}"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    name = f"{KERNELS[slot]}.ipynb"
    write_notebook(stage / name, chain, mode)
    meta = {"id": kernel, "title": KERNELS[slot], "code_file": name, "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": True, "dataset_sources": [f"{owner}/{CODE_DATASET}", f"{owner}/{CREDS_DATASET}"],
            "competition_sources": [], "kernel_sources": [], "model_sources": []}
    (stage / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    kaggle_run.kaggle("kernels", "push", "-p", str(stage))
    return kernel


def cmd_start(args) -> None:
    owner = kaggle_run.owner()
    for slot, slug in KERNELS.items():
        st = kaggle_run.kernel_status(f"{owner}/{slug}")
        if st in ("running", "queued") and not args.force:
            sys.exit(f"{owner}/{slug} is {st}: the chain is already running (use `stop`, or --force)")
    chain_dir = "gdrive:LiveClip/chain_test" if args.mode == "test" else CHAIN_DIR
    for flag in ("STOP", "STOP_NOW"):
        rclone(args, "deletefile", f"{chain_dir}/{flag}", check=False)
    kernel = push_kernel("a", {"slot": "a", "gen": 1, "prev_run": None}, args.mode)
    print(f"Started {kernel} (gen 1, mode {args.mode}): https://www.kaggle.com/code/{kernel}")
    print("Check with `python collect/kaggle_chain.py status` in a few minutes")


def cmd_status(args) -> None:
    owner = kaggle_run.owner()
    for slug in KERNELS.values():
        st = kaggle_run.kernel_status(f"{owner}/{slug}")
        print(f"{owner}/{slug}: {'not created yet' if 'denied' in st or 'not found' in st else st}")
    chain_dir = "gdrive:LiveClip/chain_test" if args.mode == "test" else CHAIN_DIR
    flags = [f for f in ("STOP", "STOP_NOW") if rclone(args, "lsf", f"{chain_dir}/{f}", check=False).stdout.strip()]
    print(f"Flags on Drive ({chain_dir}): {', '.join(flags) or 'none'}")
    print(f"Baton: {drive_json(args, f'{chain_dir}/baton.json')}")
    runs = sorted(rclone(args, "lsf", f"{chain_dir}/runs", check=False).stdout.split())[-args.n:]
    for name in runs:
        r = drive_json(args, f"{chain_dir}/runs/{name}") or {}
        print(f"\n{name}: {r.get('status')}, updated {r.get('updated')}, stop_at {r.get('stop_at')}, "
              f"uploaded {r.get('uploaded')}, upload errors {r.get('upload_errors')}, "
              f"restarts {r.get('collector_restarts')}, handoff {r.get('handoff')}")
        if r.get("recording_now"):
            print(f"    recording now: {', '.join(r['recording_now'])}")
        for note in (r.get("notes") or [])[-5:]:
            print(f"    {note}")


def cmd_stop(args) -> None:
    chain_dir = "gdrive:LiveClip/chain_test" if args.mode == "test" else CHAIN_DIR
    rclone(args, "touch", f"{chain_dir}/STOP")
    if args.now:
        rclone(args, "touch", f"{chain_dir}/STOP_NOW")
    print(f"Wrote {chain_dir}/STOP" + (" and STOP_NOW (recording stops within ~1 min)" if args.now else
                                         " (the running session finishes, no successor is started)"))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--token-file", help="Kaggle API token file of the account to use (default ~/.kaggle)")
    ap.add_argument("--rclone-config", default=None, help="rclone.conf with remote gdrive (auto-detected)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("notebook")
    p = sub.add_parser("creds")
    p.add_argument("--kaggle-token", default=None, help="file with a Kaggle API token (kaggle.com/settings/api) of the "
                   "same account; default: --token-file, else ~/.kaggle/access_token")
    sub.add_parser("code")
    p = sub.add_parser("start")
    p.add_argument("--mode", default="full", choices=["full", "test"])
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("status")
    p.add_argument("--mode", default="full", choices=["full", "test"])
    p.add_argument("--n", type=int, default=3, help="number of latest runs to show")
    p = sub.add_parser("stop")
    p.add_argument("--mode", default="full", choices=["full", "test"])
    p.add_argument("--now", action="store_true")
    args = ap.parse_args()
    if args.token_file:
        kaggle_run.TOKEN_FILE = str(Path(args.token_file).expanduser())
        if args.cmd == "creds" and not args.kaggle_token:
            args.kaggle_token = args.token_file
    {"notebook": cmd_notebook, "creds": cmd_creds, "code": cmd_code, "start": cmd_start, "status": cmd_status,
     "stop": cmd_stop}[args.cmd](args)


if __name__ == "__main__":
    main()
