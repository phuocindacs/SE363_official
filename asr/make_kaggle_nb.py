"""
Sinh notebook Kaggle chạy ASR từ asr/plan.csv: mỗi notebook nhận SHARDS_PER_NB phần của plan, mỗi GPU
chạy một phần. Plan 4 phần → kaggle_asr_1.ipynb (phần 0, 1) và kaggle_asr_2.ipynb (phần 2, 3), mỗi
tài khoản Kaggle chạy một notebook.

    python asr/make_kaggle_nb.py

Sửa notebook thì sửa file này rồi chạy lại, đừng sửa tay file .ipynb.
"""

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHARDS_PER_NB = 2  # Kaggle "GPU T4 x2": mỗi GPU một phần

INTRO = """\
# ASR PhoWhisper trên Kaggle → transcript.json trên Google Drive (notebook {nb}/{total}: phần {shards})

Notebook chạy `asr/transcribe.py` cho các phiên thuộc phần {shards} của `asr/plan.csv` ({sessions} phiên, \
{hours:.1f} giờ audio). Mỗi GPU một phần: tải video từ Drive, VAD, PhoWhisper-large, rồi ghi \
`transcript.json` vào thư mục phiên trên Drive. Bản sao transcript nằm trong output Kaggle \
(`/kaggle/working/transcripts`). Phiên đã có `transcript.json` thì bỏ qua, nên chạy lại bao nhiêu lần cũng được.

**Chuẩn bị một lần cho mỗi tài khoản Kaggle:**

1. Panel bên phải → **Settings → Accelerator: GPU T4 x2**, **Internet: On** (cần xác minh số điện thoại).
2. **Add-ons → Secrets**, thêm và tick dùng cho notebook này (giống notebook thu thập):
   - `GDRIVE_TOKEN`: dòng JSON sau `token = ` khi chạy `rclone config show gdrive`.
   - `GDRIVE_CLIENT_ID`, `GDRIVE_CLIENT_SECRET`: client id riêng dùng lúc `rclone config`.
   - `GITHUB_TOKEN` (không bắt buộc): token đọc được repo. Không có thì upload thư mục `asr/` \
(`transcribe.py` + `plan.csv`) thành một Kaggle Dataset rồi **Add Input**.

**Chạy thử:** để `MODE = "test"` rồi chạy từng cell: chép lời 5 phút đầu của một phiên trên GPU, in tốc độ, \
không ghi lên Drive. **Chạy thật:** đổi `MODE = "full"` → **Save Version → Save & Run All**. \
Notebook không bắt đầu phiên mới sau `STOP_AFTER_HOURS` giờ."""

CONFIG = """\
# ===== Cấu hình =====
MODE = "test"              # "test": đo tốc độ trên 5 phút audio, không ghi Drive; "full": chạy hết các phần bên dưới
SHARDS = {shards}           # các phần của asr/plan.csv mà notebook này chạy, mỗi GPU một phần
STOP_AFTER_HOURS = 11      # để dưới giới hạn 12 giờ một phiên của Kaggle
MODEL = "vinai/PhoWhisper-large"
BATCH_SIZE = 16            # số đoạn chép lời cùng lúc trên một GPU; hết bộ nhớ GPU thì giảm
DRIVE_DIR = "gdrive:LiveClip/raw"
KEEP = "/kaggle/working/transcripts"  # bản sao transcript trong output Kaggle
REPO = "vanductan-NLT/SE363"
BRANCH = "kaggle"          # nhánh có asr/transcribe.py và asr/plan.csv"""

INSTALL = """\
# Ghim phiên bản để transcript các lần chạy giống nhau (guideline: transcript phải freeze)
!pip install -q transformers==5.21.0 silero-vad==6.2.3

import glob, json, os, shutil, stat, subprocess, sys, threading, urllib.request, zipfile

# rclone: tải bản build chính thức, không cần quyền root.
# downloads.rclone.org trả 403 với User-Agent mặc định của urllib nên phải đặt User-Agent;
# lỗi thì lấy bản cố định trên GitHub Releases.
RCLONE_URLS = [
    "https://downloads.rclone.org/rclone-current-linux-amd64.zip",
    "https://github.com/rclone/rclone/releases/download/v1.75.2/rclone-v1.75.2-linux-amd64.zip",
]
for url in RCLONE_URLS:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp, open("/tmp/rclone.zip", "wb") as f:
            shutil.copyfileobj(resp, f)
        break
    except Exception as ex:
        print("Tải rclone lỗi:", url, ex)
else:
    raise RuntimeError("Không tải được rclone")
shutil.rmtree("/tmp/rclone", ignore_errors=True)
with zipfile.ZipFile("/tmp/rclone.zip") as z:
    z.extractall("/tmp/rclone")
RCLONE = glob.glob("/tmp/rclone/rclone-*-linux-amd64/rclone")[0]
os.chmod(RCLONE, os.stat(RCLONE).st_mode | stat.S_IEXEC)
os.environ["PATH"] = os.path.dirname(RCLONE) + os.pathsep + os.environ["PATH"]  # transcribe.py gọi rclone theo PATH
print(subprocess.run(["rclone", "version"], capture_output=True, text=True).stdout.splitlines()[0])

import torch
N_GPU = torch.cuda.device_count()
print("GPU:", [torch.cuda.get_device_name(i) for i in range(N_GPU)] or "KHÔNG CÓ")
if not N_GPU:
    raise RuntimeError("Chưa bật GPU: Settings → Accelerator → GPU T4 x2")"""

SETUP = """\
from kaggle_secrets import UserSecretsClient

_secrets = UserSecretsClient()


def secret(name):
    try:
        return _secrets.get_secret(name)
    except Exception:
        return None


def run(*cmd, env=None, prefix=""):
    \"\"\"Chạy lệnh, in log ra notebook theo thời gian thực, trả về tiến trình (chưa chờ).\"\"\"
    proc = subprocess.Popen([str(c) for c in cmd], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace")

    def pump():
        for line in proc.stdout:
            print(prefix + line, end="", flush=True)

    proc.pump = threading.Thread(target=pump, daemon=True)
    proc.pump.start()
    return proc


def wait(*procs):
    for p in procs:
        p.wait()
        p.pump.join()
    return [p.returncode for p in procs]


# --- Lấy code: clone repo bằng token, không có thì tìm trong Input (Kaggle Dataset) ---
token = secret("GITHUB_TOKEN")
if token:
    shutil.rmtree("/tmp/SE363", ignore_errors=True)
    r = subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", BRANCH,
                        f"https://{token}@github.com/{REPO}.git", "/tmp/SE363"],
                       capture_output=True, text=True)
    if r.returncode != 0:  # không in lệnh/stderr vì có thể chứa token
        raise RuntimeError("Clone repo lỗi: kiểm tra GITHUB_TOKEN có quyền đọc repo và nhánh BRANCH")
    SCRIPT = "/tmp/SE363/asr/transcribe.py"
else:
    found = glob.glob("/kaggle/input/**/transcribe.py", recursive=True)
    if not found:
        raise RuntimeError("Không có GITHUB_TOKEN và không thấy transcribe.py trong Input")
    SCRIPT = found[0]
PLAN = os.path.join(os.path.dirname(SCRIPT), "plan.csv")
if not os.path.exists(PLAN):
    raise RuntimeError("Không thấy plan.csv cạnh transcribe.py (nhớ upload vào Dataset)")
os.environ["PYTHONUNBUFFERED"] = "1"

# --- rclone đọc cấu hình remote "gdrive" từ biến môi trường: token không bị ghi vào /kaggle/working ---
drive_token = secret("GDRIVE_TOKEN")
if not drive_token:
    raise RuntimeError("Chưa có secret GDRIVE_TOKEN")
os.environ["RCLONE_CONFIG_GDRIVE_TYPE"] = "drive"
os.environ["RCLONE_CONFIG_GDRIVE_SCOPE"] = "drive.file"
os.environ["RCLONE_CONFIG_GDRIVE_TOKEN"] = drive_token.strip()
# Token tạo bằng client id riêng thì phải làm mới bằng đúng client đó; bỏ trống = client chung của rclone
for name in ("CLIENT_ID", "CLIENT_SECRET"):
    if secret(f"GDRIVE_{name}"):
        os.environ[f"RCLONE_CONFIG_GDRIVE_{name}"] = secret(f"GDRIVE_{name}").strip()

r = subprocess.run(["rclone", "lsf", DRIVE_DIR, "--dirs-only"], capture_output=True, text=True)
if r.returncode != 0:
    raise RuntimeError("Không đọc được Google Drive, kiểm tra GDRIVE_TOKEN: " + r.stderr[-300:])
print("Script:", SCRIPT)
print("Drive OK:", DRIVE_DIR, f"({len(r.stdout.split())} thư mục phiên)")"""

TEST_MD = """\
## Chạy thử

Chép lời 5 phút đầu của phiên đầu tiên (chưa có transcript) thuộc phần `SHARDS[0]` trên GPU 0, in tốc độ \
(x lần thời gian thực). Không ghi gì lên Drive; bản thử nằm ở `/kaggle/working/test_transcripts`. \
Mở file đó xem chữ có ổn không trước khi chạy thật."""

TEST = """\
if MODE == "test":
    wait(run(sys.executable, SCRIPT, "run", DRIVE_DIR, "--plan", PLAN, "--shard", SHARDS[0], "--model", MODEL,
             "--batch-size", BATCH_SIZE, "--test-minutes", 5, "--work", "/tmp/asr_test",
             "--keep", "/kaggle/working/test_transcripts"))
    for path in glob.glob("/kaggle/working/test_transcripts/*.json"):
        data = json.load(open(path, encoding="utf-8"))
        for u in data["utterances"][:15]:
            print(f"{u['start']:7.1f}-{u['end']:7.1f}  {u['text']}")
else:
    print('MODE = "full": bỏ qua chạy thử.')"""

FULL_MD = """\
## Chạy thật

Chỉ chạy khi `MODE = "full"`. Mỗi GPU chạy một tiến trình riêng với các phần của nó (chỉ có 1 GPU thì một \
tiến trình chạy lần lượt mọi phần). Log mỗi dòng có tiền tố `[gpuN]`."""

FULL = """\
if MODE == "full":
    procs = []
    for g in range(N_GPU):
        mine = SHARDS[g::N_GPU]
        if not mine:
            continue
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(g)}
        procs.append(run(sys.executable, SCRIPT, "run", DRIVE_DIR, "--plan", PLAN,
                         "--shard", ",".join(map(str, mine)), "--model", MODEL, "--batch-size", BATCH_SIZE,
                         "--stop-after-hours", STOP_AFTER_HOURS, "--work", f"/tmp/asr{g}", "--keep", KEEP,
                         env=env, prefix=f"[gpu{g}] "))
    print("Mã thoát:", wait(*procs))
    print("Transcript trong output Kaggle:", len(glob.glob(f"{KEEP}/*.json")))
else:
    print('MODE = "test": bỏ qua. Đổi MODE = "full" rồi Save Version để chạy thật.')"""


def cell(kind: str, text: str) -> dict:
    lines = text.splitlines(keepends=True)
    c = {"cell_type": kind, "metadata": {}, "source": lines}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    with (HERE / "plan.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    n_shards = max(int(r["shard"]) for r in rows) + 1
    groups = [list(range(k, min(k + SHARDS_PER_NB, n_shards))) for k in range(0, n_shards, SHARDS_PER_NB)]
    for nb, shards in enumerate(groups, 1):
        mine = [r for r in rows if int(r["shard"]) in shards]
        info = dict(nb=nb, total=len(groups), shards=", ".join(map(str, shards)), sessions=len(mine),
                    hours=sum(float(r["hours"]) for r in mine))
        cells = [
            cell("markdown", INTRO.format(**info)),
            cell("code", CONFIG.format(shards=shards)),
            cell("code", INSTALL),
            cell("code", SETUP),
            cell("markdown", TEST_MD),
            cell("code", TEST),
            cell("markdown", FULL_MD),
            cell("code", FULL),
        ]
        for i, c in enumerate(cells):
            c["id"] = f"cell-{i}"  # nbformat 4.5 bắt buộc có id
        notebook = {
            "cells": cells,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        out = HERE / f"kaggle_asr_{nb}.ipynb"
        out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"{out.name}: phần {info['shards']}, {info['sessions']} phiên, {info['hours']:.1f} giờ")
    # plan đợt sau ít phần hơn thì notebook cũ thừa ra trỏ vào phần không còn trong plan
    for old in HERE.glob("kaggle_asr_*.ipynb"):
        if int(old.stem.rsplit("_", 1)[1]) > len(groups):
            old.unlink()
            print(f"Xoá {old.name} (plan chỉ còn {len(groups)} notebook)")


if __name__ == "__main__":
    main()
