"""
Sinh notebook Kaggle thử cắt câu theo nghĩa: asr/kaggle_reseg.ipynb.

    python asr/make_reseg_nb.py

Notebook chạy asr/resegment.py trên GPU cho các phiên trong SESSIONS (mặc định 2 phiên mẫu, mỗi GPU một phiên):
`words` (PhoWhisper kèm mốc giờ từng từ, trong cửa sổ gán nhãn 40 phút) rồi `split` (vibert-capu thêm dấu câu,
cắt câu), rồi đẩy words.json, punct.json, sentences.json lên gdrive:LiveClip/reseg/<phiên>/.
Trên máy: kéo về data/reseg, chạy lại `split` (dùng lại punct.json, không cần model) và `transfer`.
Sửa notebook thì sửa file này rồi chạy lại, đừng sửa tay file .ipynb.
"""

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Phiên → giờ bắt đầu cửa sổ gán nhãn (giống file Excel đã xuất: cocoon 0:03:00–0:43:00, concung 0:12:00–0:52:00).
# Cocoon có 2 bản nhãn độc lập (Daniel, member_2) nên là phiên chính; concung để xem phiên đổi món nhanh.
SESSIONS = {
    "tt_cocoon.vietnam_20261025_0636": "0:03:00",
    "tt_concungofficial_20261027_0805": "0:12:00",
}

INTRO = """\
# Thử cắt câu theo nghĩa: PhoWhisper mốc giờ từng từ + thêm dấu câu → Google Drive

`transcript.json` hiện cắt dòng theo khoảng lặng (Silero VAD), nên khoảng 17% dòng chứa 2 ý (đo tay trên \
cocoon_0636). Notebook này chạy `asr/resegment.py` cho {n} phiên, trong cửa sổ gán nhãn {minutes} phút:

1. `words`: cùng audio và cùng VAD như `transcribe.py`, nhưng PhoWhisper-large trả kèm mốc giờ từng từ.
2. `split`: `vibert-capu` đoán dấu câu sau từng từ, cắt câu sau `. ? !` hoặc ở chỗ lặng ≥ 1 giây.

Kết quả (`words.json`, `punct.json`, `sentences.json`) đẩy lên `gdrive:LiveClip/reseg/<phiên>/`. \
Không đụng tới `transcript.json`.

**Chuẩn bị** giống notebook ASR (cùng tài khoản thì dùng lại được secret):

1. Panel bên phải → **Settings → Accelerator: GPU T4 x2**, **Internet: On**.
2. **Add-ons → Secrets**: `GDRIVE_TOKEN`, `GDRIVE_CLIENT_ID`, `GDRIVE_CLIENT_SECRET`, và `GITHUB_TOKEN`. Không có \
`GITHUB_TOKEN` thì upload cả repo thành một Kaggle Dataset rồi **Add Input** (cần `asr/`).

**Chạy thử:** để `MODE = "test"` rồi chạy từng cell: lấy 2 phút đầu cửa sổ của phiên đầu, in các từ kèm mốc giờ, \
các câu mới và độ giống chữ so với `transcript.json`, không ghi Drive. Xem dòng "đoạn không có mốc giờ từng từ": \
gần bằng số đoạn VAD là mốc giờ từng từ hỏng (câu sẽ cắt theo giờ chia đều, kém tin cậy). \
**Chạy thật:** đổi `MODE = "full"` → **Save Version → Save & Run All**."""

CONFIG = """\
# ===== Cấu hình =====
MODE = "test"              # "test": 2 phút đầu cửa sổ của phiên đầu, không ghi Drive; "full": cả cửa sổ mọi phiên
SESSIONS = {sessions}
MINUTES = 40               # độ dài cửa sổ (phút), giống cửa sổ gán nhãn
MODEL = "vinai/PhoWhisper-large"      # giống transcript.json
PUNCT_MODEL = "leakless/vibert-capu"  # GECToR viBERT thêm dấu câu (cc-by-sa-4.0)
BATCH_SIZE = 2             # số đoạn VAD chép lời cùng lúc. Mốc giờ từng từ tốn bộ nhớ hơn ASR thường nhiều
                           # (16 hết bộ nhớ T4, 6/11). Hết bộ nhớ thì script tự giảm còn 1, không cần sửa tay
CODE_VERSION = "{version}"  # bản asr/resegment.py notebook này cần; khác thì dừng ở cell kết nối
DRIVE_DIR = "gdrive:LiveClip/raw"
OUT_DRIVE = "gdrive:LiveClip/reseg"
KEEP = "/kaggle/working/reseg"        # bản sao kết quả trong output Kaggle
REPO = "vanductan-NLT/SE363"
BRANCH = "kaggle"          # nhánh có asr/resegment.py"""

INSTALL = """\
# Ghim phiên bản giống notebook ASR
!pip install -q transformers==5.21.0 silero-vad==6.2.3

import difflib, glob, json, os, re, shutil, stat, subprocess, sys, threading, urllib.request, zipfile

# rclone: tải bản build chính thức (đặt User-Agent vì downloads.rclone.org trả 403 với urllib mặc định)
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


# --- Lấy code: clone repo bằng token, không có thì tìm trong Input (Kaggle Dataset chứa cả repo) ---
token = secret("GITHUB_TOKEN")
CODE = "/tmp/SE363"  # resegment.py ghi kết quả vào <repo>/data/reseg nên phải là chỗ ghi được
shutil.rmtree(CODE, ignore_errors=True)
if token:
    r = subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", BRANCH,
                        f"https://{token}@github.com/{REPO}.git", CODE],
                       capture_output=True, text=True)
    if r.returncode != 0:  # không in lệnh/stderr vì có thể chứa token
        raise RuntimeError("Clone repo lỗi: kiểm tra GITHUB_TOKEN có quyền đọc repo và nhánh BRANCH")
else:
    found = glob.glob("/kaggle/input/**/asr/resegment.py", recursive=True)
    if not found:
        raise RuntimeError("Không có GITHUB_TOKEN và không thấy asr/resegment.py trong Input")
    shutil.copytree(os.path.dirname(os.path.dirname(found[0])), CODE)
RESEG = f"{CODE}/asr/resegment.py"
if not os.path.exists(RESEG):
    raise RuntimeError(f"Nhánh {BRANCH} chưa có asr/resegment.py: commit + push trước")
_found = re.search(r'^VERSION = "([^"]+)"', open(RESEG, encoding="utf-8").read(), re.M)
_found = _found.group(1) if _found else "bản cũ, không có VERSION"
if _found != CODE_VERSION:
    raise RuntimeError(
        f"asr/resegment.py đang là {_found}, notebook cần {CODE_VERSION}. Dùng Kaggle Dataset: tạo New Version với "
        "zip mới, rồi trong panel Input bấm vào dataset → chọn version mới nhất (Kaggle không tự đổi). "
        "Dùng GITHUB_TOKEN: push code mới lên nhánh BRANCH.")
print("resegment.py:", _found)
OUT_LOCAL = f"{CODE}/data/reseg"
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # bớt phân mảnh bộ nhớ GPU (gợi ý trong lỗi 6/11)

# --- rclone đọc cấu hình remote "gdrive" từ biến môi trường: token không bị ghi vào /kaggle/working ---
drive_token = secret("GDRIVE_TOKEN")
if not drive_token:
    raise RuntimeError("Chưa có secret GDRIVE_TOKEN")
os.environ["RCLONE_CONFIG_GDRIVE_TYPE"] = "drive"
os.environ["RCLONE_CONFIG_GDRIVE_SCOPE"] = "drive.file"
os.environ["RCLONE_CONFIG_GDRIVE_TOKEN"] = drive_token.strip()
for name in ("CLIENT_ID", "CLIENT_SECRET"):
    if secret(f"GDRIVE_{name}"):
        os.environ[f"RCLONE_CONFIG_GDRIVE_{name}"] = secret(f"GDRIVE_{name}").strip()

r = subprocess.run(["rclone", "lsf", DRIVE_DIR, "--dirs-only"], capture_output=True, text=True)
if r.returncode != 0:
    raise RuntimeError("Không đọc được Google Drive, kiểm tra GDRIVE_TOKEN: " + r.stderr[-300:])
missing = [s for s in SESSIONS if s + "/" not in r.stdout.split()]
if missing:
    raise RuntimeError(f"Không thấy phiên trên Drive: {missing}")
print("Code:", CODE)
print("Drive OK:", DRIVE_DIR, f"({len(r.stdout.split())} thư mục phiên)")


def show(name, n_words=40, n_sents=20):
    \"\"\"In tóm tắt words.json + sentences.json của một phiên, và độ giống chữ so với transcript.json.\"\"\"
    w = json.load(open(f"{OUT_LOCAL}/{name}/words.json", encoding="utf-8"))
    print(f"\\n=== {name}: {len(w['words'])} từ, {w['vad_spans']} đoạn VAD, {w['spread_spans']} đoạn không có mốc "
          f"giờ từng từ, bỏ {w['dropped'] or 0}, {w['errors']} lần lỗi")
    if w["vad_spans"] and w["spread_spans"] > w["vad_spans"] / 2:
        print("!!! Quá nửa số đoạn không có mốc giờ từng từ: câu cắt theo giờ chia đều, kém tin cậy")
    print(" ".join(f"{x['w']}[{x['start']:.1f}]" for x in w["words"][:n_words]))
    old = subprocess.run(["rclone", "cat", f"{DRIVE_DIR}/{name}/transcript.json"], capture_output=True, text=True)
    if old.returncode == 0:
        lo, hi = w["window"]
        old_words = " ".join(u["text"] for u in json.loads(old.stdout)["utterances"] if lo <= u["start"] < hi).split()
        same = difflib.SequenceMatcher(None, old_words, [x["w"] for x in w["words"]], autojunk=False).ratio()
        print(f"Chữ giống transcript.json {same:.1%} ({len(old_words)} từ cũ). Thấp hơn hẳn 95% thì chữ đã đổi, "
              "cần đọc lại trước khi chuyển nhãn")
    s = json.load(open(f"{OUT_LOCAL}/{name}/sentences.json", encoding="utf-8"))["utterances"]
    lens = sorted(u["end"] - u["start"] for u in s)
    print(f"{len(s)} câu mới, trung vị {lens[len(lens) // 2]:.1f}s, dài nhất {lens[-1]:.1f}s")
    for u in s[:n_sents]:
        print(f"{u['utt_id']} {u['start']:7.1f}-{u['end']:7.1f}  {u['text']}")"""

TEST_MD = """\
## Chạy thử

2 phút đầu cửa sổ của phiên đầu, trên GPU 0. Vẫn phải tải cả video (khoảng 1 GB) nhưng chỉ chép lời 2 phút. \
Không ghi Drive. Xem: các từ có mốc giờ tăng dần hợp lý không, câu mới có tách được chỗ đổi ý không."""

TEST = """\
if MODE == "test":
    name, start = next(iter(SESSIONS.items()))
    shutil.rmtree(f"{OUT_LOCAL}/{name}", ignore_errors=True)
    codes = wait(run(sys.executable, RESEG, "words", DRIVE_DIR, name, "--start", start, "--minutes", 2,
                     "--model", MODEL, "--batch-size", BATCH_SIZE, "--work", "/tmp/reseg_test"))
    if codes != [0]:
        raise RuntimeError(f"Bước words lỗi (mã thoát {codes}): xem Traceback ngay phía trên")
    if wait(run(sys.executable, RESEG, "split", name, "--punct-model", PUNCT_MODEL)) != [0]:
        raise RuntimeError("Bước split lỗi: xem Traceback ngay phía trên")
    show(name)
else:
    print('MODE = "full": bỏ qua chạy thử.')"""

FULL_MD = """\
## Chạy thật

`words` chạy song song, mỗi GPU một phiên (log có tiền tố `[gpuN]`). Xong thì `split` từng phiên, in tóm tắt."""

FULL = """\
if MODE == "full":
    names = list(SESSIONS)
    for i in range(0, len(names), N_GPU):
        procs = []
        for g, name in enumerate(names[i:i + N_GPU]):
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(g)}
            procs.append(run(sys.executable, RESEG, "words", DRIVE_DIR, name, "--start", SESSIONS[name],
                             "--minutes", MINUTES, "--model", MODEL, "--batch-size", BATCH_SIZE,
                             "--work", f"/tmp/reseg{g}", env=env, prefix=f"[gpu{g}] "))
        print("Mã thoát:", wait(*procs))
    ok = []
    for name in names:
        if not os.path.exists(f"{OUT_LOCAL}/{name}/words.json"):
            print(f"!!! {name}: bước words lỗi, không có words.json. Xem Traceback có tiền tố [gpuN] phía trên")
        elif wait(run(sys.executable, RESEG, "split", name, "--punct-model", PUNCT_MODEL)) != [0]:
            print(f"!!! {name}: bước split lỗi, xem Traceback phía trên")
        else:
            show(name)
            ok.append(name)
    if not ok:  # dừng ở đây thay vì để cell đẩy Drive báo thiếu thư mục
        raise RuntimeError("Không phiên nào chạy xong: lỗi thật nằm trong log [gpuN] của cell này")
else:
    print('MODE = "test": bỏ qua. Đổi MODE = "full" rồi Save Version để chạy thật.')"""

UPLOAD_MD = """\
## Đẩy kết quả lên Drive

Đẩy `words.json`, `punct.json`, `sentences.json` của từng phiên lên `gdrive:LiveClip/reseg/<phiên>/`, bản sao ở \
`/kaggle/working/reseg`. Trên máy:

```
rclone copy gdrive:LiveClip/reseg data/reseg
python asr/resegment.py split <phiên>      # dùng lại punct.json, chỉnh GAP_S / MIN_S / MAX_S không cần model
python asr/resegment.py transfer <phiên> <file nhãn JSON của phiên đó>...
```"""

UPLOAD = """\
if MODE == "full" and not os.path.isdir(OUT_LOCAL):
    print(f"Chưa có kết quả ở {OUT_LOCAL}: cell Chạy thật chưa chạy hoặc lỗi, xem log cell đó")
elif MODE == "full":
    shutil.copytree(OUT_LOCAL, KEEP, dirs_exist_ok=True)
    print("Mã thoát:", wait(run("rclone", "copy", KEEP, OUT_DRIVE)))
    print(subprocess.run(["rclone", "lsf", "-R", OUT_DRIVE], capture_output=True, text=True).stdout)
else:
    print('MODE = "test": không ghi Drive. Đổi MODE = "full" rồi Save Version để chạy thật.')"""


def cell(kind: str, text: str) -> dict:
    c = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sessions = "{\n" + "".join(f'    "{s}": "{t}",\n' for s, t in SESSIONS.items()) + "}"
    version = re.search(r'^VERSION = "([^"]+)"', (HERE / "resegment.py").read_text(encoding="utf-8"), re.M).group(1)
    cells = [
        cell("markdown", INTRO.format(n=len(SESSIONS), minutes=40)),
        cell("code", CONFIG.format(sessions=sessions, version=version)),
        cell("code", INSTALL),
        cell("code", SETUP),
        cell("markdown", TEST_MD),
        cell("code", TEST),
        cell("markdown", FULL_MD),
        cell("code", FULL),
        cell("markdown", UPLOAD_MD),
        cell("code", UPLOAD),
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
    out = HERE / "kaggle_reseg.ipynb"
    out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{out.name}: {len(SESSIONS)} phiên")


if __name__ == "__main__":
    main()
