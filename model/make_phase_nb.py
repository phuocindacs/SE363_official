"""
Sinh notebook Kaggle train PhoBERT phân loại pha: model/kaggle_phase.ipynb.

    python model/make_phase_nb.py

Notebook đọc code + dữ liệu từ Kaggle Dataset upload từ data/handoff/kaggle_phase.zip (`model/phase.py pack`),
không cần secret (Drive, GitHub). Mỗi GPU train một cấu hình trong RUNS trên cùng train/dev/test, rồi so với
Naive Bayes trên cùng test. Sửa notebook thì sửa file này rồi chạy lại, đừng sửa tay file .ipynb.
"""

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

INTRO = """\
# PhoBERT phân loại pha bán hàng cho từng câu (Kaggle GPU T4 x2)

Notebook chạy `model/phase.py train` trên dữ liệu đã chuẩn bị trên máy (`prepare`: câu + nhãn + ngữ cảnh, \
đã tách từ, chia train/dev/test theo shop). Mỗi GPU train một cấu hình trong `RUNS`, rồi `eval` so các cấu hình \
với Naive Bayes trên cùng tập test.

**Chuẩn bị:**

1. Trên máy (gốc repo):

   ```
   python model/phase.py prepare --test-shops <shop,...>
   python model/phase.py pack data/phase/split
   ```

   ra `data/handoff/kaggle_phase.zip` (code + dữ liệu).
2. Kaggle → **Datasets → New Dataset**, upload file zip đó (lần sau: mở dataset → **New Version**). Trong notebook: \
**Add Input** → dataset đó. Đã add từ trước thì bấm vào dataset trong panel Input và chọn version mới nhất \
(Kaggle không tự đổi).
3. Panel bên phải → **Settings → Accelerator: GPU T4 x2**, **Internet: On** (tải transformers và PhoBERT). \
Không cần secret.

**Chạy thử:** để `MODE = "test"` rồi chạy từng cell: test của `phase.py` (CPU, model tí hon), rồi 1 epoch trên \
2.000 câu ở GPU 0, in tốc độ và ước tính thời gian chạy thật. **Chạy thật:** đổi `MODE = "full"` → \
**Save Version → Save & Run All**.

**Kết quả:** `/kaggle/working/phase_results.zip` (báo cáo, dự đoán, log; không có model) để tải về. \
Model của cấu hình không có `--no-save` nằm ở `/kaggle/working/runs/<cấu hình>/model` (~540 MB)."""

CONFIG = """\
# ===== Cấu hình =====
MODE = "test"              # "test": test CPU + 1 epoch trên 2.000 câu (GPU 0); "full": train mọi cấu hình trong RUNS
DATA = "auto"              # thư mục dữ liệu trong zip, vd "data/phase/split"; "auto" = thư mục duy nhất có split.json
MODEL = "vinai/phobert-base-v2"
# 3 epoch cố định, giữ epoch cuối: dev chỉ 1.400 câu (70 câu QA) nên chọn epoch theo dev là may rủi (13/11)
COMMON = ["--epochs", 3, "--select", "last", "--batch-size", 32, "--lr", 3e-5, "--max-len", 256]
CTX2, CTX0 = ["--prev", 2, "--next", 2], ["--prev", 0, "--next", 0]
LARGE = ["--model", "vinai/phobert-large", "--lr", 2e-5]  # large dễ lệch với lr cao; tham số sau đè COMMON
OOF_FOLDS = {1: "realpewpew", 2: "coolmate,philips", 3: "sunhouse,anker", 4: "concung,sony", 5: "cocoon,vinamilk"}
RUNS = {                   # tên → tham số riêng. Tên <cấu hình>_s<seed>: eval gom các seed, báo trung bình ± sd
    # 21/11: ctx2 trên chữ Gipformer (phase.py prepare --text gip → data/phase/split_gip). So cặp với ctx2_s1..3 của
    # lần 13/11 (chữ PhoWhisper, cùng nhãn, cùng câu, cùng seed). Lần 15/11 chạy ctx2c_s1..3 (ctx2 + 3 comment);
    # các cấu hình 13/11 (ctx0, learning curve, large) xem model/README.md.
    # 24/11 (nhánh ba-lop): g3ctx2_s1..3 = ctx2 trên nhãn 3 nhóm BAN / GIA_CHOT / KHAC (phase.py regroup →
    # data/phase/split_g3), cùng câu, cùng chia, cùng seed với ctx2_s1..3 lần 13/11 (7 pha).
    # 25/11 (stacking, model/stack.py): 5 lần g3 ctx2 seed 1, mỗi lần bỏ một phần shop train ra và dự đoán cho phần đó
    # (pred_oof.jsonl). Shop cùng ngành chia vào các phần khác nhau để model nào cũng còn thấy ngành đó.
    # 25/11 lần 2: chạy lại có lưu trọng số fp16 (--save-fp16) để phase.py predict chạy được cho phiên mới.
    **{f"g3oof_f{k}": [*CTX2, "--seed", 1, "--holdout-shops", shops, "--save-fp16"] for k, shops in OOF_FOLDS.items()},
}
CODE_VERSION = "{version}"  # bản model/phase.py notebook này cần; khác thì dừng ở cell kết nối
OUT = "/kaggle/working/runs"  # kết quả: runs/<tên cấu hình>/
"""

INSTALL = """\
# Ghim phiên bản giống notebook ASR. Dữ liệu đã tách từ trên máy nên không cần underthesea ở đây.
!pip install -q transformers==5.21.0

import glob, json, os, re, shutil, subprocess, sys, threading, zipfile

import torch
N_GPU = torch.cuda.device_count()
print("GPU:", [torch.cuda.get_device_name(i) for i in range(N_GPU)] or "KHÔNG CÓ")
if not N_GPU:
    raise RuntimeError("Chưa bật GPU: Settings → Accelerator → GPU T4 x2")"""

SETUP = """\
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


# --- Code + dữ liệu từ Input (Kaggle Dataset upload từ data/handoff/kaggle_phase.zip) ---
CODE = "/tmp/SE363"
shutil.rmtree(CODE, ignore_errors=True)
found = glob.glob("/kaggle/input/**/model/phase.py", recursive=True)
if found:
    shutil.copytree(os.path.dirname(os.path.dirname(found[0])), CODE)
else:  # Kaggle thường tự giải nén zip; phòng khi zip còn nguyên
    zips = glob.glob("/kaggle/input/**/kaggle_phase*.zip", recursive=True)
    if not zips:
        raise RuntimeError("Không thấy model/phase.py hay kaggle_phase.zip trong Input: Add Input dataset đã upload")
    with zipfile.ZipFile(zips[0]) as z:
        z.extractall(CODE)
PHASE = f"{CODE}/model/phase.py"
_found = re.search(r'^VERSION = "([^"]+)"', open(PHASE, encoding="utf-8").read(), re.M)
_found = _found.group(1) if _found else "bản cũ, không có VERSION"
if _found != CODE_VERSION:
    raise RuntimeError(
        f"model/phase.py trong Input là {_found}, notebook cần {CODE_VERSION}. Chạy lại `phase.py pack` trên máy, "
        "tạo New Version cho dataset, rồi trong panel Input bấm vào dataset → chọn version mới nhất.")

dirs = sorted(os.path.dirname(p) for p in glob.glob(f"{CODE}/data/phase/*/split.json"))
if DATA == "auto":
    if len(dirs) != 1:
        raise RuntimeError(f"Có {len(dirs)} thư mục dữ liệu, đặt DATA cho rõ: {[os.path.relpath(d, CODE) for d in dirs]}")
    DATA_DIR = dirs[0]
else:
    DATA_DIR = f"{CODE}/{DATA}"
    if not os.path.exists(f"{DATA_DIR}/split.json"):
        raise RuntimeError(f"Không thấy {DATA}/split.json trong zip; có: {[os.path.relpath(d, CODE) for d in dirs]}")
info = json.load(open(f"{DATA_DIR}/split.json", encoding="utf-8"))
N_TRAIN = sum(info["counts"]["train"].values())
print(f"phase.py {_found} | dữ liệu {os.path.relpath(DATA_DIR, CODE)} (prepare {info['created']}, tách từ {info['segmenter']})")
print(f"shop test: {info['test_shops'] or 'chưa có (chấm trên dev)'} | shop dev: {info['dev_shops']}")
for k in ("train", "dev", "test"):
    print(f"  {k:<5} {sum(info['counts'][k].values()):>6} câu  " + " ".join(f"{p} {n}" for p, n in sorted(info["counts"][k].items())))
if info.get("allow_draft_test"):
    print("!!! Dữ liệu cho nhãn nháp vào test (--allow-draft-test): số đo chỉ để thử pipeline")
os.environ["PYTHONUNBUFFERED"] = "1"

# Test của phase.py: dữ liệu giả + RoBERTa tí hon trên CPU, dòng cuối phải là OK
r = subprocess.run([sys.executable, f"{CODE}/model/test_phase.py"], capture_output=True, text=True, encoding="utf-8")
print("\\n".join((r.stdout + r.stderr).strip().splitlines()[-4:]))
if r.returncode != 0 or not r.stdout.strip().endswith("OK"):
    raise RuntimeError("test_phase.py lỗi: xem log ngay phía trên")"""

TEST_MD = """\
## Chạy thử

Cấu hình đầu tiên trong `RUNS`, 1 epoch trên 2.000 câu train (dev, test mỗi tập 500) ở GPU 0, không lưu model. \
Xem tốc độ (câu/s), độ dài chuỗi (`chạm trần` cao thì cân nhắc tăng `--max-len` hoặc giảm ngữ cảnh) và ước tính \
thời gian chạy thật. Macro-F1 ở đây chưa có ý nghĩa."""

TEST = """\
if MODE == "test":
    name = next(iter(RUNS))
    out = "/kaggle/working/test_run"
    shutil.rmtree(out, ignore_errors=True)
    codes = wait(run(sys.executable, PHASE, "train", DATA_DIR, "--model", MODEL, "--out", out, *COMMON, *RUNS[name],
                     "--epochs", 1, "--limit", 2000, "--no-save", "--bootstrap", 100,
                     env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"}))
    if codes != [0]:
        raise RuntimeError(f"Chạy thử lỗi (mã thoát {codes}): xem Traceback ngay phía trên")
    sec = json.loads(open(f"{out}/log.jsonl", encoding="utf-8").readline())["seconds"]
    epochs = int(COMMON[COMMON.index("--epochs") + 1])
    rows = min(2000, N_TRAIN)
    print(f"\\n1 epoch {rows} câu: {sec:.0f}s → cả {N_TRAIN} câu × {epochs} epoch khoảng "
          f"{sec / rows * N_TRAIN * epochs / 60:.0f} phút mỗi cấu hình (chưa tính chấm dev mỗi epoch)")
else:
    print('MODE = "full": bỏ qua chạy thử.')"""

FULL_MD = """\
## Chạy thật

Mỗi GPU lấy lần chạy kế tiếp trong `RUNS` khi xong lần trước (log có tiền tố `[tên]`). Mỗi lần chạy ghi \
`pred_dev.jsonl`, `pred_test.jsonl`, `log.jsonl`, `config.json`, `report.txt` vào `runs/<tên>/`. Cuối cell in \
mỗi lần chạy một dòng; bảng so sánh (trung bình qua seed, hiệu từng cặp cấu hình) ở cell sau."""

FULL = """\
if MODE == "full":
    import queue, time
    names = list(RUNS)
    todo = queue.Queue()
    for n in names:
        todo.put(n)
    codes, start = {}, time.time()

    def worker(g):  # mỗi GPU lấy lần chạy kế tiếp khi xong lần trước, khỏi chờ GPU kia
        while True:
            try:
                name = todo.get_nowait()
            except queue.Empty:
                return
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(g)}
            codes[name] = wait(run(sys.executable, PHASE, "train", DATA_DIR, "--model", MODEL, "--out", f"{OUT}/{name}",
                                   *COMMON, *RUNS[name], env=env, prefix=f"[{name}] "))[0]
            print(f"### xong {name} (GPU {g}, mã thoát {codes[name]}), {len(codes)}/{len(names)} lần chạy, "
                  f"{(time.time() - start) / 60:.0f} phút", flush=True)

    threads = [threading.Thread(target=worker, args=(g,)) for g in range(N_GPU)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    done = [n for n in names if os.path.exists(f"{OUT}/{n}/report.json")]
    if not done:
        raise RuntimeError("Không cấu hình nào chạy xong: lỗi nằm trong log [tên] của cell này")
    failed = [n for n in names if n not in done]
    print(f"\\n{len(done)}/{len(names)} lần chạy xong" + (f"; lỗi: {failed}" if failed else ""))
    for n in done:  # mỗi lần chạy một dòng; báo cáo đầy đủ ở runs/<tên>/report.txt, so sánh ở cell sau
        cfg = json.load(open(f"{OUT}/{n}/config.json", encoding="utf-8"))
        rep = json.load(open(f"{OUT}/{n}/report.json", encoding="utf-8"))
        dev = cfg["best_dev_macro_f1"]
        print(f"  {n:<16} epoch {cfg['best_epoch']}  dev {dev if dev is None else round(dev, 3)}  "
              f"{rep['split']} macro-F1 {rep['models'][n]['macro_f1']:.3f}")
else:
    print('MODE = "test": bỏ qua. Đổi MODE = "full" rồi Save Version để chạy thật.')"""

COMPARE_MD = """\
## So các cấu hình và đóng gói kết quả

`eval` đặt mọi cấu hình cạnh nhau trên cùng tập chấm, kèm hiệu so với Naive Bayes (khoảng tin cậy theo phiên). \
`phase_results.zip` gồm `runs/` trừ model, tải về rồi giải nén vào máy (vd `data/phase_runs/<ngày>/`). Trên máy \
chấm lại được bằng `python model/phase.py eval data/phase/<tên> --pred <thư mục>/runs/ctx2/pred_test.jsonl`."""

COMPARE = """\
if MODE == "full":
    split = "test" if info["counts"]["test"] else "dev"
    preds = [p for n in RUNS if os.path.exists(p := f"{OUT}/{n}/pred_{split}.jsonl")]
    wait(run(sys.executable, PHASE, "eval", DATA_DIR, *[x for p in preds for x in ("--pred", p)],
             "--out", f"{OUT}/so_sanh"))
    with zipfile.ZipFile("/kaggle/working/phase_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(glob.glob(f"{OUT}/**/*", recursive=True)):
            if os.path.isfile(path) and os.path.basename(os.path.dirname(path)) != "model":
                z.write(path, os.path.relpath(path, "/kaggle/working"))
    print(f"/kaggle/working/phase_results.zip: {os.path.getsize('/kaggle/working/phase_results.zip') / 1e6:.1f} MB")
else:
    print('MODE = "test": bỏ qua.')"""


def cell(kind: str, text: str) -> dict:
    c = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    version = re.search(r'^VERSION = "([^"]+)"', (HERE / "phase.py").read_text(encoding="utf-8"), re.M).group(1)
    cells = [
        cell("markdown", INTRO),
        cell("code", CONFIG.replace("{version}", version)),
        cell("code", INSTALL),
        cell("code", SETUP),
        cell("markdown", TEST_MD),
        cell("code", TEST),
        cell("markdown", FULL_MD),
        cell("code", FULL),
        cell("markdown", COMPARE_MD),
        cell("code", COMPARE),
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
    out = HERE / "kaggle_phase.ipynb"
    out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{out.name}: code {version}, {len(cells)} cell")


if __name__ == "__main__":
    main()
