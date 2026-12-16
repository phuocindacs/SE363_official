"""
Tự động hoá vòng Kaggle: đẩy code/dữ liệu, chạy notebook, chờ, kéo kết quả về. Gọi Kaggle CLI (`kaggle`, cài trong
.venv). Đăng nhập một lần bằng `kaggle auth login` (token lưu ở ~/.kaggle, không nằm trong repo).

    python model/kaggle_run.py whoami                         # kiểm tra đăng nhập, quota GPU
    python model/kaggle_run.py data   [--job phase]           # upload dataset thành version mới
    python model/kaggle_run.py push   [--job ...] [--mode test]  # đẩy notebook (mặc định MODE = full) và chạy
    python model/kaggle_run.py wait   [--job ...]             # chờ notebook chạy xong
    python model/kaggle_run.py pull   [--job ...]             # kéo kết quả về máy
    python model/kaggle_run.py run    [--job ...]             # cả 4 bước: data → push → wait → pull

Việc (`--job`, mặc định phase):
- phase: model/kaggle_phase.ipynb, dataset = data/handoff/kaggle_phase.zip (chạy `phase.py prepare` + `pack` trước),
  kết quả phase_results.zip trong Output notebook → data/phase_runs/<giờ>/.

Tài khoản khác: `python model/kaggle_run.py --token-file ~/.kaggle_2/access_token run` (token tạo ở
kaggle.com/settings/api, lưu ngoài repo). Mỗi tài khoản chạy GPU một phiên một lúc. Dataset và notebook để riêng tư. `--dataset` / `--kernel` nhận slug (chủ là tài khoản đang đăng nhập) hoặc
`chủ/slug`.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "data" / "handoff" / "kaggle_cli"  # thư mục tạm để upload (data/ nằm ngoài git)
ACCELERATOR = "NvidiaTeslaT4"   # GPU T4 x2 (tên theo `kaggle kernels push --help`)
JOBS = {
    "phase": {"notebook": ROOT / "model" / "kaggle_phase.ipynb", "dataset": "liveclip-phase",
              "kernel": "liveclip-phase-gpu", "zip": ROOT / "data" / "handoff" / "kaggle_phase.zip"},
}
RUNS = ROOT / "data" / "phase_runs"
TOKEN_FILE = None  # --token-file: file token API của tài khoản Kaggle khác (vd ~/.kaggle_2/access_token)


def kaggle(*args: str, check: bool = True, capture: bool = False) -> subprocess.CompletedProcess:
    exe = shutil.which("kaggle", path=str(Path(sys.executable).parent)) or shutil.which("kaggle")
    if not exe:
        sys.exit("Không thấy Kaggle CLI: uv pip install --python .venv/Scripts/python.exe kaggle")
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    if TOKEN_FILE:  # CLI đọc KAGGLE_API_TOKEN (đường dẫn file) trước đăng nhập lưu ở ~/.kaggle
        env["KAGGLE_API_TOKEN"] = TOKEN_FILE
    r = subprocess.run([exe, *args], text=True, encoding="utf-8", errors="replace", env=env,
                       capture_output=capture)
    if check and r.returncode != 0:
        if capture:
            print((r.stdout or "") + (r.stderr or ""), end="")
        if "Authentication required" in ((r.stdout or "") + (r.stderr or "")):
            sys.exit("Chưa đăng nhập Kaggle: chạy `.venv/Scripts/kaggle auth login` trong terminal")
        sys.exit(f"kaggle {' '.join(args[:2])} lỗi (mã thoát {r.returncode})")
    return r


def owner() -> str:
    r = kaggle("config", "view", capture=True)
    m = re.search(r"username:\s*(\S+)", r.stdout)
    if not m or m.group(1).lower() == "none":
        sys.exit("Không đọc được tên tài khoản Kaggle: chạy `.venv/Scripts/kaggle auth login` rồi thử lại")
    return m.group(1)


def ref(slug: str) -> str:
    return slug if "/" in slug else f"{owner()}/{slug}"


def cmd_whoami(args) -> None:
    print("Đăng nhập Kaggle:", owner())
    kaggle("quota", check=False)


def dataset_exists(dataset: str) -> bool:
    r = kaggle("datasets", "status", dataset, check=False, capture=True)
    return r.returncode == 0 and "404" not in (r.stdout + r.stderr)


def wait_dataset(dataset: str, every: int = 15, limit: int = 1800) -> None:
    start = time.time()
    while time.time() - start < limit:
        r = kaggle("datasets", "status", dataset, check=False, capture=True)
        status = (r.stdout + r.stderr).strip().lower()
        if "ready" in status:
            print(f"Dataset {dataset} sẵn sàng")
            return
        if "error" in status or "fail" in status:
            sys.exit(f"Dataset {dataset} xử lý lỗi: {status}")
        time.sleep(every)
    sys.exit(f"Dataset {dataset} chưa sẵn sàng sau {limit // 60} phút")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8").stdout


def cmd_data(args) -> None:
    job = JOBS[args.job]
    if not job["zip"].exists():
        sys.exit(f"Chưa có {job['zip'].relative_to(ROOT)}: chạy `pack` của script tương ứng trước")
    vf = job.get("version_file", "model/phase.py")
    with zipfile.ZipFile(job["zip"]) as z:
        m = re.search(r'^VERSION = "([^"]+)"', z.read(vf).decode("utf-8"), re.M)
    code = f"{Path(vf).name} {m.group(1) if m else '?'}"
    dataset = ref(args.dataset)
    stage = STAGE / f"dataset_{args.job}"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    shutil.copy2(job["zip"], stage / job["zip"].name)
    meta = {"title": dataset.split("/")[1], "id": dataset, "licenses": [{"name": "CC0-1.0"}]}
    (stage / "dataset-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    size = job["zip"].stat().st_size / 1e6
    if dataset_exists(dataset):
        print(f"Upload version mới cho {dataset} ({size:.1f} MB, {code})")
        kaggle("datasets", "version", "-p", str(stage), "-r", "skip",
               "-m", args.message or f"{code}, {datetime.now():%Y-%m-%d %H:%M}")
    else:
        print(f"Tạo dataset riêng tư {dataset} ({size:.1f} MB, {code})")
        kaggle("datasets", "create", "-p", str(stage), "-r", "skip")
    wait_dataset(dataset)


def cmd_push(args) -> None:
    job = JOBS[args.job]
    kernel, dataset = ref(args.kernel), ref(args.dataset)
    busy = kernel_status(kernel)
    if busy in ("running", "queued") and not args.force:  # 13/11: 2 lần `run` liền nhau đẩy trùng version
        sys.exit(f"{kernel} đang {busy}: đẩy thêm sẽ chạy trùng (tốn GPU). Chờ bằng `wait`, hoặc thêm --force")
    nb = json.loads(job["notebook"].read_text(encoding="utf-8"))
    for c in nb["cells"]:  # dòng MODE = ... nằm trong cell cấu hình
        text = "".join(c["source"])
        new, n = re.subn(r'^MODE = "\w+"', f'MODE = "{args.mode}"', text, count=1, flags=re.M)
        if c["cell_type"] == "code" and n:
            c["source"] = new.splitlines(keepends=True)
            break
    else:
        sys.exit(f"Không thấy dòng MODE = ... trong {job['notebook'].name}")
    stage = STAGE / f"kernel_{args.job}"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    name = job["notebook"].name
    (stage / name).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    slug = kernel.split("/")[1]
    meta = {"id": kernel, "title": slug, "code_file": name, "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "machine_shape": args.accelerator, "dataset_sources": [dataset], "competition_sources": [],
            "kernel_sources": [], "model_sources": []}
    (stage / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"Đẩy {name} (MODE = {args.mode}) lên {kernel}, input {dataset}, {args.accelerator}")
    no_run = getattr(args, "no_run", False) or job.get("ui_run", False)
    kaggle("kernels", "push", "-p", str(stage), "--accelerator", args.accelerator, *(["--no-run"] if no_run else []))
    print(f"Xem trên web: https://www.kaggle.com/code/{kernel}")
    if job.get("ui_run"):
        print(f"Notebook cần secret nên phải chạy từ web: mở link trên → Edit → kiểm Add-ons → Secrets đã bật → "
              f"Save Version → Save & Run All. Rồi chạy `kaggle_run.py wait --job {args.job}` "
              f"và `pull --job {args.job}`.")


def kernel_status(kernel: str) -> str:
    r = kaggle("kernels", "status", kernel, check=False, capture=True)
    out = (r.stdout + r.stderr).strip()
    m = re.search(r'status "?(?:KernelWorkerStatus\.)?(\w+)', out, re.I)
    return m.group(1).lower() if m else out.lower()


def cmd_wait(args) -> None:
    kernel = ref(args.kernel)
    start, last = time.time(), None
    while True:
        status = kernel_status(kernel)
        if status != last:
            print(f"[{datetime.now():%H:%M}] {kernel}: {status}", flush=True)
            last = status
        if status == "complete":
            return
        if status in ("error", "cancel_acknowledged", "cancel_requested", "cancelled"):
            print("Notebook không chạy xong. Log cuối:")
            r = kaggle("kernels", "logs", kernel, check=False, capture=True)
            print("\n".join((r.stdout or "").splitlines()[-40:]))
            sys.exit(1)
        if time.time() - start > args.timeout * 60:
            sys.exit(f"Quá {args.timeout} phút vẫn {status}; chạy lại `wait` sau")
        time.sleep(args.every)


def cmd_pull(args) -> None:
    kernel = ref(args.kernel)
    job = JOBS[args.job]
    results = job.get("results", "phase_results.zip")
    out = Path(args.out) if args.out else job.get("runs", RUNS) / datetime.now().strftime("%Y%m%d_%H%M")
    out.mkdir(parents=True, exist_ok=True)
    # chỉ kéo zip kết quả: Output còn có model ~540 MB mỗi cấu hình lưu model
    kaggle("kernels", "output", kernel, "-p", str(out), "--file-pattern", re.escape(results) + "$", "-o")
    r = kaggle("kernels", "logs", kernel, check=False, capture=True)
    (out / "kaggle_log.txt").write_text(r.stdout or "", encoding="utf-8")
    zips = list(out.rglob(results))
    if not zips:
        sys.exit(f"Output của {kernel} không có {results} (notebook có chạy MODE = full không?)")
    with zipfile.ZipFile(zips[0]) as z:
        z.extractall(out)
    if getattr(args, "models", False):  # 25/11: tải cả trọng số các lần chạy có lưu model (runs/<tên>/model/)
        kaggle("kernels", "output", kernel, "-p", str(out), "--file-pattern", r"runs/[^/]+/model/.*", "-o")
        got = sorted({p.parent.parent.name for p in out.glob("runs/*/model/config.json")})
        print(f"Model weights: {got or 'none (runs saved with --no-save?)'}")
    print(f"Kết quả ở {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    report = out / "runs" / "so_sanh" / "report.txt"
    if report.exists():
        print("\n" + report.read_text(encoding="utf-8"))


def cmd_logs(args) -> None:
    r = kaggle("kernels", "logs", ref(args.kernel), check=False, capture=True)
    print("\n".join((r.stdout or "").splitlines()[-args.lines:]))


def cmd_run(args) -> None:
    busy = kernel_status(ref(args.kernel))
    if busy in ("running", "queued") and not args.force:  # chặn trước cả bước upload dữ liệu
        sys.exit(f"{ref(args.kernel)} đang {busy}: chờ bằng `wait` rồi `pull`, hoặc thêm --force")
    cmd_data(args)
    cmd_push(args)
    if JOBS[args.job].get("ui_run"):
        return  # người bấm chạy trên web; sau đó `wait` + `pull`
    time.sleep(30)  # notebook vừa đẩy có lúc chưa có status
    cmd_wait(args)
    if args.mode == "full":
        cmd_pull(args)
    else:
        print("MODE = test: không ghi kết quả; xem log bằng `kaggle_run.py logs --job ...`")
        cmd_logs(args)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--token-file", help="dùng tài khoản Kaggle khác: file chứa token API tạo ở "
                    "kaggle.com/settings/api (vd ~/.kaggle_2/access_token); đặt trước tên lệnh")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, func, *opts):
        p = sub.add_parser(name)
        p.set_defaults(func=func)
        if opts:
            p.add_argument("--job", default="phase", choices=list(JOBS))
            p.add_argument("--dataset", help="mặc định theo --job")
            p.add_argument("--kernel", help="mặc định theo --job")
        if "data" in opts:
            p.add_argument("-m", "--message", help="ghi chú version dataset")
        if "push" in opts:
            p.add_argument("--mode", default="full", choices=["full", "test"])
            p.add_argument("--accelerator", default=ACCELERATOR)
            p.add_argument("--force", action="store_true", help="đẩy cả khi notebook đang chạy/chờ")
            if name == "push":
                p.add_argument("--no-run", action="store_true",
                               help="chỉ tạo/lưu notebook, không chạy (vd lần đầu, để gắn secret trên web trước)")
        if "wait" in opts:
            p.add_argument("--every", type=int, default=60, help="giây giữa 2 lần hỏi trạng thái")
            p.add_argument("--timeout", type=int, default=12 * 60, help="phút")
        if "pull" in opts:
            p.add_argument("--out", help="mặc định data/phase_runs/<YYYYMMDD_HHMM>")
            p.add_argument("--models", action="store_true",
                           help="phase: tải cả trọng số runs/<tên>/model/ (~270 MB mỗi model fp16), cho phase.py predict")
        if "logs" in opts:
            p.add_argument("--lines", type=int, default=60)

    add("whoami", cmd_whoami)
    add("data", cmd_data, "data")
    add("push", cmd_push, "push")
    add("wait", cmd_wait, "wait")
    add("pull", cmd_pull, "pull")
    add("logs", cmd_logs, "logs")
    add("run", cmd_run, "data", "push", "wait", "pull", "logs")
    args = ap.parse_args()
    if args.token_file:
        global TOKEN_FILE
        path = Path(args.token_file).expanduser()
        if not path.is_file():
            sys.exit(f"Không thấy file token {path}")
        TOKEN_FILE = str(path)
    if hasattr(args, "job"):
        args.dataset = args.dataset or JOBS[args.job]["dataset"]
        args.kernel = args.kernel or JOBS[args.job]["kernel"]
    args.func(args)


if __name__ == "__main__":
    main()
