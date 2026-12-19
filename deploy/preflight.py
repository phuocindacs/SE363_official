"""Kiểm máy trước khi bật bản MVP và trước giờ thuyết trình. Chỉ đọc, không sửa gì, không in khoá.

    python deploy/preflight.py            # kiểm cấu hình và file (chưa bật Docker cũng chạy được)
    python deploy/preflight.py --running  # thêm: kiểm các container đã bật và trang web

Thoát mã 0 khi mọi mục bắt buộc đều qua. Mục "cảnh báo" không làm thất bại nhưng nên đọc.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS: list[tuple[str, str, str]] = []  # (mức, tên, chi tiết)


def add(level: str, name: str, detail: str = "") -> None:
    RESULTS.append((level, name, detail))


def env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def run(cmd: list[str], timeout: int = 30) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
        return p.returncode, (p.stdout + p.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as ex:
        return 1, str(ex)


def check_config() -> None:
    env = env_file(ROOT / "docker" / ".env")
    if not env:
        add("FAIL", "docker/.env", "Chưa có. Chép docker/.env.example thành docker/.env rồi thêm các dòng trong docker/.env.public.example")
        return
    add("OK", "docker/.env", "đã có")
    code = env.get("LIVECLIP_ACCESS_CODE", "")
    if len(code) < 12:
        add("FAIL", "LIVECLIP_ACCESS_CODE", "Trống hoặc dưới 12 ký tự. Bản mở ra Internet bắt buộc có mã truy cập mạnh")
    else:
        add("OK", "LIVECLIP_ACCESS_CODE", f"đã đặt ({len(code)} ký tự)")
    for job in ("SEG", "CARD", "CLIP"):
        prov, model = env.get(f"LIVECLIP_{job}_PROVIDER", ""), env.get(f"LIVECLIP_{job}_MODEL", "")
        if prov != "google":
            add("FAIL", f"LIVECLIP_{job}_PROVIDER", f"đang là '{prov or 'trống'}'; bản MVP cần 'google' (khoá Kaggle proxy hết hạn mỗi giờ)")
        elif "/" in model or not model:
            add("FAIL", f"LIVECLIP_{job}_MODEL", f"'{model}': provider google dùng tên không có tiền tố, ví dụ gemini-3-flash-preview")
        else:
            add("OK", f"LIVECLIP_{job}", f"{prov}/{model}")
    key = ROOT / "data" / ".secrets" / "gemini_api_key"
    if not key.exists():
        add("FAIL", "data/.secrets/gemini_api_key", "Chưa có file khoá Gemini")
    else:
        text = key.read_text(encoding="utf-8-sig").strip()
        if not text:
            add("FAIL", "data/.secrets/gemini_api_key", "File rỗng")
        elif "\n" in text or " " in text:
            add("FAIL", "data/.secrets/gemini_api_key", "Khoá phải nằm trên đúng một dòng, không có dấu cách")
        else:
            add("OK", "data/.secrets/gemini_api_key", f"có ({len(text)} ký tự, không in ra)")
    run_name = env.get("LIVECLIP_PHOBERT_RUN", "20261125_0105")
    folder = ROOT / "data" / "phase_runs" / run_name
    add("OK" if folder.is_dir() else "FAIL", f"data/phase_runs/{run_name}",
        "có" if folder.is_dir() else "Thiếu trọng số PhoBERT (tải từ Drive LiveClip/models)")
    if not (ROOT / "data" / ".secrets" / "rclone.conf").exists():
        add("WARN", "data/.secrets/rclone.conf", "Không có: bước đẩy báo cáo lên Drive sẽ bị bỏ qua (không ảnh hưởng demo)")
    videos = ROOT / "data" / ".cache" / "gdrive_LiveClip_raw"
    n = len(list(videos.glob("*/video.mp4"))) if videos.is_dir() else 0
    add("OK" if n else "WARN", "video mẫu", f"{n} video trong data/.cache/gdrive_LiveClip_raw" if n else
        "Chưa có video nào để nút 'Chạy thử' dùng; hãy chép ít nhất một phiên đã quay vào đó")


def check_docker() -> None:
    if not shutil.which("docker"):
        add("FAIL", "docker", "Không tìm thấy lệnh docker")
        return
    code, out = run(["docker", "compose", "version", "--short"])
    m = re.search(r"(\d+)\.(\d+)", out)
    if code != 0 or not m:
        add("FAIL", "docker compose", out[:120])
    elif (int(m.group(1)), int(m.group(2))) < (2, 24):
        add("FAIL", "docker compose", f"{out}: cần >= 2.24 cho compose.public.yml")
    else:
        add("OK", "docker compose", out)
    code, out = run(["docker", "info", "--format", "{{.MemTotal}}"])
    if code != 0:
        add("FAIL", "docker daemon", "Docker chưa chạy. Mở Docker Desktop")
    else:
        gb = int(out) / 2**30
        add("OK" if gb >= 11 else "WARN", "RAM cấp cho Docker", f"{gb:.1f} GB (khuyến nghị >= 12 GB)")
    for img in ("liveclip-spark", "liveclip-app", "liveclip-airflow"):
        code, _ = run(["docker", "image", "inspect", img + ":" + {"liveclip-spark": "20261127", "liveclip-app": "20261128",
                                                                  "liveclip-airflow": "20261208"}[img]])
        add("OK" if code == 0 else "WARN", f"image {img}", "đã nạp" if code == 0 else "chưa nạp (docker load hoặc build ~25 phút)")


def check_running(base: str) -> None:
    code, out = run(["docker", "ps", "--format", "{{.Names}}|{{.Status}}"])
    names = {l.split("|")[0]: l.split("|")[1] for l in out.splitlines() if "|" in l}
    for c in ("liveclip-kafka", "liveclip-postgres", "liveclip-spark", "liveclip-api", "liveclip-export", "liveclip-airflow", "liveclip-tunnel"):
        st = names.get(c)
        add("OK" if st and st.startswith("Up") else "FAIL", c, st or "không chạy")
    code, out = run(["docker", "logs", "--tail", "400", "liveclip-spark"])
    started = len(re.findall(r"Started", out))
    add("OK" if started >= 4 else "FAIL", "Spark J1-J4", f"{started}/4 job in 'Started'")
    code, out = run(["docker", "logs", "--tail", "200", "liveclip-tunnel"])
    m = re.findall(r"https://[a-z0-9-]+\.trycloudflare\.com", out)
    add("OK" if m else "WARN", "link công khai", m[-1] if m else "chưa thấy trong log tunnel (có thể đang dùng named tunnel)")
    try:
        with urllib.request.urlopen(base.rstrip("/") + "/api/health", timeout=8) as r:
            d = json.loads(r.read())
        add("OK" if d.get("ok") else "FAIL", "/api/health", f"gated={d.get('gated')}")
        if not d.get("gated"):
            add("FAIL", "cổng mã truy cập", "API đang MỞ không cần mã: kiểm LIVECLIP_ACCESS_CODE và compose.public.yml")
    except (urllib.error.URLError, OSError, ValueError) as ex:
        add("FAIL", "/api/health", str(ex))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--running", action="store_true", help="kiểm cả container đang chạy")
    ap.add_argument("--base", default="http://127.0.0.1:8700")
    a = ap.parse_args()
    check_config()
    check_docker()
    if a.running:
        check_running(a.base)
    width = max(len(n) for _, n, _ in RESULTS)
    for lv, n, d in RESULTS:
        print(f"[{lv:4}] {n.ljust(width)}  {d}")
    bad = sum(1 for lv, _, _ in RESULTS if lv == "FAIL")
    print(f"\n{'SẴN SÀNG' if not bad else 'CHƯA SẴN SÀNG'}: {bad} mục bắt buộc chưa qua, "
          f"{sum(1 for lv, _, _ in RESULTS if lv == 'WARN')} cảnh báo")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
