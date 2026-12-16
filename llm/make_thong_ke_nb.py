"""
Sinh llm/thong_ke.ipynb: notebook thống kê mọi kết quả LLM đã lưu (logic ở llm/thong_ke.py). Sửa notebook thì sửa
file này rồi chạy lại, đừng sửa tay.

    python llm/make_thong_ke_nb.py
"""

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

CELLS = [
    ("md", """# Thống kê kết quả LLM (thẻ món, tách món, cả chuỗi)

Chấm lại **từ câu trả lời gốc đã lưu** ở `data/llm/<model>/` (không gọi API, không tốn tiền) so với nhãn hiện tại ở
`data/processed`. Mỗi bảng gồm mọi model, bản prompt, chế độ suy nghĩ, cách gọi (ép json, temperature, top_p) và
từng lần chạy. Logic ở `llm/thong_ke.py`; notebook sinh từ `llm/make_thong_ke_nb.py`.

Cần kernel Jupyter trong `.venv` (một lần): `uv pip install ipykernel`, rồi chọn kernel `.venv` trong VS Code.

Cách đọc:
- **Thẻ món**: tách món lấy từ nhãn (đúng), chỉ đo khâu điền thẻ. `giá bán đúng` = đoán đúng / số món nhãn có giá;
  `bịa giá %` = nhãn trống mà đoán ra giá.
- **Tách món**: biên bắt đầu món, đúng nếu lệch ≤ 15 hay 30 giây (P, R, F1); `khớp câu` = tỉ lệ câu gán đúng món
  sau khi ghép món đoán với món nhãn. Gộp đoạn < 30 giây như luật 4.1. Bỏ cửa sổ Con Cưng 0805 (ví dụ mẫu của seg_v2).
- **Chọn cấu hình theo train**, test chỉ để báo cáo. Test 9 cửa sổ, 90 biên: chênh dưới ~0,05 là nhiễu.
- Nhãn brand kênh một hãng đổi 17/11, nên số brand có thể khác các file `eval_*.txt` cũ."""),
    ("code", """import sys
from pathlib import Path

ROOT = Path.cwd()
while not (ROOT / "llm" / "thong_ke.py").exists() and ROOT.parent != ROOT:
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "llm"))
import importlib
import thong_ke as tk
importlib.reload(tk)

try:
    from IPython.display import Markdown, display
    def show(rows, cols=None, drop=("config", "dir")):
        cols = cols or [k for k in (rows[0] if rows else {}) if k not in drop]
        display(Markdown(tk.md(rows, cols)))
except ImportError:
    def show(rows, cols=None, drop=("config", "dir")):
        cols = cols or [k for k in (rows[0] if rows else {}) if k not in drop]
        print(tk.md(rows, cols))"""),
    ("md", "## 1. Thẻ món (tách món theo nhãn)\n\nTrain là 40 món rút ngẫu nhiên (`--sample 40`, seed 363), test là đủ 71 món."),
    ("code", """cards = tk.card_table()
show(cards)"""),
    ("md", """### 1.1 Thẻ món chấm theo nghĩa (llm/judge.py)

Qwen trường chấm tên đúng / gần đúng / sai và claims theo ý (chạy `judge.py run --cards <thư mục>` trước)."""),
    ("code", """import judge
rows = []
for side in ("train", "test"):
    its = judge.card.load_items(side)
    for d in sorted(p for m in tk.OUT.iterdir() if m.is_dir() for p in m.iterdir() if p.is_dir() and p.name[:1] == "v"):
        for jd in sorted(x.name for x in d.iterdir() if x.is_dir() and x.name.startswith("judge_")):
            s = judge.summarize(d, its, jd)
            if s:
                rows.append({"thẻ": f"{d.parent.name}/{d.name}", "phía": side, "người chấm": jd[6:], **s})
show(rows)"""),
    ("md", "## 2. Tách món\n\n### 2.1 Mốc không dùng LLM"),
    ("code", """show(tk.seg_baselines("train") + tk.seg_baselines("test"))"""),
    ("md", "### 2.2 Theo cấu hình\n\nGộp các lần chạy đủ cửa sổ của cùng cấu hình: trung bình và thấp nhất–cao nhất."),
    ("code", """runs = tk.seg_runs()
configs = tk.seg_configs(runs)
show(configs)"""),
    ("md", "### 2.3 Từng lần chạy\n\nCả các lần chạy thiếu cửa sổ (cột `đủ` = False: chấm trên số cửa sổ có, không so được với dòng khác)."),
    ("code", """cols = ["model", "bản", "suy nghĩ", "cách gọi", "lần", "phía", "cửa sổ", "đủ", "±15 P", "±15 R", "±15 F1",
        "±30 P", "±30 R", "±30 F1", "khớp câu %", "món đoán", "món nhãn", "giây/cửa sổ (trung vị)"]
show(sorted(runs, key=lambda r: (r["phía"], r["model"], r["bản"], r["cách gọi"], r["lần"])), cols)"""),
    ("md", "### 2.4 Biểu quyết nhiều lần chạy\n\nMỗi câu lấy món đa số qua các lần chạy (`segment.vote_labels`); so với trung bình một lần ở bảng 2.2."),
    ("code", """configs_multi = sorted({(r["config"], r["phía"]) for r in runs if r["đủ"]
                        and sum(x["config"] == r["config"] and x["phía"] == r["phía"] and x["đủ"] for x in runs) >= 3})
votes = [v for cfg, side in configs_multi for n in (3, 5) if (v := tk.seg_vote(runs, cfg, side, n))
         and v["biểu quyết"] == n]
show(votes)"""),
    ("md", "### 2.5 So từng cửa sổ test\n\nA = DeepSeek (ép json, t0), B = Qwen cấu hình chốt (ép json, t0). Đổi đường dẫn để so cặp khác."),
    ("code", """A = tk.OUT / "deepseek-flash" / "seg_v1_think-disabled"
B = tk.OUT / "qwen3.8-27b" / "seg_v1_think-disabled_json-on_t0"
show(tk.seg_per_window(A, B, "test"))"""),
    ("md", """### 2.6 Độ trễ khi chạy theo khúc (seg_v2, cách chạy được khi live)

Mỗi khúc 10 phút phải tách xong trước khi khúc sau kết thúc. Chỉ có ở các lần chạy từ 17/11."""),
    ("code", """show(tk.chunk_latency())"""),
    ("md", "## 3. Cả chuỗi (LLM tự tách món rồi điền thẻ)\n\nMón nhãn không ghép được món đoán nào thì tính thẻ rỗng (sai hết)."),
    ("code", """show(tk.e2e_table())"""),
    ("md", "## 4. Token đã dùng\n\nTừ trường `usage` trong từng file câu trả lời; không gồm các lần gọi lỗi hay đã bị ghi đè."),
    ("code", """tokens = tk.token_table()
show(tokens)
for model in sorted({r["model"] for r in tokens}):
    rs = [r for r in tokens if r["model"] == model]
    print(f"{model}: vào {sum(r['token vào'] for r in rs):,}, ra {sum(r['token ra'] for r in rs):,}")"""),
]


def main() -> None:
    nb = new_notebook()
    nb.cells = [new_markdown_cell(src) if kind == "md" else new_code_cell(src) for kind, src in CELLS]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    out = Path(__file__).resolve().parent / "thong_ke.ipynb"
    text = nbformat.writes(nb)
    # giữ source dạng list từng dòng cho diff gọn (như các notebook khác trong repo)
    import json
    d = json.loads(text)
    for c in d["cells"]:
        src = c["source"] if isinstance(c["source"], str) else "".join(c["source"])
        c["source"] = src.splitlines(keepends=True)
    out.write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Ghi {out}")


if __name__ == "__main__":
    main()
