"""Vẽ các hình của báo cáo từ số liệu đã đo (đều lấy từ slide thuyết trình và README các thư mục, ghi nguồn cạnh số).

    python docs/bao_cao/ve_hinh.py
Không có số nào ở đây là số mới: sửa số thì phải sửa ở nguồn rồi mới sửa ở đây.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent / "hinh"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "DejaVu Sans", "axes.grid": True, "grid.alpha": .25, "axes.axisbelow": True})
BLUE, ORANGE, GREY, RED, GREEN = "#2f6fb0", "#e08a2c", "#9aa1ad", "#c8453f", "#3a9a6a"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)


# 1. Pha: macro-F1 trên test 5 shop (3.884 câu, chữ PhoWhisper); hiệu LightGBM - PhoBERT theo phiên (slide 10)
fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.7), gridspec_kw={"width_ratios": [1, 1.15]})
names = ["Naive Bayes\n±1 câu", "PhoBERT\n(5 model)", "PhoBERT\n+ LightGBM"]
vals = [0.72, 0.785, 0.815]
b = ax[0].bar(names, vals, color=[GREY, BLUE, ORANGE], width=.62)
for r, v in zip(b, vals):
    ax[0].text(r.get_x() + r.get_width() / 2, v + .006, f"{v:.3f}".replace(".", ","), ha="center", fontsize=8.5)
ax[0].set_ylim(0.6, 0.86); ax[0].set_ylabel("Macro-F1 (3 nhóm pha)"); ax[0].set_title("(a) Ba mô hình pha", fontsize=9)
shops = ["bibomart", "locknlock", "ugreen", "prettyskin", "yody"]
diff = [0.014, 0.017, 0.016, 0.022, 0.073]
ax[1].barh(shops, diff, color=ORANGE, height=.6)
for i, d in enumerate(diff):
    ax[1].text(d + .002, i, "+" + f"{d:.3f}".replace(".", ","), va="center", fontsize=8.5)
ax[1].set_xlim(0, 0.09); ax[1].set_xlabel("Macro-F1 của LightGBM trừ PhoBERT"); ax[1].set_title("(b) Theo từng phiên test", fontsize=9)
save(fig, "fig_pha.pdf")

# 2. Tách món: F1 biên đầu món trên tập kiểm tra giữ riêng, 90 biên (slide 11)
fig, ax = plt.subplots(figsize=(6.2, 2.7))
labels = ["Ngẫu nhiên\ncùng số biên", "Đổi ghim giỏ", "Qwen v2c\n+ soát 240 s", "Gemini 3 Flash v2c\n+ soát 240 s"]
a15, a30 = [0.12, 0.34, 0.69, 0.73], [0.24, 0.47, 0.79, 0.84]
x = range(len(labels)); w = .36
b1 = ax.bar([i - w / 2 for i in x], a15, w, color=BLUE, label="±15 giây")
b2 = ax.bar([i + w / 2 for i in x], a30, w, color=ORANGE, label="±30 giây")
for bars in (b1, b2):
    for r in bars:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + .012, f"{r.get_height():.2f}".replace(".", ","), ha="center", fontsize=8)
ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=8); ax.set_ylim(0, 1); ax.set_ylabel("F1 biên đầu món"); ax.legend(frameon=False, loc="upper left")
save(fig, "fig_tachmon.pdf")

# 3. Clip: Hit@0.5 của công thức xếp hạng và độ phủ khi đưa mọi clip Đạt + Tạm (slide 15)
fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.7), gridspec_kw={"width_ratios": [1.25, 1]})
cats = ["Ngẫu nhiên", "60 giây\nđầu món", "Công thức"]
lab, gem = [42, 51, 66], [41, 44, 55]
x = range(3); w = .36
b1 = ax[0].bar([i - w / 2 for i in x], lab, w, color=BLUE, label="Món theo nhãn")
b2 = ax[0].bar([i + w / 2 for i in x], gem, w, color=ORANGE, label="Món Gemini tách")
for bars in (b1, b2):
    for r in bars:
        ax[0].text(r.get_x() + r.get_width() / 2, r.get_height() + 1, f"{int(r.get_height())}%", ha="center", fontsize=8)
ax[0].set_xticks(list(x)); ax[0].set_xticklabels(cats, fontsize=8); ax[0].set_ylim(0, 85); ax[0].set_ylabel("Hit@0,5 so với clip nhãn")
ax[0].legend(frameon=False, fontsize=8, loc="upper left"); ax[0].set_title("(a) Một clip mỗi món", fontsize=9)
cov = [94, 82]
b = ax[1].bar(["Món theo nhãn\n(3,7 clip/món)", "Món Gemini tách\n(3,6 clip/món)"], cov, color=[BLUE, ORANGE], width=.55)
for r, v in zip(b, ["94% (67/71)", "82% (58/71)"]):
    ax[1].text(r.get_x() + r.get_width() / 2, r.get_height() + 1.5, v, ha="center", fontsize=8.5)
ax[1].set_ylim(0, 110); ax[1].set_ylabel("Món có clip trùng clip nhãn"); ax[1].set_title("(b) Đưa mọi clip Đạt + Tạm", fontsize=9)
save(fig, "fig_clip.pdf")

# 4. Chi phí LLM mỗi giờ live theo phòng, số proxy báo về, phòng từ 8/12 (slide 20)
fig, ax = plt.subplots(figsize=(6.2, 2.5))
rooms = ["CeraVe\n11/12", "Roborock\n9/12", "Norinpham\n12/12", "Maonau99\n12/12", "Samsung\n11/12", "Prettyskin\nphát lại ×5"]
usd = [0.60, 0.60, 0.47, 0.44, 0.43, 0.39]
b = ax.bar(rooms, usd, color=[BLUE] * 5 + [GREY], width=.6)
for r, v in zip(b, usd):
    ax.text(r.get_x() + r.get_width() / 2, v + .012, f"{v:.2f}".replace(".", ","), ha="center", fontsize=8.5)
ax.set_ylim(0, .72); ax.set_ylabel("USD mỗi giờ live"); ax.tick_params(axis="x", labelsize=8)
save(fig, "fig_chiphi.pdf")

# 5. Chọn đúng giá chốt: số món đúng (slide 13)
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.5))
ax[0].bar(["Số tiền nói\nsau cùng", "Gemini v7"], [39, 67], color=[GREY, ORANGE], width=.55)
ax[0].errorbar([1], [67], yerr=[[0], [1]], color="k", capsize=4, lw=1)
ax[0].text(0, 40.5, "39", ha="center", fontsize=8.5); ax[0].text(1, 69, "67–68", ha="center", fontsize=8.5)
ax[0].set_ylim(0, 90); ax[0].set_ylabel("Số món đúng giá chốt"); ax[0].set_title("(a) Tập phát triển, 81 món có giá", fontsize=9)
ax[1].bar(["Số tiền nói\nsau cùng", "Gemini v7"], [4, 11], color=[GREY, ORANGE], width=.55)
ax[1].errorbar([1], [11], yerr=[[1], [1]], color="k", capsize=4, lw=1)
ax[1].text(0, 4.6, "4", ha="center", fontsize=8.5); ax[1].text(1, 12.6, "10–12", ha="center", fontsize=8.5)
ax[1].set_ylim(0, 20); ax[1].set_title("(b) Tập kiểm tra, cả chuỗi, 18 món", fontsize=9)
save(fig, "fig_gia.pdf")
print("đã vẽ", sorted(p.name for p in OUT.glob("*.pdf")))
