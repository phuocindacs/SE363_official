"""
Chạy thử model/phase.py trên dữ liệu giả, không cần mạng hay dữ liệu thật. Dòng cuối phải là OK.

    python model/test_phase.py

Phần train chạy trên CPU với một RoBERTa rất nhỏ (tạo tại chỗ, trọng số ngẫu nhiên) khi máy có torch + transformers;
không có thì bỏ qua và in lý do (`.venv` của repo không có torch, xem model/README.md để tạo venv thử).
Tách từ underthesea chỉ kiểm khi đã cài.
"""

import contextlib
import io
import json
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase  # noqa: E402

WORDS = {
    "INTRO": "đây là sản phẩm mới của shop tên là",
    "DEMO": "em thoa thử lên tay cho mọi người xem",
    "BENEFIT": "giúp da mịn sáng và giữ ẩm cả ngày",
    "PRICE_DEAL": "giá chỉ còn chín mươi chín nghìn hôm nay",
    "CTA": "các bạn bấm vào giỏ hàng chốt đơn nhanh",
    "QA": "chị hỏi da dầu dùng được không thì được nha",
    "FILLER": "cảm ơn bạn đã vào live chào cả nhà",
}
# phiên → (shop, ngành, label_source, kiểu câu). Shop test: shopA, shopB; dev: shopC.
SESSIONS = {
    "tt_a_1": ("shopA", "my_pham", "reviewed", "s"),
    "tt_a_2": ("shopA", "my_pham", "draft", "s"),          # nháp của shop test → bỏ
    "tt_b_1": ("shopB", "thoi_trang", "manual", "u"),      # còn bản draft → phải chọn manual
    "tt_b_2": ("shopB", "thoi_trang", "gold_corrected", "s"),  # tên cũ → reviewed
    "tt_c_1": ("shopC", "gia_dung", "draft", "s"),
    "tt_d_1": ("shopD", "me_be", "draft", "s"),
    "tt_d_2": ("shopD", "me_be", "silver", "u"),           # tên cũ → draft
    "tt_v_1": ("vinamilk", "thuc_pham", "draft", "s"),     # chỉ train
}
N_UNITS, FIRST, LAST = 30, 5, 25  # câu 5..24 có nhãn, còn lại chỉ làm ngữ cảnh


def quiet(fn, *args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn(*args)
    return buf.getvalue()


def make_data(root: Path) -> tuple[Path, Path, Path]:
    rng = random.Random(1)
    raw, labels = root / "raw", root / "labels"
    raw.mkdir()
    labels.mkdir()
    batches = root / "batches.csv"
    lines = ["stream_id,role,batch,category,shop_group,window_utts"]
    for sid, (shop, cat, source, kind) in SESSIONS.items():
        lines.append(f"{sid},gan,1,{cat},{shop},{LAST - FIRST}")
        units, utts = [], []
        for i in range(N_UNITS):
            ph = rng.choice(phase.PHASES)
            uid = f"{kind}{i + 1:04d}"
            units.append({"utt_id": uid, "start": i * 5.0, "end": i * 5.0 + 4, "text": f"{WORDS[ph]} câu {sid} số {i}"})
            if FIRST <= i < LAST:
                utts.append({"utt_id": uid, "start": i * 5.0, "end": i * 5.0 + 4, "phase": ph, "product_id": "p01",
                             "unsure": i % 7 == 0})
        utts[3]["phase"] = None  # câu bịa chưa gán pha: phải bị bỏ
        units.reverse()  # file câu không theo thứ tự: prepare phải tự xếp theo start
        name = "sentences.json" if kind == "s" else "transcript.json"
        (raw / sid).mkdir()
        if sid != "tt_c_1":  # phiên không có comments.jsonl: cmt rỗng
            cmts = [{"comment_id": f"c{k}", "t": 5.0 * k + 1, "text": f"hỏi  số {k}"} for k in range(0, N_UNITS, 3)]
            cmt_lines = [json.dumps(c, ensure_ascii=False) for c in cmts]
            (raw / sid / "comments.jsonl").write_text("\n".join(cmt_lines) + "\n", encoding="utf-8")
        (raw / sid / name).write_text(json.dumps({"utterances": units}, ensure_ascii=False), encoding="utf-8")
        doc = {"stream_id": sid, "category": cat, "label_source": source, "annotator": "x", "utterances": utts}
        (labels / f"{sid}__x.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    dup = json.loads((labels / "tt_b_1__x.json").read_text(encoding="utf-8"))
    dup.update(label_source="draft", annotator="claude")
    for u in dup["utterances"]:
        u["phase"] = "FILLER"
    (labels / "tt_b_1__claude.json").write_text(json.dumps(dup, ensure_ascii=False), encoding="utf-8")
    batches.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return raw, labels, batches


def test_build_ids() -> None:
    cur, prev, nxt = list(range(10, 20)), [[31, 32, 33], [34, 35]], [[36, 37], [38, 39, 99]]
    assert phase.build_ids(cur, prev, nxt, 64, 0, 2, context=False) == [0, *cur, 2]
    full = phase.build_ids(cur, prev, nxt, 64, 0, 2, context=True)
    assert full == [0, *cur, 2, 2, 31, 32, 33, 34, 35, 2, 2, 36, 37, 38, 39, 99, 2]
    short = phase.build_ids(cur, prev, nxt, 24, 0, 2, context=True)  # còn 8 token ngữ cảnh, mỗi bên 4
    assert len(short) == 24 and short[:11] == [0, *cur], short
    assert short[13:17] == [32, 33, 34, 35], short  # câu trước giữ đoạn cuối (gần câu đang xét)
    assert short[19:23] == [36, 37, 38, 39], short  # câu sau giữ đoạn đầu
    lopsided = phase.build_ids(cur, [[31]], nxt, 24, 0, 2, context=True)  # bên trước ngắn thì bên sau lấy phần dư
    assert lopsided[13:14] == [31] and lopsided[16:21] == [36, 37, 38, 39, 99], lopsided
    long_cur = phase.build_ids(list(range(100)), [], [], 32, 0, 2, context=True)
    assert len(long_cur) <= 32 and long_cur[:3] == [0, 0, 1]
    assert phase.build_ids(list(range(100)), [], [], 32, 0, 2, context=False)[-1] == 2
    # comment: None giữ đúng đầu vào cũ; [] thêm đuôi rỗng; dài quá thì giữ token gần nhất (cuối)
    assert phase.build_ids(cur, prev, nxt, 64, 0, 2, context=True, cmt=None) == full
    assert phase.build_ids(cur, prev, nxt, 64, 0, 2, context=True, cmt=[]) == full[:-1] + [2, 2, 2]
    with_cmt = phase.build_ids(cur, prev, nxt, 64, 0, 2, context=True, cmt=[[71, 72], [73]])
    assert with_cmt == full[:-1] + [2, 2, 71, 72, 73, 2], with_cmt
    assert phase.build_ids(cur, [], [], 64, 0, 2, context=False, cmt=[[71]]) == [0, *cur, 2, 2, 71, 2]
    many = [list(range(1000 + 10 * k, 1000 + 10 * k + 10)) for k in range(10)]  # 100 token comment
    capped = phase.build_ids(cur, prev, nxt, 64, 0, 2, context=True, cmt=many)
    keep = max(0, min(phase.CMT_TOKENS, 64 // 4 - 2, 64 - 32 - 8))
    assert len(capped) <= 64 and capped[:11] == [0, *cur], capped
    assert capped[-1 - keep:-1] == list(range(1100 - keep, 1100)), capped  # giữ comment gần nhất
    big = phase.build_ids(cur, prev, nxt, 256, 0, 2, context=True, cmt=many)
    assert big[-1 - phase.CMT_TOKENS:-1] == list(range(1100 - phase.CMT_TOKENS, 1100)), big
    for n in (16, 24, 32, 64):
        for ctx in (True, False):
            assert len(phase.build_ids(list(range(500)), prev, nxt, n, 0, 2, context=ctx, cmt=many)) <= n


def test_scores() -> None:
    gold = ["CTA", "CTA", "QA", "DEMO"]
    s = phase.scores(gold, ["CTA", "QA", "QA", "QA"])
    assert abs(s["per"]["CTA"]["f1"] - 2 / 3) < 1e-9 and abs(s["per"]["QA"]["f1"] - 0.5) < 1e-9
    assert abs(s["macro_f1"] - (2 / 3 + 0.5 + 0) / 3) < 1e-9  # chỉ tính pha có trong gold
    assert phase.scores(gold, gold)["macro_f1"] == 1.0
    rows = [{"stream_id": f"x{i % 3}", "phase": g} for i, g in enumerate(gold * 3)]
    ci = phase.bootstrap(rows, {"a": [r["phase"] for r in rows], "b": ["CTA"] * len(rows)}, 50)
    assert ci["a"] == (1.0, 1.0) and ci[("b", "a")][1] < 0


def test_prepare(root: Path, raw: Path, labels: Path, batches: Path) -> Path:
    out = root / "phase_data"
    base = ["prepare", "--labels", str(labels), "--raw", str(raw), "--batches", str(batches), "--seg", "none",
            "--test-shops", "shopA,shopB", "--dev-shops", "shopC", "--out", str(out)]
    text = quiet(phase.main, base)
    assert "tt_b_1: dùng tt_b_1__x.json (manual)" in text, text
    data = phase.read_split(out)
    info = json.loads((out / "split.json").read_text(encoding="utf-8"))
    side = {s["stream_id"]: s["side"] for s in info["sessions"]}
    assert side == {"tt_a_1": "test", "tt_a_2": "drop", "tt_b_1": "test", "tt_b_2": "test", "tt_c_1": "dev",
                    "tt_d_1": "train", "tt_d_2": "train", "tt_v_1": "train"}, side
    per_session = LAST - FIRST - 1  # bỏ câu chưa có pha
    assert [len(data[k]) for k in phase.SPLITS] == [3 * per_session, per_session, 3 * per_session]
    assert all(r["source"] in phase.HUMAN for r in data["test"])
    assert {r["source"] for r in data["test"] if r["stream_id"] == "tt_b_2"} == {"reviewed"}
    shops = {k: {r["shop"] for r in data[k]} for k in phase.SPLITS}
    assert not (shops["train"] & shops["test"]) and not (shops["dev"] & shops["test"])
    for r in data["train"] + data["test"]:
        assert r["text"].startswith(WORDS[r["phase"]]), r  # nhãn đúng câu (tt_b_1: bản manual, không phải draft)
        i = int(r["utt_id"][1:]) - 1
        assert r["text"].endswith(f"số {i}")
        assert [p.rsplit(" ", 1)[1] for p in r["prev"]] == [str(j) for j in range(max(0, i - phase.CTX), i)]
        assert [p.rsplit(" ", 1)[1] for p in r["next"]] == [str(j) for j in range(i + 1, min(N_UNITS, i + 1 + phase.CTX))]
        assert r["prev_text"].endswith(f"số {i - 1}") and r["next_text"].endswith(f"số {i + 1}")
    # comment trong [start - 30s, end] của câu, tối đa CMT_MAX gần nhất; comment k ở giây 5k+1 (k = 0, 3, 6...)
    for r in data["train"] + data["dev"] + data["test"]:
        i = int(r["utt_id"][1:]) - 1
        want = [f"hỏi số {k}" for k in range(0, N_UNITS, 3) if 5 * i - 30 <= 5 * k + 1 <= 5 * i + 4][-phase.CMT_MAX:]
        if r["stream_id"] == "tt_c_1":
            want = []
        assert r["cmt_raw"] == want and r["cmt"] == want, (r["id"], r["cmt_raw"], want)
    assert info["cmt_window"] == phase.CMT_WINDOW and info["cmt_max"] == phase.CMT_MAX
    first = next(r for r in data["train"] if r["stream_id"] == "tt_d_2" and r["utt_id"] == f"u{FIRST + 1:04d}")
    assert len(first["prev"]) == phase.CTX  # ngữ cảnh lấy cả câu ngoài cửa sổ gán
    assert first["utt_id"].startswith("u") and first["seg"] == first["text"]

    out2 = root / "phase_draft_test"
    quiet(phase.main, base[:-1] + [str(out2), "--allow-draft-test"])
    assert len(phase.read_split(out2)["test"]) == 4 * per_session
    out3 = root / "phase_auto"
    quiet(phase.main, base[:-4] + ["--dev-shops", "auto", "--dev-frac", "0.3", "--out", str(out3)])
    info3 = json.loads((out3 / "split.json").read_text(encoding="utf-8"))
    assert info3["dev_shops"] and not set(info3["dev_shops"]) & {"shopA", "shopB", "vinamilk"}, info3["dev_shops"]
    # cột use của batches.csv: none = bỏ hẳn, phase = vẫn dùng (chỉ học pha); file không có cột use = all
    lines = batches.read_text(encoding="utf-8").splitlines()
    use = {"tt_d_2": "none", "tt_d_1": "phase"}
    batches_use = root / "batches_use.csv"
    batches_use.write_text("\n".join([lines[0] + ",use"] + [f"{l},{use.get(l.split(',')[0], 'all')}" for l in lines[1:]])
                           + "\n", encoding="utf-8")
    out4 = root / "phase_use"
    text4 = quiet(phase.main, base[:-1] + [str(out4), "--batches", str(batches_use)])
    assert "bỏ tt_d_2: use = none" in text4, text4
    units4 = {s["unit"] for s in json.loads((out4 / "split.json").read_text(encoding="utf-8"))["sessions"]}
    assert "tt_d_2" not in units4 and "tt_d_1" in units4, units4
    for bad in (["--test-shops", "vinamilk"], ["--test-shops", "khongco"]):
        try:
            quiet(phase.main, base[:-4] + bad + ["--out", str(root / "bad")])
        except SystemExit as ex:
            assert ex.code, bad
        else:
            raise AssertionError(f"prepare phải dừng với {bad}")
    return out


def test_windows(root: Path, raw: Path, labels: Path, batches: Path) -> None:
    """Cửa sổ 2 (<phiên>__w2__…, window_no 2): thêm câu vào đúng phía của shop; nháp cửa sổ 2 của shop test bị bỏ."""
    import shutil
    lab2 = root / "labels_w2"
    shutil.copytree(labels, lab2)

    def window2(sid: str, source: str, idx: range, annot: str = "y") -> None:
        kind = SESSIONS[sid][3]
        units = {u["utt_id"]: u for u in json.loads((raw / sid / ("sentences.json" if kind == "s" else "transcript.json"))
                                                     .read_text(encoding="utf-8"))["utterances"]}
        utts = []
        for i in idx:
            uid = f"{kind}{i + 1:04d}"
            ph = next(p for p, w in WORDS.items() if units[uid]["text"].startswith(w))
            utts.append({"utt_id": uid, "start": i * 5.0, "end": i * 5.0 + 4, "phase": ph, "product_id": "p01"})
        doc = {"stream_id": sid, "category": SESSIONS[sid][1], "label_source": source, "annotator": annot,
               "window_no": 2, "window": [idx[0] * 5.0, idx[-1] * 5.0 + 4], "utterances": utts}
        (lab2 / f"{sid}__w2__{annot}.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")

    window2("tt_a_1", "reviewed", range(25, 30))          # shop test, đã duyệt → test
    window2("tt_a_1", "draft", range(25, 30), "claude")   # cùng cửa sổ, nháp → bỏ, chọn bản reviewed
    window2("tt_b_2", "draft", range(0, 5), "claude")     # shop test, nháp → bỏ
    window2("tt_d_1", "draft", range(0, 5), "claude")     # shop train → train
    out = root / "phase_w2"
    text = quiet(phase.main, ["prepare", "--labels", str(lab2), "--raw", str(raw), "--batches", str(batches),
                              "--seg", "none", "--test-shops", "shopA,shopB", "--dev-shops", "shopC",
                              "--out", str(out)])
    assert "tt_a_1#w2: dùng tt_a_1__w2__y.json (reviewed)" in text, text
    assert "cửa sổ thêm" in text, text
    data = phase.read_split(out)
    info = json.loads((out / "split.json").read_text(encoding="utf-8"))
    side = {s["unit"]: s["side"] for s in info["sessions"]}
    assert side["tt_a_1"] == side["tt_a_1#w2"] == "test" and side["tt_b_2#w2"] == "drop", side
    assert side["tt_b_2"] == "test" and side["tt_d_1#w2"] == "train", side
    per_session = LAST - FIRST - 1
    assert [len(data[k]) for k in phase.SPLITS] == [3 * per_session + 5, per_session, 3 * per_session + 5]
    ids = [r["id"] for k in phase.SPLITS for r in data[k]]
    assert len(ids) == len(set(ids)), "mã câu trùng giữa 2 cửa sổ"
    w2 = [r for r in data["test"] if r["unit"] == "tt_a_1#w2"]
    assert len(w2) == 5 and all(r["window"] == 2 and r["stream_id"] == "tt_a_1" for r in w2)
    assert all(r["text"].startswith(WORDS[r["phase"]]) for r in w2)


def test_segmenter() -> None:
    try:
        import underthesea  # noqa: F401
    except ImportError:
        print("bỏ qua kiểm tách từ: chưa cài underthesea")
        return
    seg, info = phase.segmenter("underthesea")
    assert seg("sản phẩm này giúp làm sạch").count("_") >= 1, seg("sản phẩm này giúp làm sạch")
    print(f"tách từ {info}: {seg('các bạn chốt đơn sản phẩm này nha')}")


def test_eval(data: Path) -> None:
    text = quiet(phase.main, ["eval", str(data), "--bootstrap", "50"])
    assert "Naive Bayes, ±1 câu" in text and "macro-F1" in text, text
    assert "Có nhãn nháp" not in text

    # nhiều seed: cfgA đoán đúng hết, cfgB luôn đoán một pha → bảng theo cấu hình + hiệu cfgA − cfgB hơn rõ
    test = phase.read_split(data)["test"]
    runs = data.parent / "runs_seed"
    paths = []
    for name, pred in (("cfgA_s1", None), ("cfgA_s2", None), ("cfgB_s1", "CTA"), ("cfgB_s2", "CTA")):
        (runs / name).mkdir(parents=True, exist_ok=True)
        path = runs / name / "pred_test.jsonl"
        path.write_text("".join(json.dumps({"id": r["id"], "pred": pred or r["phase"]}) + "\n" for r in test),
                        encoding="utf-8")
        paths += ["--pred", str(path)]
    text = quiet(phase.main, ["eval", str(data), *paths, "--bootstrap", "50", "--out", str(runs / "cmp")])
    assert "Theo cấu hình" in text and "cfgA − cfgB" in text and "→ hơn rõ" in text.split("cfgA − cfgB")[1], text
    assert "nhiều seed: mỗi cấu hình chỉ hiện lần chạy đầu" in text, text
    by = json.loads((runs / "cmp" / "report.json").read_text(encoding="utf-8"))["by_config"]
    assert by["cfgA"]["mean"] == 1.0 and by["cfgA"]["sd"] == 0.0 and by["cfgB"]["runs"] == ["cfgB_s1", "cfgB_s2"], by


def test_smooth() -> None:
    import smooth
    P = phase.PHASES
    one = lambda k, p=0.6: [p if x == k else (1 - p) / 6 for x in P]
    probs = [one("INTRO"), one("INTRO"), one("QA", 0.4), one("INTRO"), one("CTA", 0.9), one("CTA", 0.9)]
    assert smooth.viterbi(probs) == [P[max(range(7), key=lambda j: p[j])] for p in probs]  # không phạt = argmax
    assert smooth.viterbi(probs, penalty=2) == ["INTRO"] * 4 + ["CTA"] * 2  # QA lẻ bị nuốt, CTA chắc thì giữ
    assert len(set(smooth.viterbi(probs, penalty=100))) == 1
    seq = [{"start": i * 5.0, "end": i * 5.0 + 4} for i in range(6)]
    segs = smooth.segments(seq, ["INTRO", "INTRO", "QA", "QA", "CTA", "CTA"])
    assert segs == [("INTRO", 0.0, 9.0), ("QA", 10.0, 19.0), ("CTA", 20.0, 29.0)], segs
    assert smooth.match_boundaries([10, 20], [12, 40], 5) == 1


def test_take_sessions() -> None:
    rows = [{"stream_id": f"p{i // 10}", "id": i} for i in range(100)]  # 10 phiên × 10 câu
    half = phase.take_sessions(rows, 0.5, 1)
    assert len(half) == 50 and len({r["stream_id"] for r in half}) == 5, len(half)
    assert phase.take_sessions(rows, 0.5, 1) == half and phase.take_sessions(rows, 0.5, 2) != half
    assert len(phase.take_sessions(rows, 0.25, 1)) == 30  # lấy trọn phiên: vượt mức gần nhất


def tiny_model(root: Path) -> Path | None:
    try:
        import torch  # noqa: F401
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast, RobertaConfig, RobertaForSequenceClassification
    except ImportError as ex:
        print(f"bỏ qua train: thiếu {ex.name} (venv có torch + transformers mới chạy được phần này)")
        return None
    words = sorted({w for text in WORDS.values() for w in text.split()} | {"câu", "số"} | {str(i) for i in range(N_UNITS)}
                   | {f"tt_{x}_{n}" for x in "abcdv" for n in (1, 2)})
    special = ["<s>", "<pad>", "</s>", "<unk>", "<mask>"]
    vocab = {w: i for i, w in enumerate(special + words)}
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<s>", eos_token="</s>", pad_token="<pad>",
                                  unk_token="<unk>", mask_token="<mask>")
    path = root / "tiny"
    tok.save_pretrained(path)
    config = RobertaConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                           intermediate_size=64, max_position_embeddings=66, pad_token_id=1, bos_token_id=0,
                           eos_token_id=2, type_vocab_size=1, num_labels=len(phase.PHASES))
    RobertaForSequenceClassification(config).save_pretrained(path)
    return path


def test_train(root: Path, data: Path) -> None:
    model = tiny_model(root)
    if model is None:
        return
    run = root / "run_ctx"
    text = quiet(phase.main, ["train", str(data), "--model", str(model), "--out", str(run), "--cpu", "--epochs", "6", "--patience", "10",
                              "--batch-size", "8", "--lr", "1e-3", "--max-len", "100", "--prev", "1", "--next", "1",
                              "--bootstrap", "20", "--log-every", "1000"])
    assert "--max-len 100 vượt giới hạn model, dùng 64" in text, text
    for name in ("pred_dev.jsonl", "pred_test.jsonl", "log.jsonl", "config.json", "report.txt", "report.json",
                 "model/config.json"):
        assert (run / name).exists(), name
    split = phase.read_split(data)
    preds = phase.read_preds(run / "pred_test.jsonl")
    assert set(preds) == {r["id"] for r in split["test"]} and set(preds.values()) <= set(phase.PHASES)
    log = [json.loads(line) for line in (run / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert log[-1]["train_loss"] < log[0]["train_loss"], log
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    assert report["split"] == "test" and "run_ctx" in report["models"]

    # 25/11: predict cho phiên bất kỳ phải ra đúng xác suất lúc train dự đoán test (cùng ngữ cảnh, cùng tách từ)
    got = {}
    for row in split["test"]:
        if row["utt_id"].startswith("s"):
            got.setdefault(row["stream_id"], set()).add(row["id"])
    out = root / "predict.jsonl"
    quiet(phase.main, ["predict", "--runs", str(run), str(run), "--sessions", *sorted(got), "--raw", str(root / "raw"),
                       "--seg", "none", "--cpu", "--out", str(out)])
    pred = {json.loads(x)["id"]: json.loads(x)["probs"] for x in out.read_text(encoding="utf-8").splitlines()}
    trained = {json.loads(x)["id"]: json.loads(x)["probs"] for x in (run / "pred_test.jsonl").read_text(
        encoding="utf-8").splitlines()}
    ids = set().union(*got.values())
    assert ids and ids <= set(pred), ids - set(pred)
    worst = max(abs(a - b) for i in ids for a, b in zip(pred[i], trained[i]))
    assert worst < 2e-3, worst

    run0 = root / "run_single"
    quiet(phase.main, ["train", str(data), "--model", str(run / "model"), "--out", str(run0), "--cpu", "--epochs", "1",
                       "--batch-size", "8", "--max-len", "64", "--prev", "0", "--next", "0", "--bootstrap", "0",
                       "--no-save", "--limit", "20", "--select", "last", "--train-frac", "0.5", "--cmt", "2"])
    assert not (run0 / "model").exists() and len(phase.read_preds(run0 / "pred_test.jsonl")) == 5
    text = quiet(phase.main, ["eval", str(data), "--pred", str(run / "pred_test.jsonl"), "--pred",
                              str(run0 / "pred_test.jsonl"), "--bootstrap", "20", "--out", str(root / "cmp")])
    assert "run_ctx" in text and "run_single" in text and "chỉ chấm 5/" in text, text
    assert (root / "cmp" / "report.json").exists()
    print(f"train CPU OK: loss {log[0]['train_loss']:.2f} → {log[-1]['train_loss']:.2f}")


def test_regroup(root: Path, data: Path) -> None:
    g3 = root / "split_g3"
    quiet(phase.main, ["regroup", str(data), "--group", "3", "--out", str(g3)])
    split = phase.read_split(g3)
    assert phase.PHASES == ["BAN", "GIA_CHOT", "KHAC"], phase.PHASES
    assert all(r["phase"] == phase.GROUPS["3"][r["phase7"]] for k in split for r in split[k])
    text = quiet(phase.main, ["eval", str(g3), "--bootstrap", "20"])
    assert "BAN" in text and "INTRO " not in text.split("F1 từng pha")[1], text
    model = tiny_model(root)
    if model is not None:
        run = root / "run_g3"
        quiet(phase.main, ["train", str(g3), "--model", str(model), "--out", str(run), "--cpu", "--epochs", "1",
                           "--batch-size", "8", "--max-len", "64", "--bootstrap", "0", "--no-save"])
        rows = [json.loads(x) for x in (run / "pred_test.jsonl").read_text(encoding="utf-8").splitlines()]
        assert all(len(r["probs"]) == 3 and r["pred"] in phase.PHASES for r in rows), rows[0]
        # 25/11: bỏ một shop train ra, dự đoán cho đúng các câu của shop đó (stacking)
        run = root / "run_g3_oof"
        quiet(phase.main, ["train", str(g3), "--model", str(model), "--out", str(run), "--cpu", "--epochs", "1",
                           "--batch-size", "8", "--max-len", "64", "--bootstrap", "0", "--no-save",
                           "--holdout-shops", "vinamilk"])
        oof = [json.loads(x) for x in (run / "pred_oof.jsonl").read_text(encoding="utf-8").splitlines()]
        assert {r["id"] for r in oof} == {r["id"] for r in split["train"] if r["shop"] == "vinamilk"}, len(oof)
    phase.read_split(data)  # trả bộ nhãn 7 pha cho các test sau
    assert phase.PHASES == phase.PHASES7


def test_pack(root: Path, data: Path) -> None:
    import zipfile
    out = root / "kaggle_phase.zip"
    quiet(phase.main, ["pack", str(data), "--out", str(out)])
    names = set(zipfile.ZipFile(out).namelist())
    assert set(phase.PACK_CODE) <= names and f"data/phase/{data.name}/split.json" in names, names


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    test_build_ids()
    test_scores()
    test_take_sessions()
    test_smooth()
    test_segmenter()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        raw, labels, batches = make_data(root)
        data = test_prepare(root, raw, labels, batches)
        test_windows(root, raw, labels, batches)
        test_eval(data)
        test_pack(root, data)
        test_train(root, data)
        test_regroup(root, data)
    print("OK")


if __name__ == "__main__":
    main()
