"""
Train PhoBERT phân loại pha (7 nhãn, như model/phase.py) trên TPU bằng JAX: Kaggle TPU VM v5e-8 (8 chip).

    python model/phase_tpu.py train data/phase/split --out runs/ctx2          # trên Kaggle, xem model/kaggle_phase_tpu.ipynb
    python model/phase_tpu.py train data/phase/split --out runs/thu --cpu --limit 200 --epochs 1   # thử logic, không cần TPU

Chỉ có `train`. `prepare`, `pack`, `eval` vẫn là của model/phase.py (dữ liệu, chia shop, báo cáo dùng chung), file
dự đoán `pred_*.jsonl` và `report.*` ghi ra cùng định dạng nên `phase.py eval` đọc được.

Vì sao JAX mà không phải PyTorch trên TPU: JAX là đường gốc của TPU (cả bước train được jit thành một chương
trình XLA, không có phí dispatch từng op); PyTorch/XLA đã bị Google tuyên bố thay bằng TorchTPU (còn rất mới), và
transformers 5.x (bản dự án ghim) đã bỏ Flax, nên phần model được dựng lại ở đây: RoBERTa encoder + đầu phân loại
của RobertaForSequenceClassification, trọng số lấy từ bản PyTorch của HF trên CPU. Lúc bắt đầu chạy có bước tự đối
chiếu logits JAX với PyTorch (float32); lệch thì dừng ngay, khỏi train cả buổi trên model nối sai (`--no-check` để bỏ).

Khác bản GPU (`phase.py train`), để biết khi so số:
  - bf16 thay fp16 (không cần GradScaler): phép nhân ma trận chạy bf16, cộng dồn và LayerNorm/softmax float32,
    trọng số và trạng thái tối ưu float32. `--compute-dtype float32` để chạy float32 (chậm hơn).
  - Chia dữ liệu: --batch-size là batch TOÀN CỤC, chia đều cho 8 chip (data parallel qua sharding, XLA tự cộng
    gradient). Loss vẫn tính trên cả batch toàn cục nên cùng nghĩa với bản 1 GPU.
  - Hình dạng tensor phải tĩnh để XLA không biên dịch lại: độ dài chuỗi làm tròn lên bội của --bucket (64), batch
    cuối không đủ bị bỏ (< batch-size câu mỗi epoch, trộn lại mỗi epoch), batch dev/test được đệm cho đủ.
  - Lần chạy đầu biên dịch mỗi hình dạng khoảng nửa đến một phút; --epochs chạy tiếp thì nhanh. Cache biên dịch
    nằm ở thư mục JAX_COMPILATION_CACHE_DIR nếu đặt.
  - Dropout, AdamW (decay 0,01 trừ bias/LayerNorm), warmup rồi giảm tuyến tính, cắt gradient 1,0, trọng số lớp,
    chọn epoch theo dev macro-F1 và dừng sớm: giữ đúng như bản GPU.

Chỉ một process giữ được TPU: đừng `import jax` trong kernel notebook, chỉ chạy file này bằng subprocess.

Đổi code thì đổi VERSION: notebook Kaggle dừng nếu code trong Input khác bản nó cần.
"""

import argparse
import collections
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase  # noqa: E402  (dữ liệu, build_ids, scores, report... dùng chung với bản GPU)

VERSION = "2026-11-13a"

DECAY = {"w", "word", "pos", "type"}  # tên lá được decay; bias ("b"), LayerNorm ("g", "b") thì không
ROBERTA_TYPES = ("roberta", "xlm-roberta", "camembert")
PARITY_TOL = 2e-3                     # lệch logits tối đa giữa JAX và PyTorch (cả hai float32)


# ---------------------------------------------------------------- trọng số: PyTorch ⇄ cây tham số JAX

def build_spec(cfg, prefix: str) -> list[tuple[str, tuple, bool]]:
    """Bảng (khoá trong state_dict của PyTorch, đường dẫn trong cây tham số JAX, có chuyển vị không).
    Linear của PyTorch lưu [ra, vào]; bên JAX lưu [vào, ra] để nhân thẳng x @ w."""
    spec = []

    def add(tkey, path, transpose=False):
        spec.append((tkey, path, transpose))

    e = f"{prefix}embeddings."
    add(e + "word_embeddings.weight", ("emb", "word"))
    add(e + "position_embeddings.weight", ("emb", "pos"))
    add(e + "token_type_embeddings.weight", ("emb", "type"))
    add(e + "LayerNorm.weight", ("emb", "ln", "g"))
    add(e + "LayerNorm.bias", ("emb", "ln", "b"))
    for i in range(cfg.num_hidden_layers):
        base = f"{prefix}encoder.layer.{i}."
        for name, tk in (("q", "attention.self.query"), ("k", "attention.self.key"), ("v", "attention.self.value"),
                         ("o", "attention.output.dense"), ("i", "intermediate.dense"), ("f", "output.dense")):
            add(base + tk + ".weight", ("layers", i, name, "w"), True)
            add(base + tk + ".bias", ("layers", i, name, "b"))
        add(base + "attention.output.LayerNorm.weight", ("layers", i, "ln1", "g"))
        add(base + "attention.output.LayerNorm.bias", ("layers", i, "ln1", "b"))
        add(base + "output.LayerNorm.weight", ("layers", i, "ln2", "g"))
        add(base + "output.LayerNorm.bias", ("layers", i, "ln2", "b"))
    add("classifier.dense.weight", ("cls", "dense", "w"), True)
    add("classifier.dense.bias", ("cls", "dense", "b"))
    add("classifier.out_proj.weight", ("cls", "out", "w"), True)
    add("classifier.out_proj.bias", ("cls", "out", "b"))
    return spec


def set_path(tree: dict, path: tuple, value) -> None:
    node = tree
    for key in path[:-1]:
        node = node[key] if isinstance(node, list) else node.setdefault(key, {})
    node[path[-1]] = value


def get_path(tree, path: tuple):
    for key in path:
        tree = tree[key]
    return tree


def torch_to_params(model, cfg) -> tuple[dict, list]:
    """Trọng số của model PyTorch (CPU) → cây numpy float32 cho JAX, kèm bảng ánh xạ để chép ngược khi lưu."""
    import numpy as np

    sd = model.state_dict()
    base = getattr(model, "base_model_prefix", "roberta")
    prefix = base + "." if any(k.startswith(base + ".") for k in sd) else ""
    spec = build_spec(cfg, prefix)
    missing = [t for t, _, _ in spec if t not in sd]
    if missing:
        raise RuntimeError(f"State dict của model thiếu {len(missing)} khoá, vd {missing[:3]}. Khoá có trong model: "
                           f"{[k for k in sd][:6]}... (cấu trúc model khác bản code này đã viết cho)")
    params: dict = {"layers": [{} for _ in range(cfg.num_hidden_layers)]}
    for tkey, path, transpose in spec:
        arr = sd[tkey].detach().cpu().float().numpy()
        set_path(params, path, np.ascontiguousarray(arr.T if transpose else arr))
    return params, spec


def params_to_torch(model, params, spec) -> None:
    """Chép tham số JAX (numpy) ngược vào model PyTorch để save_pretrained, đúng định dạng HF."""
    import numpy as np
    import torch

    new = {}
    for tkey, path, transpose in spec:
        arr = np.asarray(get_path(params, path))
        new[tkey] = torch.from_numpy(np.ascontiguousarray(arr.T if transpose else arr))
    model.load_state_dict(new, strict=False)  # strict=False: buffer như position_ids không nằm trong bảng


# ---------------------------------------------------------------- model JAX

def make_forward(cfg, dtype):
    """(params, ids [B, L], mask [B, L], key | None) → logits [B, số nhãn]. key = None là chế độ eval (không dropout).
    Nhân ma trận ở `dtype` (bf16 trên TPU) với cộng dồn float32; LayerNorm, softmax, phần dư float32."""
    import jax
    import jax.numpy as jnp

    if getattr(cfg, "hidden_act", "gelu") != "gelu":
        raise ValueError(f"hidden_act {cfg.hidden_act}: bản JAX chỉ viết cho gelu (PhoBERT dùng gelu)")
    heads = cfg.num_attention_heads
    head_dim = cfg.hidden_size // heads
    eps = cfg.layer_norm_eps
    pad = cfg.pad_token_id
    hid_p = cfg.hidden_dropout_prob
    att_p = cfg.attention_probs_dropout_prob
    cls_p = getattr(cfg, "classifier_dropout", None)
    cls_p = hid_p if cls_p is None else cls_p

    def ln(x, p):
        x = x.astype(jnp.float32)
        mu = x.mean(-1, keepdims=True)
        var = jnp.square(x - mu).mean(-1, keepdims=True)
        return (x - mu) * jax.lax.rsqrt(var + eps) * p["g"] + p["b"]

    def dense(x, p):
        return jnp.dot(x.astype(dtype), p["w"].astype(dtype), preferred_element_type=jnp.float32) + p["b"]

    def drop(x, rate, key):
        if key is None or rate <= 0.0:
            return x
        keep = jax.random.bernoulli(key, 1.0 - rate, x.shape)
        return jnp.where(keep, x / (1.0 - rate), 0.0)

    def forward(params, ids, mask, key=None):
        B, L = ids.shape

        def k(n):
            return None if key is None else jax.random.fold_in(key, n)

        # vị trí của RoBERTa: đếm các token không phải pad, bắt đầu sau pad_token_id
        real = (ids != pad).astype(jnp.int32)
        pos = jnp.cumsum(real, axis=1) * real + pad
        e = params["emb"]
        h = ln(e["word"][ids] + e["pos"][pos] + e["type"][0], e["ln"])
        h = drop(h, hid_p, k(0))
        bias = (1.0 - mask.astype(jnp.float32))[:, None, None, :] * -1e9
        for i, p in enumerate(params["layers"]):
            q = dense(h, p["q"]).reshape(B, L, heads, head_dim)
            kk = dense(h, p["k"]).reshape(B, L, heads, head_dim)
            v = dense(h, p["v"]).reshape(B, L, heads, head_dim)
            s = jnp.einsum("bqhd,bkhd->bhqk", q.astype(dtype), kk.astype(dtype),
                           preferred_element_type=jnp.float32) / math.sqrt(head_dim) + bias
            a = drop(jax.nn.softmax(s, axis=-1), att_p, k(10 + 4 * i))
            c = jnp.einsum("bhqk,bkhd->bqhd", a.astype(dtype), v.astype(dtype),
                           preferred_element_type=jnp.float32).reshape(B, L, heads * head_dim)
            h = ln(drop(dense(c, p["o"]), hid_p, k(11 + 4 * i)) + h, p["ln1"])
            f = jax.nn.gelu(dense(h, p["i"]), approximate=False)
            h = ln(drop(dense(f, p["f"]), hid_p, k(12 + 4 * i)) + h, p["ln2"])
        x = drop(h[:, 0], cls_p, k(1))                     # token <s>
        x = jnp.tanh(dense(x, params["cls"]["dense"]))
        x = drop(x, cls_p, k(2))
        return dense(x, params["cls"]["out"])

    return forward


def decay_mask(params):
    import jax

    return jax.tree_util.tree_map_with_path(lambda path, _: getattr(path[-1], "key", None) in DECAY, params)


# ---------------------------------------------------------------- dữ liệu: hình dạng tĩnh

def bucket_len(n: int, step: int, cap: int) -> int:
    """Làm tròn độ dài lên bội của step (tối đa cap) để chỉ có vài hình dạng cần biên dịch."""
    return min(cap, -(-n // step) * step)


def collate(seqs: list[list[int]], pad: int, step: int, cap: int):
    import numpy as np

    width = bucket_len(max(map(len, seqs)), step, cap)
    ids = np.full((len(seqs), width), pad, dtype=np.int32)
    mask = np.zeros((len(seqs), width), dtype=np.int32)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = s
        mask[i, :len(s)] = 1
    return ids, mask


def train_batches(rng: random.Random, lengths: list[int], batch: int) -> list[list[int]]:
    """Trộn, rồi xếp theo độ dài trong từng khúc để ít đệm; chỉ giữ batch đủ `batch` câu (hình dạng tĩnh)."""
    order = list(range(len(lengths)))
    rng.shuffle(order)
    out = []
    chunk = batch * 50
    for c in range(0, len(order), chunk):
        part = sorted(order[c:c + chunk], key=lambda i: lengths[i])
        out += [part[i:i + batch] for i in range(0, len(part) - batch + 1, batch)]
    rng.shuffle(out)
    return out


# ---------------------------------------------------------------- train

def cmd_train(args) -> None:
    import numpy as np
    import jax
    import jax.numpy as jnp
    import torch
    import transformers
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    PHASES, SHORT = phase.PHASES, phase.SHORT
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)  # đầu phân loại khởi tạo ngẫu nhiên: cùng seed thì cùng giá trị
    data_dir = Path(args.data)
    info = json.loads((data_dir / "split.json").read_text(encoding="utf-8"))
    data = phase.read_split(data_dir)
    if info["segmenter"]["name"] == "none" and "phobert" in args.model.lower():
        print("!!! Dữ liệu chưa tách từ (--seg none) mà model là PhoBERT: chỉ dùng để thử pipeline")
    if max(args.prev, args.next) > info["ctx"]:
        sys.exit(f"--prev/--next tối đa {info['ctx']} (dữ liệu chỉ lưu {info['ctx']} câu mỗi bên)")
    train = [r for r in data["train"] if not (args.drop_unsure and r["unsure"])]
    dev, test = data["dev"], data["test"]
    if args.limit:
        rng = random.Random(args.seed)
        train = rng.sample(train, min(args.limit, len(train)))
        dev = rng.sample(dev, min(args.limit // 4, len(dev)))
        test = rng.sample(test, min(args.limit // 4, len(test)))
    if not train:
        sys.exit("Tập train trống")

    # --- thiết bị: mọi chip của một host, chia batch theo trục "data"
    devs = jax.devices("cpu") if args.cpu else jax.devices()
    if not args.cpu and devs[0].platform != "tpu":
        sys.exit(f"JAX không thấy TPU (thấy {devs[0].platform}). Kaggle: Settings → Accelerator → TPU VM v5e-8, "
                 "và không import jax ở nơi khác trong notebook (một process mới giữ được TPU).")
    n_dev = len(devs)
    if args.batch_size % n_dev:
        sys.exit(f"--batch-size {args.batch_size} phải chia hết cho số chip ({n_dev}): thử {n_dev * max(1, args.batch_size // n_dev)}")
    if len(train) < args.batch_size:
        sys.exit(f"Chỉ có {len(train)} câu train, ít hơn batch {args.batch_size}")
    mesh = Mesh(np.array(devs), ("data",))
    repl = NamedSharding(mesh, P())
    bsh = NamedSharding(mesh, P("data"))
    eval_batch = -(-max(64, args.batch_size) // n_dev) * n_dev
    dtype = jnp.bfloat16 if args.compute_dtype == "bfloat16" else jnp.float32
    print(f"phase_tpu.py {VERSION} | jax {jax.__version__} | {n_dev} × {devs[0].device_kind} ({devs[0].platform}) "
          f"| {args.compute_dtype} | train {len(train)}, dev {len(dev)}, test {len(test)} câu "
          f"| ngữ cảnh {args.prev} trước, {args.next} sau | batch {args.batch_size} ({args.batch_size // n_dev}/chip)",
          flush=True)

    # --- tokenizer + trọng số PyTorch (CPU)
    tok = AutoTokenizer.from_pretrained(args.model)
    label2id = {k: i for i, k in enumerate(PHASES)}
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(PHASES), id2label=dict(enumerate(PHASES)), label2id=label2id,
        dtype=torch.float32, attn_implementation="eager")
    model.eval()
    cfg = model.config
    if cfg.model_type not in ROBERTA_TYPES:
        sys.exit(f"Model {cfg.model_type}: bản JAX chỉ viết cho họ RoBERTa ({', '.join(ROBERTA_TYPES)})")
    limit = cfg.max_position_embeddings - ((cfg.pad_token_id or 0) + 1)  # vị trí của RoBERTa bắt đầu sau pad_token_id
    max_len = min(args.max_len, limit)
    if max_len < args.max_len:
        print(f"--max-len {args.max_len} vượt giới hạn model, dùng {max_len}")
    bos = tok.bos_token_id if tok.bos_token_id is not None else tok.cls_token_id
    eos = tok.eos_token_id if tok.eos_token_id is not None else tok.sep_token_id
    pad = tok.pad_token_id
    if pad != cfg.pad_token_id:
        sys.exit(f"pad của tokenizer ({pad}) khác pad_token_id của model ({cfg.pad_token_id})")
    context = bool(args.prev or args.next)

    cache: dict[str, list[int]] = {}

    def ids_of(text: str) -> list[int]:
        if text not in cache:
            cache[text] = tok(text, add_special_tokens=False)["input_ids"]
        return cache[text]

    def encode(rows: list[dict]) -> list[list[int]]:
        return [phase.build_ids(ids_of(r["seg"]), [ids_of(t) for t in r["prev"][-args.prev:]] if args.prev else [],
                                [ids_of(t) for t in r["next"][:args.next]], max_len, bos, eos, context) for r in rows]

    t0 = time.time()
    enc = {"train": encode(train), "dev": encode(dev), "test": encode(test)}
    lengths = [len(x) for x in enc["train"]]
    srt = sorted(lengths)
    print(f"Mã hoá {len(cache)} câu khác nhau trong {time.time() - t0:.0f}s; độ dài trung vị {srt[len(srt) // 2]}, "
          f"p95 {srt[int(0.95 * (len(srt) - 1))]}, chạm trần {max_len}: {sum(n >= max_len for n in srt) / len(srt):.0%}; "
          f"làm tròn lên bội của {args.bucket} → {len({bucket_len(n, args.bucket, max_len) for n in srt})} hình dạng",
          flush=True)
    y_train = np.array([label2id[r["phase"]] for r in train], dtype=np.int32)

    # --- tham số lên TPU (nhân bản đủ trên mọi chip: model 135M tham số ~0,5 GB, thừa chỗ trong 16 GB HBM)
    np_params, spec = torch_to_params(model, cfg)
    params = jax.device_put(np_params, repl)
    forward = make_forward(cfg, dtype)

    if not args.no_check:  # đối chiếu với PyTorch: cả hai float32, độ chính xác cao nhất cho phép nhân ma trận
        n_chk = n_dev * max(1, 8 // n_dev)
        ids, mask = collate([enc["train"][i % len(enc["train"])] for i in range(n_chk)], pad, 1, max_len)
        with torch.no_grad():
            ref = model(input_ids=torch.from_numpy(ids).long(), attention_mask=torch.from_numpy(mask).long()
                        ).logits.float().numpy()
        fwd32 = make_forward(cfg, jnp.float32)
        check = jax.jit(lambda p, i, m: fwd32(p, i, m, None), in_shardings=(repl, bsh, bsh), out_shardings=repl)
        with jax.default_matmul_precision("highest"):
            got = np.asarray(check(params, ids, mask))
        err = float(np.abs(got - ref).max())
        print(f"Đối chiếu JAX với PyTorch (float32, {n_chk} câu): lệch logits tối đa {err:.2e} (ngưỡng {PARITY_TOL:.0e})",
              flush=True)
        if not err < PARITY_TOL:
            raise RuntimeError(f"JAX lệch PyTorch {err:.2e} > {PARITY_TOL:.0e}: model JAX nối sai hoặc trọng số chép sai; "
                               "dừng trước khi train. (--no-check để bỏ qua nếu chắc)")

    # --- loss có trọng số lớp, AdamW viết tay (giống torch.optim.AdamW), cắt gradient, warmup + giảm tuyến tính
    counts = collections.Counter(y_train.tolist())
    if args.class_weight == "none":
        cw = np.ones(len(PHASES), dtype=np.float32)
    else:
        power = 0.5 if args.class_weight == "sqrt" else 1.0
        w = [(len(y_train) / (len(PHASES) * max(counts[i], 1))) ** power for i in range(len(PHASES))]
        mean = sum(w) / len(w)
        cw = np.array([x / mean for x in w], dtype=np.float32)
        print("Trọng số lớp: " + ", ".join(f"{k} {x:.2f}" for k, x in zip(PHASES, cw)))
    cw = jnp.asarray(cw)
    per_epoch = len(train) // args.batch_size
    steps = per_epoch * args.epochs
    warmup = max(1, int(args.warmup * steps))
    mask_tree = decay_mask(params)
    b1, b2, adam_eps, wd = 0.9, 0.999, 1e-8, 0.01
    tmap = jax.tree_util.tree_map

    def loss_fn(p, ids, mask, y, key):
        logp = jax.nn.log_softmax(forward(p, ids, mask, key).astype(jnp.float32), axis=-1)
        nll = -jnp.take_along_axis(logp, y[:, None], axis=1)[:, 0]
        wy = cw[y]
        return (wy * nll).sum() / wy.sum()

    def train_step(p, opt, ids, mask, y, key):
        s = opt["step"]
        loss, g = jax.value_and_grad(loss_fn)(p, ids, mask, y, jax.random.fold_in(key, s))
        gnorm = jnp.sqrt(sum(jnp.sum(jnp.square(x)) for x in jax.tree_util.tree_leaves(g)))
        g = tmap(lambda x: x * jnp.minimum(1.0, 1.0 / (gnorm + 1e-6)), g)
        sf = s.astype(jnp.float32)  # số bước đã làm: bước đầu lr = 0 như LambdaLR của bản GPU
        lr = args.lr * jnp.where(sf < warmup, sf / warmup, jnp.maximum(0.0, (steps - sf) / max(1, steps - warmup)))
        t = sf + 1.0
        bc1, bc2 = 1.0 - b1 ** t, 1.0 - b2 ** t
        m = tmap(lambda m_, g_: b1 * m_ + (1.0 - b1) * g_, opt["m"], g)
        v = tmap(lambda v_, g_: b2 * v_ + (1.0 - b2) * jnp.square(g_), opt["v"], g)
        p = tmap(lambda p_, m_, v_, d: (p_ * (1.0 - lr * wd) if d else p_) - lr / bc1 * m_ / (jnp.sqrt(v_ / bc2) + adam_eps),
                 p, m, v, mask_tree)
        return p, {"m": m, "v": v, "step": s + 1}, loss, gnorm

    train_j = jax.jit(train_step, in_shardings=(repl, repl, bsh, bsh, bsh, repl),
                      out_shardings=(repl, repl, repl, repl), donate_argnums=(0, 1))
    eval_j = jax.jit(lambda p, ids, mask: jax.nn.softmax(forward(p, ids, mask, None).astype(jnp.float32), axis=-1),
                     in_shardings=(repl, bsh, bsh), out_shardings=repl)
    opt = {"m": tmap(jnp.zeros_like, params), "v": tmap(jnp.zeros_like, params),
           "step": jax.device_put(np.int32(0), repl)}
    dropout_key = jax.device_put(jax.random.PRNGKey(args.seed), repl)

    def predict(p, seqs: list[list[int]]) -> list[list[float]]:
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        probs = np.zeros((len(seqs), len(PHASES)), dtype=np.float32)
        for c in range(0, len(order), eval_batch):
            idx = order[c:c + eval_batch]
            padded = idx + [idx[-1]] * (eval_batch - len(idx))  # đệm cho đủ batch: hình dạng tĩnh, bỏ kết quả đệm
            ids, mask = collate([seqs[i] for i in padded], pad, args.bucket, max_len)
            probs[idx] = np.asarray(eval_j(p, ids, mask))[:len(idx)]
        return probs.tolist()

    def labels_of(probs: list[list[float]]) -> list[str]:
        return [PHASES[max(range(len(p)), key=p.__getitem__)] for p in probs]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "log.jsonl").open("w", encoding="utf-8")
    rng = random.Random(args.seed)
    best_f1, best_params, best_epoch, bad = -1.0, None, 0, 0
    run_start = time.time()
    for epoch in range(1, args.epochs + 1):
        t0, seen = time.time(), 0
        total, n_loss = jnp.zeros(()), 0
        batches = train_batches(rng, lengths, args.batch_size)
        for b, idx in enumerate(batches, 1):
            ids, mask = collate([enc["train"][i] for i in idx], pad, args.bucket, max_len)
            params, opt, loss, _ = train_j(params, opt, ids, mask, y_train[idx], dropout_key)
            total = total + loss * len(idx)
            seen += len(idx)
            n_loss += len(idx)
            if b % args.log_every == 0 or b == len(batches):
                cur = float(total) / n_loss  # float() chờ TPU xong: chỉ làm lúc in log
                print(f"epoch {epoch} bước {b}/{len(batches)} loss {cur:.3f} {seen / (time.time() - t0):.0f} câu/s",
                      flush=True)
        if epoch == 1:
            print("(tốc độ epoch 1 gồm thời gian biên dịch các hình dạng; từ epoch 2 nhanh hơn nhiều)", flush=True)
        train_loss = float(total) / max(n_loss, 1)
        entry = {"epoch": epoch, "train_loss": train_loss, "seconds": time.time() - t0}
        if dev:
            dev_pred = labels_of(predict(params, enc["dev"]))
            s = phase.scores([r["phase"] for r in dev], dev_pred)
            entry.update(dev_macro_f1=s["macro_f1"], dev_acc=s["acc"])
            print(f"== epoch {epoch}: loss {train_loss:.3f}, dev macro-F1 {s['macro_f1']:.3f}, acc {s['acc']:.0%} "
                  "| " + " ".join(f"{SHORT[k]} {v['f1']:.2f}" for k, v in s["per"].items())
                  + f" | {time.time() - t0:.0f}s", flush=True)
            if s["macro_f1"] > best_f1:
                best_f1, best_epoch, bad = s["macro_f1"], epoch, 0
                best_params = jax.device_get(params)
            else:
                bad += 1
        else:
            best_epoch = epoch
            print(f"== epoch {epoch}: loss {train_loss:.3f} (không có dev, giữ epoch cuối) | {time.time() - t0:.0f}s",
                  flush=True)
        log.write(json.dumps(entry) + "\n")
        log.flush()
        if dev and bad >= args.patience:
            print(f"Dừng sớm: dev không tăng {args.patience} epoch liền")
            break
    log.close()
    final = jax.device_put(best_params, repl) if best_params is not None else params
    print(f"Dùng epoch {best_epoch}" + (f" (dev macro-F1 {best_f1:.3f})" if dev else "")
          + f"; train mất {(time.time() - run_start) / 60:.1f} phút", flush=True)

    for name, rows in (("dev", dev), ("test", test)):
        if not rows:
            continue
        probs = predict(final, enc[name])
        with (out / f"pred_{name}.jsonl").open("w", encoding="utf-8") as f:
            for r, p, label in zip(rows, probs, labels_of(probs)):
                f.write(json.dumps({"id": r["id"], "phase": r["phase"], "pred": label,
                                    "probs": [round(x, 4) for x in p]}, ensure_ascii=False) + "\n")
    if not args.no_save:  # chép ngược vào model PyTorch để lưu đúng định dạng HF (dùng lại được ở demo)
        params_to_torch(model, jax.device_get(final), spec)
        model.save_pretrained(out / "model")
        tok.save_pretrained(out / "model")
    config = {"version": VERSION, "framework": "jax", "args": {k: v for k, v in vars(args).items() if k != "func"},
              "max_len_used": max_len, "best_epoch": best_epoch, "best_dev_macro_f1": best_f1 if dev else None,
              "segmenter": info["segmenter"], "split": {k: info[k] for k in ("test_shops", "dev_shops", "train_only_shops", "created")},
              "jax": jax.__version__, "torch": torch.__version__, "transformers": transformers.__version__,
              "devices": f"{n_dev} × {devs[0].device_kind}"}
    (out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # báo cáo trên đúng các câu đã dự đoán (với --limit chỉ là mẫu)
    data_eval = {"train": data["train"], "dev": dev, "test": test}
    split = "test" if test else "dev"
    preds = phase.read_preds(out / f"pred_{split}.jsonl") if (out / f"pred_{split}.jsonl").exists() else {}
    text, result = phase.report(data_eval, split, {out.name: preds} if preds else {}, args.bootstrap)
    print("\n" + text)
    (out / "report.txt").write_text(text + "\n", encoding="utf-8")
    (out / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("train", help="fine-tune PhoBERT trên TPU (JAX)")
    p.add_argument("data", help="thư mục phase.py prepare ghi ra")
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="vinai/phobert-base-v2")
    p.add_argument("--prev", type=int, default=2, help="số câu trước làm ngữ cảnh")
    p.add_argument("--next", type=int, default=2, help="số câu sau làm ngữ cảnh")
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--bucket", type=int, default=64, help="độ dài chuỗi làm tròn lên bội số này (ít hình dạng cần biên dịch)")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=32, help="batch TOÀN CỤC, chia đều cho các chip (phải chia hết)")
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--warmup", type=float, default=0.1, help="tỉ lệ số bước tăng dần lr")
    p.add_argument("--patience", type=int, default=2, help="dừng khi dev macro-F1 không tăng chừng này epoch")
    p.add_argument("--class-weight", default="sqrt", choices=["sqrt", "inv", "none"])
    p.add_argument("--drop-unsure", action="store_true", help="bỏ câu unsure khỏi train")
    p.add_argument("--compute-dtype", default="bfloat16", choices=["bfloat16", "float32"])
    p.add_argument("--limit", type=int, default=0, help="chỉ lấy chừng này câu train (dev, test 1/4) để chạy thử")
    p.add_argument("--no-save", action="store_true", help="không lưu model (~540 MB)")
    p.add_argument("--no-check", action="store_true", help="bỏ bước đối chiếu logits với PyTorch lúc bắt đầu")
    p.add_argument("--cpu", action="store_true", help="chạy bằng CPU (thử logic, không cần TPU)")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--bootstrap", type=int, default=1000, help="số lần lấy mẫu lại cho khoảng tin cậy (0 = bỏ)")
    p.add_argument("--seed", type=int, default=363)
    p.set_defaults(func=cmd_train)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
