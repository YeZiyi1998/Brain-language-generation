"""Llama-2-7B Pereira tuning. Run from project root on CUDA."""

import csv
import gzip
import json
import pickle
import random
import time
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from sub_models import MLP

torch.set_num_threads(4)


class Reader(pickle.Unpickler):
    def find_class(self, m, n):
        if (m, n) in [
            ("numpy", "ndarray"),
            ("numpy", "dtype"),
            ("numpy.core.multiarray", "_reconstruct"),
            ("numpy.core.multiarray", "scalar"),
        ]:
            return super().find_class(m, n)
        raise ValueError((m, n))


name, protocol = sys.argv[1:3]
assert name in ("llama", "qwen") and protocol in ("sample", "passage")
path = "pair/Llama-2-7b-hf" if name == "llama" else "Qwen3-4B"
sample = protocol == "sample"
bs = 8 if sample else 16
beams = 5 if sample else 1
seed = 2021 if sample else 42
random.seed(seed)
torch.manual_seed(seed)
rng = np.random.default_rng(seed)
subject = sys.argv[3]
fold = sys.argv[4]
ref = Path("q24/Pereira") / subject / fold
out = Path("llama_cv5") / subject / fold
out.mkdir(exist_ok=True, parents=True)
tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token


def read(ext):
    import zipfile
    import io

    with zipfile.ZipFile("released.zip") as z:
        return Reader(
            io.BytesIO(
                gzip.decompress(z.read("released/Pereira/" + subject + "." + ext))
            )
        ).load()


words, brain = read("wq.pkl.gz"), read("pca1000.wq.pkl.dic.gz")
stories = list(words)
random.Random(seed).shuffle(stories)
groups = [stories[:118], stories[118:134], stories[134:]]


def pack(stories):
    rows = []
    for s in stories:
        for i, item in enumerate(words[s]):
            w = item["word"]
            for j in range(1, len(w)):
                p = " ".join(a["content"] for a in w[:j]).strip()
                t = " " + w[j]["content"].strip()
                idx = int(w[j]["additional"][0])
                assert len(w[j]["additional"]) == 1 and idx == i
                rows.append((s, i, j, p, t, brain[s]["fmri"][idx]))
    return rows


rows = pack(sorted(words))
idx = {r[:3]: r for r in rows}
ids = json.load(open(ref / "sample_ids.json"))
parts = [[idx[tuple(k)] for k in z] for z in ids]
train, val, test = parts
assert len({r[:3] for z in parts for r in z}) == sum(map(len, parts)) == 1254
groups = [sorted({r[0] for r in z}) for z in parts]
json.dump(ids, open(out / "sample_ids.json", "w"))
seen = {r[:2] for r in train + val}
shared = sum(r[:2] in seen for r in test)
prev = list(csv.DictReader(open(ref / "predictions.csv")))
assert len(prev) == len(test)
while True:
    shuf = [test[i] for i in rng.permutation(len(test))]
    if all(r[:2] != p[:2] for r, p in zip(test, shuf)):
        break
for r, p, c in zip(test, shuf, prev):
    assert list(map(str, (*r[:5], *p[:2]))) == [
        c[k]
        for k in (
            "story",
            "sentence",
            "segment",
            "prompt",
            "target",
            "control_story",
            "control_sentence",
        )
    ]
print("matched", subject, fold, len(test), shared)
print("data", list(map(len, (train, val, test))), flush=True)
assert len(train) + len(val) + len(test) == 1254
assert sample or not set(tuple(r[:2]) for r in train) & set(tuple(r[:2]) for r in test)
json.dump(groups, open(out / "split.json", "w"), default=int)
X = np.stack([r[5] for r in train]).astype("float32")
mu = X.mean(0)
sd = X.std(0).clip(1e-6)
assert np.isfinite(X).all()
if "--check" in sys.argv:
    print(name, protocol, tok.pad_token_id, tok.encode("hello"), tok.encode(" the"))
    sys.exit()
device = "cuda"
print(torch.__version__, torch.cuda.get_device_name(), flush=True)
llm = (
    AutoModelForCausalLM.from_pretrained(
        path,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        attn_implementation="sdpa",
    )
    .to(device)
    .eval()
    .requires_grad_(False)
)
emb = llm.get_input_embeddings()
dim = llm.config.hidden_size


class Prefix(nn.Module):
    def __init__(self):
        super().__init__()
        self.adapter = MLP(
            width,
            dim,
            args=dict(pos=False, dropout=drop, activation="relu", num_layers=2),
        )
        self.boundary = nn.Parameter(
            emb(torch.tensor([tok.encode("<")[-1], tok.encode(">")[-1]], device=device))
            .detach()
            .float()
            .clone()
        )

    def forward(self, x):
        a, b = self.boundary[:, None, :].expand(-1, len(x), -1)
        return torch.stack([a, self.adapter(x[:, :width]), b], dim=1).to(llm.dtype)


def tensor(x):
    return torch.as_tensor(x, device=device)


def batch(rows, source=None):
    ids = []
    starts = []
    ends = []
    for s, i, j, p, t, x in rows:
        before = tok.encode(p, add_special_tokens=(name == "llama"))[-32:]
        target = tok.encode(
            t.strip() if name == "llama" else t, add_special_tokens=False
        )
        assert before and target
        ids.append(before + target)
        starts.append(len(before))
        ends.append(len(ids[-1]))
    tokens = tensor([v + [tok.pad_token_id] * (max(ends) - len(v)) for v in ids])
    x = tensor(
        ((np.stack([r[5] for r in (source or rows)]) - mu) / sd).astype("float32")
    )
    return tokens, tensor(starts), tensor(ends), x


def scores(rows, mode, source=None):
    tokens, starts, ends, x = batch(rows, source)
    inputs = emb(tokens)
    offset = 0
    if mode != "text":
        inputs = torch.cat([net(x), inputs], 1)
        offset = 3
    # Right padding follows all scored labels and cannot affect causal attention.
    h = llm.model(inputs_embeds=inputs, use_cache=False).last_hidden_state
    col = torch.arange(tokens.size(1), device=device)[None]
    i, j = torch.where((col >= starts[:, None]) & (col < ends[:, None]))
    logits = llm.lm_head(h[i, j + offset - 1]).float()
    loss = F.cross_entropy(logits, tokens[i, j], reduction="none")
    total = loss.new_zeros(len(rows)).scatter_add(0, i, loss)
    hit = logits[j == starts[i]].argmax(-1) == tokens[torch.arange(len(rows)), starts]
    return total, ends - starts, hit


@torch.no_grad()
def evaluate(rows, mode, source=None):
    net.eval()
    parts = [
        scores(rows[i : i + 16], mode, source[i : i + 16] if source else None)
        for i in range(0, len(rows), 16)
    ]
    a, n, h = [torch.cat(v).cpu().numpy() for v in zip(*parts)]
    return (
        a,
        h,
        dict(nll=float(a.sum() / n.sum()), top1=float(h.mean()), tokens=int(n.sum())),
    )


def write(file, x):
    tmp = out / (file + ".tmp")
    tmp.write_text(json.dumps(x, indent=2, allow_nan=False))
    tmp.replace(out / file)


configs = dict(
    base=(1000, 0.30, 1e-4),
    small=(128, 0.40, 3e-4),
    compact=(256, 0.4, 3e-4),
    medium=(512, 0.4, 3e-4),
    low=(256, 0.25, 1e-4),
    reg=(1000, 0.50, 1.5e-4),
)


def fit(data, key, fixed=None):
    global net, width, drop
    width, drop, lr = configs[key]
    train = list(data)
    random.seed(seed)
    torch.manual_seed(seed)
    net = Prefix().to(device)
    print("fit", subject, key, len(train), fixed, flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    def update(loss):
        opt.zero_grad(set_to_none=True)
        loss.backward()
        try:
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
        except RuntimeError as exc:
            if "non-finite" not in str(exc):
                raise
            grads = [p.grad for p in net.parameters() if p.grad is not None]
            norm = torch.stack(
                [torch.linalg.vector_norm(x, dtype=torch.float64) for x in grads]
            ).norm()
            if not torch.isfinite(norm):
                raise
            for g in grads:
                g.mul_(min(1.0, 1.0 / (norm.item() + 1e-6)))
            print("float64 norm", norm.item())
        opt.step()

    # Align adapter output to the average continuation embedding on training items only.
    for epoch in range(10):
        random.shuffle(train)
        for i in range(0, len(train), bs):
            tokens, a, b, x = batch(train[i : i + bs])
            z = torch.arange(tokens.size(1), device=device)[None]
            mask = ((z >= a[:, None]) & (z < b[:, None])).unsqueeze(-1)
            goal = (emb(tokens).float() * mask).sum(1) / mask.sum(1)
            update(F.mse_loss(net.adapter(x[:, :width]), goal))
    print("alignment done", flush=True)
    best = float("inf")
    history = []
    for epoch in range(1, (fixed or 50) + 1):
        net.train()
        random.shuffle(train)
        start = time.time()
        for i in range(0, len(train), bs):
            state = torch.cuda.get_rng_state()
            try:
                a, n, _ = scores(train[i : i + bs], "brain")
                update(a.sum() / n.sum())
            except RuntimeError as exc:
                if "non-finite" not in str(exc):
                    raise
                print("retry math SDPA", epoch, i, flush=True)
                torch.cuda.set_rng_state(state)
                from torch.nn.attention import sdpa_kernel, SDPBackend

                with sdpa_kernel(SDPBackend.MATH):
                    a, n, _ = scores(train[i : i + bs], "brain")
                    update(a.sum() / n.sum())

        if fixed is not None:
            print("refit", epoch, "of", fixed)
            continue
        metric = evaluate(val, "brain")[2]
        assert np.isfinite(metric["nll"])
        history.append(metric)
        print(key, epoch, metric, flush=True)
        if metric["nll"] < best:
            best = metric["nll"]
            chosen = epoch
        if epoch - chosen >= 10:
            break
    if fixed is None:
        return dict(
            key=key, params=configs[key], epoch=chosen, nll=best, history=history
        )


search = out / "search.json"
runs = json.loads(search.read_text()) if search.exists() else {}
for key in configs:
    if key not in runs:
        runs[key] = fit(train, key)
        write("search.json", runs)
win = min(runs.values(), key=lambda x: x["nll"])
write("selection.json", win)
chosen = win["epoch"]
history = win["history"]
full = train + val
assert len(full) in (1003, 1004)
X = np.stack([r[5] for r in full]).astype("float32")
mu = X.mean(0)
sd = X.std(0).clip(1e-6)
fit(full, win["key"], chosen)
net.eval()
torch.save(
    dict(
        state=net.state_dict(),
        mu=torch.tensor(mu),
        sd=torch.tensor(sd),
        epoch=chosen,
        params=win["params"],
    ),
    out / "adapter.pt",
)
real = evaluate(test, "brain")[0]
ctrl = evaluate(test, "perm", shuf)[0]
assert np.isfinite(real).all() and np.isfinite(ctrl).all()
wins = int((real < ctrl).sum())
ties = int((real == ctrl).sum())
with open(out / "predictions.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "subject",
            "story",
            "sentence",
            "segment",
            "control_story",
            "control_sentence",
            "real_total_nll",
            "permuted_total_nll",
            "win",
        ]
    )
    for r, p, a, b in zip(test, shuf, real, ctrl):
        w.writerow(
            [
                subject,
                *r[:3],
                *p[:2],
                float(a),
                float(b),
                float(a < b) + 0.5 * float(a == b),
            ]
        )
m = dict(
    subject=subject,
    dataset="Pereira",
    model="Llama-2-7B",
    wins=wins,
    ties=ties,
    n=len(test),
    win_rate=(wins + 0.5 * ties) / len(test),
    epoch=chosen,
    seed=seed,
    counts=list(map(len, parts)),
    validation=history,
)
print("RESULT", subject, wins, ties, len(test), m["win_rate"])

m.update(
    config=win["key"],
    params=win["params"],
    refit=len(full),
    shared=shared,
    fold=int(fold),
    split="sample_cv5",
    matched=True,
)
write("metrics.json", m)


@torch.no_grad()
def decode(mode):
    result = []
    for i in range(0, len(test), bs):
        z = test[i : i + bs]
        ids, a, b, x = batch(z, shuf[i : i + bs] if mode == "perm" else None)
        n = int(a.max())
        k = torch.arange(n, device=device)[None, :] - (n - a[:, None])
        inp = emb(ids.gather(1, k.clamp(min=0)))
        mask = (k >= 0).long()
        if mode != "text":
            inp = torch.cat([net(x), inp], 1)
            mask = torch.cat(
                [torch.ones(len(z), 3, dtype=mask.dtype, device=device), mask], 1
            )
        seq = llm.generate(
            inputs_embeds=inp,
            attention_mask=mask,
            max_new_tokens=int((b - a).max()),
            num_beams=5,
            length_penalty=0.3,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            use_cache=True,
        )
        result.extend(
            tok.decode(v[:count], skip_special_tokens=True).strip()
            for v, count in zip(seq.tolist(), (b - a).tolist())
        )
    return result


pred = [decode(mode) for mode in ("brain", "perm", "text")]
with open(out / "generations.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(
        ["story", "sentence", "segment", "prompt", "target", "brain", "perm", "text"]
    )
    for i, r in enumerate(test):
        w.writerow([*r[:5], *[z[i] for z in pred]])
