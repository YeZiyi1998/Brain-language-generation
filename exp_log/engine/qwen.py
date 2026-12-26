"""BrainLLM single-participant Qwen3 port. Run from project root on CUDA."""

import csv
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


name = "qwen"
protocol = "sample"
bs = 8
sample = True
beams = 5
seed = 2021
path = "Qwen3-4B"
tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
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
            position_index=nt > 1,
            args=dict(pos=nt > 1, dropout=drop, activation="relu", num_layers=depth),
        )
        self.boundary = nn.Parameter(
            emb(torch.tensor([tok.encode("<")[-1], tok.encode(">")[-1]], device=device))
            .detach()
            .float()
            .clone()
        )

    def forward(self, x):
        a, b = self.boundary[:, None, :].expand(-1, len(x), -1)
        return torch.cat(
            [a[:, None], self.adapter(x[..., :width], nt > 1), b[:, None]], dim=1
        ).to(llm.dtype)


def tensor(x):
    return torch.as_tensor(x, device=device)


def batch(rows, source=None):
    ids = []
    starts = []
    ends = []
    for s, i, j, p, t, x in rows:
        before = encoded[p]
        target = encoded["t", t]
        assert target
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
        offset = nt + 2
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
        a / n,
        h,
        dict(nll=float(a.sum() / n.sum()), top1=float(h.mean()), tokens=int(n.sum())),
    )


@torch.inference_mode()
def decode(mode, test, shuf, beams):
    generations = []
    for base in range(0, len(test), bs):
        rows = test[base : base + bs]
        ids, a, b, x = batch(rows, shuf[base : base + bs] if mode == "perm" else None)
        width = int(a.max())
        k = torch.arange(width, device=device)[None, :] - (width - a[:, None])
        inp = emb(ids.gather(1, k.clamp(min=0)))
        mask = (k >= 0).long()
        if mode != "text":
            inp = torch.cat([net(x), inp], 1)
            mask = torch.cat(
                [torch.ones(len(rows), nt + 2, dtype=mask.dtype, device=device), mask],
                1,
            )
        seq = llm.generate(
            inputs_embeds=inp,
            attention_mask=mask,
            max_new_tokens=int((b - a).max()),
            num_beams=beams,
            length_penalty=0.3,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            use_cache=True,
        )
        for seq_i, count in zip(seq.tolist(), (b - a).tolist()):
            generations.append(
                tok.decode(seq_i[:count], skip_special_tokens=True).strip()
            )
    return generations


def fit(data, key, fixed=None):
    global net, width, drop, depth
    width, drop, depth, lr, pre = configs[key]
    print("fit", len(data), key, fixed, flush=True)
    torch.manual_seed(seed)
    random.seed(seed)
    train = data.copy()
    net = Prefix().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr)

    def update(loss):
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()

    # Align adapter output to the average continuation embedding on training items only.
    resume = (
        torch.load(resume_path, weights_only=True, map_location="cpu")
        if resume_path.exists()
        else None
    )
    for epoch in range(0 if resume else pre):
        random.shuffle(train)
        for i in range(0, len(train), bs):
            tokens, a, b, x = batch(train[i : i + bs])
            z = torch.arange(tokens.size(1), device=device)[None]
            mask = ((z >= a[:, None]) & (z < b[:, None])).unsqueeze(-1)
            goal = (emb(tokens).float() * mask).sum(1) / mask.sum(1)
            update(F.mse_loss(net.adapter(x[..., :width], nt > 1).mean(1), goal))
    print("alignment done", flush=True)
    best = float("inf")
    history = []
    start_epoch = 1
    if resume:
        assert resume["params"] == configs[key] and resume["fixed"] == fixed
        net.load_state_dict(resume["state"])
        opt.load_state_dict(resume["opt"])
        train = [data[i] for i in resume["order"]]
        random.setstate(resume["random"])
        torch.set_rng_state(resume["cpu"])
        torch.cuda.set_rng_state(resume["cuda"])
        start_epoch = resume["epoch"] + 1
        history = resume["history"]
        best = resume["best"]
        chosen = resume["chosen"]
        print("resumed at", start_epoch)
    positions = {r[:3]: i for i, r in enumerate(data)}

    def checkpoint():
        if len(data) < 2500:
            return
        tmp = resume_path.with_suffix(".part")
        torch.save(
            dict(
                state=net.state_dict(),
                opt=opt.state_dict(),
                params=configs[key],
                fixed=fixed,
                order=[positions[r[:3]] for r in train],
                random=random.getstate(),
                cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(),
                history=history,
                best=best,
                epoch=epoch,
                chosen=0 if fixed else chosen,
            ),
            tmp,
        )
        tmp.replace(resume_path)

    for epoch in range(start_epoch, (fixed or 25) + 1):
        net.train()
        random.shuffle(train)
        start = time.time()
        for i in range(0, len(train), bs):
            a, n, _ = scores(train[i : i + bs], "brain")
            update(a.sum() / n.sum())

        if fixed is not None:
            checkpoint()
            print("refit", epoch, "of", fixed, flush=True)
            continue
        metric = evaluate(val, "brain")[2]
        history.append(metric)
        print(key, epoch, metric, "sec", round(time.time() - start, 2), flush=True)
        if metric["nll"] < best:
            best = metric["nll"]
            chosen = epoch
        if epoch - chosen >= 4:
            break
        if epoch % 2 == 0:
            checkpoint()
    if fixed is None:
        return dict(
            key=key, params=configs[key], history=history, best_epoch=chosen, nll=best
        )


dataset, subject, f = sys.argv[1:]
fold = int(f) - 1
protocol = "sample" if dataset == "Pereira" else "grouped_target_window"
out = Path("q24" if dataset == "Pereira" else "qclean") / dataset / subject / f
out.mkdir(parents=True, exist_ok=True)
from split import prepare

nt, mu, sd, rows, train, val, test, shared, groups, parts = prepare(
    dataset, subject, fold, out, seed, Reader
)
encoded = {}
for _, _, _, p, t, _ in rows:
    if p not in encoded:
        encoded[p] = tok.encode(p, add_special_tokens=False)[-32:] or [
            tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
        ]
    if ("t", t) not in encoded:
        encoded["t", t] = tok.encode(t, add_special_tokens=False)

configs = json.loads(Path(__file__).with_name("qwen.json").read_text())[str(out)]
runs = {}
for key in configs:
    resume_path = out / (key + ".resume.pt")
    runs[key] = fit(train, key)
(out / "search.json").write_text(json.dumps(runs))
resume_path = out / "final.resume.pt"
rng = np.random.default_rng(seed)
winner = min(runs.values(), key=lambda r: r["nll"])
chosen = winner["best_epoch"]
history = winner["history"]
print("locked", winner["key"], chosen, winner["nll"])
json.dump(winner, open(out / "selection.json", "w"), indent=2)
full = train + val
X = np.stack([r[5] for r in full]).astype("float32")
mu = X.mean(0)
sd = X.std(0).clip(1e-6)
fit(full, winner["key"], chosen)
net.eval()
torch.save(
    dict(
        state=net.state_dict(),
        mu=torch.tensor(mu),
        sd=torch.tensor(sd),
        config=winner["params"],
        epoch=chosen,
    ),
    out / "adapter.pt",
)
# Sample protocol: permute trials, excluding any matching source sentence.
if sample:
    while True:
        shuf = [test[i] for i in rng.permutation(len(test))]
        if all(r[:2] != t[:2] for r, t in zip(test, shuf)):
            break
else:
    assert all(test[i][:2] == test[i + 1][:2] for i in range(0, len(test), 2))
    order = rng.permutation(len(test) // 2)
    perm = np.empty_like(order)
    perm[order] = np.roll(order, 1)
    shuf = [test[2 * perm[i // 2] + i % 2] for i in range(len(test))]
assert all(r[:2] != s[:2] for r, s in zip(test, shuf))
res = {
    m: evaluate(test, m, shuf if m == "perm" else None)
    for m in ["brain", "perm", "text"]
}
metrics = {m: o[2] for m, o in res.items()}
metrics.update(
    dataset=dataset,
    subject=subject,
    refit=len(full),
    shared=shared,
    selected=winner["key"],
    model=name,
    split=protocol,
    beams=beams,
    seed=seed,
    batch=bs,
    best_epoch=chosen,
    validation=history,
    counts=list(map(len, (train, val, test))),
    gpu=torch.cuda.get_device_name(),
)
for m in ["perm", "text"]:
    delta = res[m][0] - res["brain"][0]
    win = (delta > 0) + 0.5 * (delta == 0)
    chunks = np.array(
        [[win[i] for i, r in enumerate(test) if r[0] == s] for s in groups[2]],
        dtype=object,
    )
    sums = np.array([sum(v) for v in chunks])
    counts = np.array([len(v) for v in chunks])
    idx = rng.integers(0, len(sums), (5000, len(sums)))
    metrics["vs_" + m] = dict(
        win=float(win.mean()),
        ties=int((delta == 0).sum()),
        ci95=np.quantile(
            sums[idx].sum(1) / counts[idx].sum(1), [0.025, 0.975]
        ).tolist(),
    )
if len(groups[2]) == 1:
    for k in ["vs_perm", "vs_text"]:
        metrics[k]["ci95"] = None
json.dump(metrics, open(out / "metrics.json", "w"), indent=2)
print("test", metrics["vs_perm"])
with open(out / "predictions.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "story",
            "sentence",
            "segment",
            "prompt",
            "target",
            "control_story",
            "control_sentence",
            "brain_nll",
            "perm_nll",
            "text_nll",
            "brain_hit",
            "perm_hit",
            "text_hit",
        ]
    )
    for i, r in enumerate(test):
        w.writerow(
            [
                *r[:5],
                *shuf[i][:2],
                *[v[0][i] for v in res.values()],
                *[int(v[1][i]) for v in res.values()],
            ]
        )


# Reference-length capped beam decoding. No target words are supplied to the LM.
from collections import Counter

pred = {m: decode(m, test, shuf, beams) for m in res}


def unigram(ref, hyp):
    r = ref.lower().split()
    h = hyp.lower().split()
    return sum((Counter(r) & Counter(h)).values()) / max(len(r), 1)


for m, values in pred.items():
    metrics[m]["word_recall"] = float(
        np.mean([unigram(r[4], g) for r, g in zip(test, values)])
    )
    metrics[m]["exact"] = sum(g == r[4].strip() for r, g in zip(test, values))
with open(out / "generations.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(
        ["story", "sentence", "segment", "prompt", "target", "brain", "perm", "text"]
    )
    for i, r in enumerate(test):
        w.writerow([*r[:5], *[v[i] for v in pred.values()]])
json.dump(metrics, open(out / "metrics.json", "w"), indent=2)
print("finished", name, protocol, chosen, metrics["vs_perm"], flush=True)
