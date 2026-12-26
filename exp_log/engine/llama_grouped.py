"""Llama-2 grouped experiments on Huth and Narratives."""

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

sys.path.insert(0, "upstream/language_generation/src")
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


name = "llama"
protocol = "grouped_target_window"
bs = 8
sample = True
beams = 5
seed = 2021
path = "pair/Llama-2-7b-hf"
dataset, subject = sys.argv[1:3]
rootdir = Path("llama_grouped") / dataset / subject
rootdir.mkdir(parents=True, exist_ok=True)
out = rootdir
fold = 0
width = 1000
drop = 0.5
depth = 2
random.seed(seed)
torch.manual_seed(seed)
tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
from split import prepare

nt, mu, sd, rows, train, val, test, shared, groups, parts = prepare(
    dataset, subject, fold, out, seed, Reader
)
ref = Path("qclean") / dataset / subject / "1"
assert json.load(open(ref / "sample_ids.json")) == json.load(
    open(out / "sample_ids.json")
)
assert list(map(len, parts)) == json.load(open(ref / "audit.json"))["counts"]
print("matched", len(test), flush=True)
mu = 0.0
sd = 1.0
tok.pad_token = tok.eos_token
encoded = {}
for _, _, _, p, t, _ in rows:
    if p not in encoded:
        encoded[p] = tok.encode(p, add_special_tokens=False)[:32]
    if ("t", t) not in encoded:
        encoded["t", t] = tok.encode(t.strip(), add_special_tokens=False)[:32]
assert all(encoded["t", r[4]] for r in rows)
if "--check" in sys.argv:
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
            position_index=nt > 1,
            args=dict(pos=nt > 1, dropout=drop, activation="relu", num_layers=depth),
        )
        self.boundary = nn.Parameter(
            torch.randn(2, dim, device=device) * llm.config.initializer_range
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
    bos = emb(torch.full((len(rows), 1), tok.bos_token_id, device=device))
    offset = 1
    if mode != "text":
        inputs = torch.cat([net(x), inputs], 1)
        offset = nt + 3
    inputs = torch.cat([bos, inputs], 1)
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
        bos = emb(torch.full((len(rows), 1), tok.bos_token_id, device=device))
        inp = torch.cat([bos, inp], 1)
        mask = torch.cat(
            [torch.ones(len(rows), 1, dtype=mask.dtype, device=device), mask], 1
        )
        seq = llm.generate(
            inputs_embeds=inp,
            attention_mask=mask,
            max_new_tokens=32,
            min_new_tokens=4,
            num_beams=beams,
            repetition_penalty=2.0,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            use_cache=True,
        )
        for seq_i, count in zip(seq.tolist(), (b - a).tolist()):
            generations.append(
                tok.decode(seq_i[:count], skip_special_tokens=True).strip()
            )
    return generations


def save(x, path):
    temp = path.with_suffix(".tmp")
    torch.save(x, temp)
    temp.replace(path)


def step(loss, clip):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    try:
        torch.nn.utils.clip_grad_norm_(net.parameters(), clip, error_if_nonfinite=True)
    except RuntimeError as e:
        if "non-finite" not in str(e):
            raise
        grads = [v.grad for v in net.parameters() if v.grad is not None]
        norm = torch.stack(
            [torch.linalg.vector_norm(g, dtype=torch.float64) for g in grads]
        ).norm()
        if not torch.isfinite(norm):
            raise
        for g in grads:
            g.mul_(min(1.0, clip / (norm.item() + 1.0e-6)))
        print("float64 norm", norm.item(), flush=True)
    opt.step()


configs = json.load(open(Path(__file__).with_name(dataset + ".json")))


def dump(x, p):
    tmp = p.with_suffix(".writing")
    tmp.write_text(json.dumps(x, indent=2, allow_nan=False))
    tmp.replace(p)


def shuffled(seed0):
    generator = np.random.default_rng(seed0)
    while True:
        src = [val[i] for i in generator.permutation(len(val))]
        if all(t[:2] != r[:2] for t, r in zip(src, val)):
            return src


control = shuffled(100)


def winrate(obs, ctrl):
    assert np.isfinite(obs).all() and np.isfinite(ctrl).all()
    return float(((obs < ctrl) + 0.5 * (obs == ctrl)).mean())


def setup(k, data):
    global width, drop, depth, mu, sd, net, lr, prelr, warm
    width, drop, depth, lr, prelr, warm, norm = configs[k]
    random.seed(seed)
    torch.manual_seed(seed)
    mu = 0.0
    sd = 1.0
    if norm:
        x = np.stack([r[5] for r in data])
        mu = x.mean(0)
        sd = x.std(0).clip(1e-6)
    net = Prefix().to(device)


def fit(k, data, limit, refit=False):
    global opt
    p = rootdir / ("refit" if refit else k)
    p.mkdir(exist_ok=True)
    setup(k, data)
    train = list(data)
    print("fit", k, limit, len(train), flush=True)
    best_path = p / "best.pt"
    resume = p / "resume.pt"
    history = []
    start = 1
    best = -1.0
    chosen = 0
    if not resume.exists():
        opt = torch.optim.Adam(net.parameters(), lr=prelr)
        for epoch in range(warm):
            random.shuffle(train)
            for i in range(0, len(train), bs):
                block = train[i : i + bs]
                _, _, _, x = batch(block)
                ids = tensor(
                    [
                        encoded[r[3]] + [tok.pad_token_id] * (32 - len(encoded[r[3]]))
                        for r in block
                    ]
                )
                goal = emb(ids).float().mean(1, keepdim=True).expand(-1, nt, -1)
                step(F.mse_loss(net.adapter(x[..., :width]), goal), 0.1)
            print("warmup", epoch + 1, flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    if resume.exists():
        ck = torch.load(resume, map_location="cpu", weights_only=True)
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        history = ck["history"]
        best = ck["best"]
        chosen = ck["chosen"]
        start = len(history) + 1
        lookup = {r[:3]: r for r in train}
        train = [lookup[k] for k in ck["order"]]
        random.setstate(ck["random"])
        torch.cuda.set_rng_state(ck["gpu"])
    for epoch in range(start, limit + 1):
        net.train()
        random.shuffle(train)
        timer = time.time()
        for i in range(0, len(train), bs):
            block = train[i : i + bs]
            state = torch.cuda.get_rng_state()
            try:
                a, n, _ = scores(block, "brain")
                step(a.sum() / n.sum(), 10.0)
            except RuntimeError as e:
                if "non-finite" not in str(e):
                    raise
                from torch.nn.attention import sdpa_kernel, SDPBackend

                torch.cuda.set_rng_state(state)
                with sdpa_kernel(SDPBackend.MATH):
                    a, n, _ = scores(block, "brain")
                    step(a.sum() / n.sum(), 10.0)

        if refit:
            chosen = epoch
            history.append(epoch)
        else:
            obs, _, v = evaluate(val, "brain")
            v["win"] = winrate(obs, evaluate(val, "perm", control)[0])
            history.append(v)
            if v["win"] > best or (
                v["win"] == best and v["nll"] < history[chosen - 1]["nll"]
            ):
                best = v["win"]
                chosen = epoch
                save(net.state_dict(), best_path)
        save(
            dict(
                net=net.state_dict(),
                opt=opt.state_dict(),
                chosen=chosen,
                best=best,
                history=history,
                order=[(r[0], int(r[1]), int(r[2])) for r in train],
                random=random.getstate(),
                gpu=torch.cuda.get_rng_state(),
            ),
            resume,
        )
        print(k, epoch, "best", best, "seconds", time.time() - timer, flush=True)
        dump(dict(key=k, epoch=chosen, win=best, history=history), p / "progress.json")
    return dict(key=k, epoch=chosen, win=best, history=history)


def rank(r):
    return (-r["win"], r["history"][r["epoch"] - 1]["nll"])


slots = 3 if dataset == "Huth" else 1
stops = (
    (3, 6, 10)
    if dataset == "Narratives"
    else (4, 9, 15)
    if subject == "1"
    else (3, 6, 12)
)
for slot in range(slots):
    out = rootdir / str(slot)
    out.mkdir(exist_ok=True)
    if (out / "candidate.json").exists():
        continue
    pool = list(configs)[slot * 6 : slot * 6 + 6]
    for stop, keep in zip(stops, (2, 1, 1)):
        records = []
        for k in pool:
            if (rootdir / k / "invalid.json").exists():
                continue
            try:
                records.append(fit(k, train, stop))
            except RuntimeError as e:
                if "non-finite" not in str(e):
                    raise
                print("unstable candidate", k, stop, e, flush=True)
                dump(dict(reason=str(e), stage=stop), rootdir / k / "invalid.json")
        assert records, "no stable candidates"
        pool = [r["key"] for r in sorted(records, key=rank)[:keep]]
        dump(records, out / f"stage{stop}.json")
    r = records[0]
    k = r["key"]
    setup(k, train)
    net.load_state_dict(torch.load(rootdir / k / "best.pt", weights_only=True))
    net.eval()
    obs, _, _ = evaluate(val, "brain")
    r["check"] = [
        winrate(obs, evaluate(val, "perm", shuffled(j))[0]) for j in range(101, 106)
    ]
    r["avg"] = float(np.mean(r["check"]))
    dump(r, out / "candidate.json")
candidates = [
    json.load(open(rootdir / str(i) / "candidate.json")) for i in range(slots)
]
winner = min(candidates, key=lambda x: (-x["avg"], rank(x)))
chosen = winner["epoch"]
k = winner["key"]
history = winner["history"]
out = rootdir / "final"
out.mkdir(exist_ok=True)
dump(winner, out / "selection.json")
fit(k, train + val, chosen, True)
net.eval()
save(dict(state=net.state_dict(), params=configs[k], epoch=chosen), out / "adapter.pt")
rng = np.random.default_rng(seed)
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
previous = list(csv.DictReader(open(ref / "predictions.csv")))
assert len(previous) == len(test)
for r, c, q in zip(test, shuf, previous):
    assert list(map(str, (*r[:3], *c[:2]))) == [
        q[k]
        for k in ("story", "sentence", "segment", "control_story", "control_sentence")
    ]
print("controls matched")
res = {
    m: evaluate(test, m, shuf if m == "perm" else None)
    for m in ["brain", "perm", "text"]
}
metrics = {m: o[2] for m, o in res.items()}
metrics.update(
    dataset=dataset,
    subject=subject,
    refit=len(train) + len(val),
    shared=shared,
    selected=k,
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
