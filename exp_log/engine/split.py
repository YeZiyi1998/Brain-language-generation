"""Construct the recorded partitions and persist IDs for paired evaluation."""

import gzip
import json
import random
import numpy as np


def prepare(dataset, subject, fold, out, seed, Reader):
    saveids = sample = True
    import zipfile

    nt = 1 if dataset == "Pereira" else 4
    archive = zipfile.ZipFile("released.zip")

    def read(stem, ext):
        with gzip.GzipFile(
            fileobj=archive.open(f"released/{dataset}/{stem}.{ext}.gz")
        ) as f:
            return Reader(f).load()

    def load(stem):
        return read(stem, "wq.pkl"), read(stem, "pca1000.wq.pkl.dic")

    if dataset == "Narratives":
        stories = json.load(open("upstream/dataset_info/u2s.json"))[subject]
    else:
        words, brain = load(subject)
        stories = (
            list(words)
            if dataset == "Pereira"
            else [
                x
                for x in words
                if x in json.load(open("upstream/dataset_info/Huth.json"))
            ]
        )
    windows = {}

    def pack(stories):
        rows = []
        for s in stories:
            if dataset == "Narratives":
                ws, br = load(s)
                items, signal = ws[subject], br[subject]["fmri"]
                del ws, br
            else:
                items, signal = words[s], brain[s]["fmri"]
            for i, item in enumerate(items):
                w = item["word"]
                for j in range(1, len(w)):
                    p = " ".join(a["content"] for a in w[:j]).strip()
                    t = " " + w[j]["content"].strip()
                    if not t.strip():
                        continue
                    if dataset == "Huth":
                        p, t = p.lower(), t.lower()
                    ids = w[j]["additional"]
                    assert len(ids) == nt
                    x = np.stack([signal[int(k)] for k in ids]).astype("float32")
                    assert x.shape == (nt, 1000), x.shape
                    windows[s, i, j] = tuple(ids)
                    rows.append((s, i, j, p, t, x))
        print(
            dataset,
            subject,
            len(rows),
            nt,
            "empty prompt",
            sum(not r[3] for r in rows),
            flush=True,
        )
        return rows

    if dataset == "Pereira":
        rows = pack(stories)
        random.Random(seed).shuffle(rows)
        folds = [rows[k::5] for k in range(5)]
        test = folds[fold]
        val = folds[(fold + 1) % 5]
        train = sum([folds[(fold + k) % 5] for k in (2, 3, 4)], [])
        assert max(map(len, folds)) - min(map(len, folds)) <= 1
        assert len({r[:3] for r in train + val + test}) == len(rows)
        seen = {t[:2] for t in train + val}
        shared = sum(r[:2] in seen for r in test)
        groups = [sorted({r[0] for r in z}) for z in (train, val, test)]
        if saveids:
            json.dump(
                [[list(r[:3]) for r in z] for z in (train, val, test)],
                open(out / "sample_ids.json", "w"),
                default=int,
            )
        parts = [train, val, test]
    else:
        import hashlib

        rows = pack(stories)

        def identifiers(r):
            return (
                " ".join(r[4].casefold().split()),
                (r[0], tuple(map(int, windows[r[:3]]))),
                hashlib.sha256(r[5].tobytes()).digest(),
            )

        keys = [identifiers(r) for r in rows]
        parent = list(range(len(rows)))

        def leader(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for col in zip(*keys):
            owners = {}
            for i, x in enumerate(col):
                a, b = leader(i), leader(owners.setdefault(x, i))
                if a != b:
                    parent[a] = b
        pieces = {}
        for i in range(len(rows)):
            pieces.setdefault(leader(i), []).append(i)
        blocks = list(pieces.values())
        rand = random.Random(seed)
        rand.shuffle(blocks)
        parts = [[], [], []]
        for g in blocks:
            ratios = [0.6, 0.2, 0.2]
            slot = min(range(3), key=lambda j: len(parts[j]) / ratios[j])
            parts[slot].extend(g)
        assert len(set(sum(parts, []))) == len(rows) == sum(map(len, parts))
        assert max(abs(len(q) / len(rows) - v) for q, v in zip(parts, ratios)) < 0.02
        for k in range(3):
            a, b, c = [{keys[i][k] for i in q} for q in parts]
            assert not (a & b or b & c or a & c)
        train, val, test = [[rows[i] for i in q] for q in parts]
        groups = [sorted({r[0] for r in z}) for z in (train, val, test)]
        shared = 0
        idxs = [[list(r[:3]) for r in z] for z in (train, val, test)]
        if saveids:
            json.dump(idxs, open(out / "sample_ids.json", "w"), default=int)
            json.dump(
                dict(
                    counts=list(map(len, parts)),
                    blocks=len(blocks),
                    largest=max(map(len, blocks)),
                    overlap=dict(target=0, window=0, exact_signal=0),
                ),
                open(out / "audit.json", "w"),
            )
        else:
            assert json.loads(json.dumps(idxs, default=int)) == json.load(
                open(out / "sample_ids.json")
            )
        del keys, owners, blocks, pieces, parent, windows, idxs, col

    print("data", list(map(len, (train, val, test))), flush=True)
    assert len(train) + len(val) + len(test) == len(rows)
    assert sample or not set(tuple(r[:2]) for r in train) & set(
        tuple(r[:2]) for r in test
    )
    if saveids:
        json.dump(groups, open(out / "split.json", "w"), default=int)
    X = np.stack([r[5] for r in train]).astype("float32")
    mu = X.mean(0)
    sd = X.std(0).clip(1e-6)
    assert np.isfinite(X).all()

    archive.close()
    del X
    if dataset != "Narratives":
        del words, brain
    return nt, mu, sd, rows, train, val, test, shared, groups, parts
