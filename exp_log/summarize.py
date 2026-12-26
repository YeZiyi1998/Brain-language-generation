"""Print aggregate CSV for each fully scored paired split."""

import csv
import json
import sys
from statistics import mean
from run import SPLITS, MODELS, participants, locations

METRICS = ("BLEU1", "ROUGE1", "ROUGEL", "WER")


def collect():
    for ds, f in SPLITS:
        for s in participants(ds, f):
            _, llama, qwen = locations(ds, f, s)
            for model, path in zip(MODELS, (llama, qwen)):
                if not (path / "paper_metrics.json").exists():
                    continue
                m = json.loads((path / "metrics.json").read_text())
                yield dict(
                    dataset=ds,
                    subject=s,
                    fold=f,
                    model=model,
                    counts=m["counts"],
                    win=m["win_rate"] if "win_rate" in m else m["vs_perm"]["win"],
                    scores=json.loads((path / "paper_metrics.json").read_text()),
                )


def aggregate(records):
    data = {(r["model"], r["dataset"], r["fold"], r["subject"]): r for r in records}
    if len(data) != len(records):
        raise ValueError("Duplicate model, split and participant")
    for model in MODELS:
        for ds, f in SPLITS[:5] + [("Pereira", "all")] + SPLITS[5:]:
            folds = range(1, 6) if f == "all" else [f]
            subjects = participants(ds, 1)
            if not all(
                (m, ds, i, s) in data for m in MODELS for i in folds for s in subjects
            ):
                if model == MODELS[0]:
                    print("Incomplete split, skipping", ds, f, file=sys.stderr)
                continue
            groups = [[data[model, ds, i, s] for i in folds] for s in subjects]

            def size(row):
                return row["counts"][2]

            def average(get):
                return mean(
                    sum(get(r) * size(r) for r in group) / sum(map(size, group))
                    for group in groups
                )

            for cond in ("brain", "perm", "text"):
                yield [
                    model,
                    ds,
                    f,
                    len(subjects),
                    sum(sum(map(size, g)) for g in groups),
                    cond,
                    *(
                        average(lambda r: r["scores"][cond][metric])
                        for metric in METRICS
                    ),
                    average(lambda r: r["win"]) if cond == "brain" else "",
                ]


def write(records):
    rows = list(aggregate(records))
    if not rows:
        sys.exit("No complete paired splits")
    writer = csv.writer(sys.stdout, lineterminator=chr(10))
    writer.writerow(
        [
            "model",
            "dataset",
            "fold",
            "participants",
            "test_samples",
            "condition",
            *METRICS,
            "win_vs_perm",
        ]
    )
    writer.writerows(rows)


if __name__ == "__main__":
    write(list(collect()))
