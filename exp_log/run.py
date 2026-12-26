"""Replay paired experiments, one participant at a time."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
ENGINE = ROOT / "engine"
INPUT = ROOT / "inputs"
SPLITS = [("Pereira", i) for i in range(1, 6)] + [("Huth", 1), ("Narratives", 1)]
MODELS = ("Llama-2-7B", "Qwen3-4B")


def participants(dataset, fold):
    plans = json.loads((ENGINE / "qwen.json").read_text())
    return sorted(
        s
        for _, d, s, f in (key.split("/") for key in plans)
        if d == dataset and int(f) == fold
    )


def locations(dataset, fold, subject):
    work = ROOT / "runs" / dataset / str(fold) / subject
    if dataset == "Pereira":
        llama = work / "llama_cv5" / subject / str(fold)
        qwen = work / "q24" / dataset / subject / str(fold)
    else:
        llama = work / "llama_grouped" / dataset / subject / "final"
        qwen = work / "qclean" / dataset / subject / "1"
    return work, llama, qwen


def replay(dataset, fold, subject):
    work, llama, qwen = locations(dataset, fold, subject)
    links = {
        name: INPUT / name
        for name in ("released.zip", "Qwen3-4B", "nltk_data", "Llama-2-7b-hf")
    }
    links["pair/Llama-2-7b-hf"] = links.pop("Llama-2-7b-hf")
    for name in ("dataset_info", "language_generation"):
        links["upstream/" + name] = ROOT.parent / name
    for path in links.values():
        if not path.exists():
            sys.exit(f"Missing input {path}")
    work.mkdir(exist_ok=True, parents=True)
    lock = work / ".running"
    lock.mkdir()
    try:
        for name, path in links.items():
            link = work / name
            link.parent.mkdir(exist_ok=True)
            if not link.is_symlink():
                link.symlink_to(path)
            if link.resolve() != path.resolve():
                raise ValueError(f"Unexpected input at {link}")
        env = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
            OMP_NUM_THREADS="4",
            PYTHONPATH=str(ROOT.parent / "language_generation/src"),
        )

        def launch(script, *args):
            subprocess.run(
                [sys.executable, "-u", ENGINE / script, *args],
                cwd=work,
                env=env,
                check=True,
            )

        # Llama checks the sample IDs and control permutation saved by Qwen.
        for dest in (qwen, llama):
            if (dest / "paper_metrics.json").exists():
                continue
            if dest == qwen:
                launch("qwen.py", dataset, subject, str(fold))
            elif dataset == "Pereira":
                launch("llama_pereira.py", "llama", "sample", subject, str(fold))
            else:
                launch("llama_grouped.py", dataset, subject)
            launch("score.py", dest, dataset)
    finally:
        lock.rmdir()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["Pereira", "Huth", "Narratives"])
    parser.add_argument("fold", type=int)
    parser.add_argument("--subject")
    parser.add_argument(
        "--plan",
        action="store_true",
        help="List paired runs without loading data or models.",
    )
    args = parser.parse_args()
    subjects = participants(args.dataset, args.fold)
    if (args.dataset, args.fold) not in SPLITS or not subjects:
        parser.error("No recorded split for this dataset and fold")
    if args.subject is not None:
        if args.subject not in subjects:
            parser.error("Unknown participant")
        subjects = [args.subject]
    for subject in subjects:
        print(args.dataset, args.fold, subject, "Qwen3-4B + Llama-2-7B", flush=True)
        if not args.plan:
            replay(args.dataset, args.fold, subject)
