import csv
import sys
import numpy as np
import re
import json
import nltk
from pathlib import Path
from rouge import Rouge

src = Path("upstream/language_generation/src")
sys.path.insert(0, str(src))
from modules.bleu2 import compute_bleu

nltk.data.path.insert(0, str(Path("nltk_data").resolve()))


# Scoring helpers from language_generation/src/post_hoc_evaluate.py at 11497fb.
def mask_text(result, mask=None):
    if mask is None:
        mask = [len(item[0]) for item in result["content_true_tokens"]]
        for i in range(len(result["content_pred"])):
            min_stop = mask[i]
            result["content_pred_tokens"][i] = result["content_pred_tokens"][i][
                :min_stop
            ]
    else:
        for i in range(len(result["content_pred"])):
            result["content_pred_tokens"][i] = result["content_pred_tokens"][i][:mask]
    return result


def wer(reference_words, hypothesis_words):
    if type(reference_words) == str:
        reference_words = reference_words.split()
    if type(reference_words) == str:
        hypothesis_words = hypothesis_words.split()
    # Initialize a matrix of size (len(reference) + 1) x (len(hypothesis) + 1)
    d = np.zeros((len(reference_words) + 1, len(hypothesis_words) + 1), dtype=np.uint8)
    # Fill the first column with 0, 1, 2, ..., len(reference)
    for i in range(len(reference_words) + 1):
        d[i, 0] = i
    # Fill the first row with 0, 1, 2, ..., len(hypothesis)
    for j in range(len(hypothesis_words) + 1):
        d[0, j] = j
    # Populate the matrix
    for i in range(1, len(reference_words) + 1):
        for j in range(1, len(hypothesis_words) + 1):
            substitute = d[i - 1, j - 1] + (
                reference_words[i - 1] != hypothesis_words[j - 1]
            )
            insert = d[i, j - 1] + 1
            delete = d[i - 1, j] + 1
            d[i, j] = min(substitute, insert, delete)
    # The bottom-right element is the Levenshtein distance
    edit_distance = d[len(reference_words), len(hypothesis_words)]
    # WER is Levenshtein distance normalized by the length of the reference
    return edit_distance / len(reference_words)


def normalize_text(text_from_tokens):
    text_from_tokens = re.sub(r"(\w+)\.(\w+)", r"\1. \2", text_from_tokens)
    text_from_tokens = re.sub(r"(\w+)\?(\w+)", r"\1? \2", text_from_tokens)
    text_from_tokens = re.sub(r"(\w+)\!(\w+)", r"\1! \2", text_from_tokens)
    text_from_tokens = re.sub(r"(\w+)\:(\w+)", r"\1: \2", text_from_tokens)
    text_from_tokens = re.sub(r"(\w+)\;(\w+)", r"\1; \2", text_from_tokens)
    return text_from_tokens


def detokenize(tokens):
    text_from_tokens = " ".join(
        [item.strip() for item in tokens if len(item.strip()) > 0]
    )
    text_from_tokens = (
        text_from_tokens.replace("<s>", "")
        .replace("  ", " ")
        .replace(" ,", ",")
        .replace(" .", ".")
        .replace(" '", "'")
        .replace(" ?", "?")
        .replace(" !", "!")
        .replace(" :", ":")
        .replace(" ;", ";")
        .replace(" %", "%")
    )
    return text_from_tokens


def preprocess_re(re, mask=None, dataset_name=None):
    if "processed" in re.keys() and re["processed"]:
        return re
    for i in range(len(re["content_true"])):
        re["content_true"][i] = (
            re["content_true"][i]
            .replace("<|endoftext|>", "")
            .replace("??", "")
            .replace("⁇", "")
            .replace("</s>", "")
            .replace("<unk>", "")
        )
        re["content_pred"][i] = (
            re["content_pred"][i]
            .replace("<|endoftext|>", "")
            .replace("??", "")
            .replace("⁇", "")
            .replace("</s>", "")
            .replace("<unk>", "")
            .replace("<s>", "")
        )
    re["content_pred_tokens"] = []
    re["content_true_tokens"] = []

    for i in range(len(re["content_true"])):
        re["content_pred_tokens"].append(
            nltk.word_tokenize(normalize_text(re["content_pred"][i]))
        )
        if dataset_name in ["Huth"]:
            re["content_pred_tokens"][-1] = [
                word.lower() for word in re["content_pred_tokens"][-1]
            ]
        re["content_true_tokens"].append([nltk.word_tokenize(re["content_true"][i])])
    re = mask_text(re, mask)
    re["content_pred"] = []
    for i in range(len(re["content_pred_tokens"])):
        re["content_pred"].append(detokenize(re["content_pred_tokens"][i]))
    re["processed"] = True
    return re


def score(p, ds):
    rows = list(csv.DictReader(open(p / "generations.csv")))
    assert len(rows) == json.load(open(p / "metrics.json"))["counts"][2]
    report = {}
    counts = {}
    for k in ("brain", "perm", "text"):
        data = preprocess_re(
            dict(
                content_true=[r["target"].strip() for r in rows],
                content_pred=[r[k] for r in rows],
            ),
            dataset_name=ds,
        )
        scores = []
        counts[k] = 0
        for ref, hyp, rt, ht in zip(
            data["content_true"],
            data["content_pred"],
            data["content_true_tokens"],
            data["content_pred_tokens"],
        ):
            assert rt[0]
            if ref.strip(". \t\n") and hyp.strip(". \t\n"):
                z = Rouge().get_scores(hyp, ref)[0]
                a, b = z["rouge-1"]["r"], z["rouge-l"]["r"]
            else:
                a = b = 0.0
                counts[k] += 1
            scores.append(
                [
                    compute_bleu([rt], [ht], max_order=1)[0] if ht else 0.0,
                    a,
                    b,
                    wer(rt[0], ht),
                ]
            )
        report[k] = dict(
            zip(
                ["BLEU1", "ROUGE1", "ROUGEL", "WER"],
                map(float, np.mean(scores, axis=0)),
            )
        )
    return report, counts


def save(p, ds):
    report, counts = score(p, ds)
    print(p, counts, report["brain"], flush=True)
    (p / "empty_rouge_counts.json").write_text(json.dumps(counts))
    (p / "paper_metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    save(Path(sys.argv[1]), sys.argv[2])
