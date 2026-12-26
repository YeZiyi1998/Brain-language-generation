# BrainLLM Reproduction and Experiment Log

We evaluated Llama-2-7B and Qwen3-4B on NVIDIA GeForce RTX 5090 GPUs. Both models used the same test samples, control permutations, and evaluation metrics. Decoding settings varied by model and dataset. We ran five folds on Pereira (5 participants) and one grouped split each on Huth (8 participants) and Narratives (28 participants).

[Download the single-split HTML report](BrainLLM-Single-Fold-Experiment-Log.html) and open it locally, or [view all results as CSV](results.csv). The HTML shows Pereira fold 1 alongside the two grouped splits. We chose this reporting format after reviewing all five Pereira folds. The [Figure 2a source points](https://ndownloader.figshare.com/files/52256102) provide a reference for Llama-2-7B only. They do not identify individual folds.

## Results

The tables show the real brain input condition. Higher BLEU-1 and ROUGE recall and lower word error rate (WER) indicate better generation. A trial counts as a win when the reference continuation has a lower negative log-likelihood (NLL) with recorded fMRI than with permuted fMRI. Ties count as half a win.

### Llama-2-7B

| Dataset | Test split | Test samples | BLEU-1 ↑ | ROUGE-1 ↑ | ROUGE-L ↑ | WER ↓ | Win rate ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| Pereira | Fold 1 | 1,255 | 0.2944 | 0.2925 | 0.2831 | 0.7812 | 60.64% |
| Pereira | Fold 2 | 1,255 | 0.2854 | 0.2877 | 0.2779 | 0.7843 | 65.34% |
| Pereira | Fold 3 | 1,255 | 0.2960 | 0.2904 | 0.2822 | 0.7751 | 61.91% |
| Pereira | Fold 4 | 1,255 | 0.2639 | 0.2635 | 0.2574 | 0.8121 | 64.94% |
| Pereira | Fold 5 | 1,250 | 0.2671 | 0.2656 | 0.2606 | 0.7919 | 61.52% |
| Pereira | All five | 6,270 | 0.2814 | 0.2799 | 0.2722 | 0.7889 | 62.87% |
| Huth | Grouped | 42,528 | 0.1817 | 0.1710 | 0.1645 | 0.8891 | 73.95% |
| Narratives | Grouped | 26,809 | 0.1372 | 0.1270 | 0.1217 | 0.9230 | 64.35% |

### Qwen3-4B

| Dataset | Test split | Test samples | BLEU-1 ↑ | ROUGE-1 ↑ | ROUGE-L ↑ | WER ↓ | Win rate ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| Pereira | Fold 1 | 1,255 | 0.3027 | 0.2794 | 0.2722 | 0.7795 | 60.80% |
| Pereira | Fold 2 | 1,255 | 0.2963 | 0.2588 | 0.2508 | 0.7963 | 65.82% |
| Pereira | Fold 3 | 1,255 | 0.3138 | 0.2837 | 0.2798 | 0.7560 | 61.83% |
| Pereira | Fold 4 | 1,255 | 0.2862 | 0.2595 | 0.2534 | 0.8012 | 64.70% |
| Pereira | Fold 5 | 1,250 | 0.2935 | 0.2638 | 0.2541 | 0.7864 | 62.72% |
| Pereira | All five | 6,270 | 0.2985 | 0.2690 | 0.2621 | 0.7839 | 63.17% |
| Huth | Grouped | 42,528 | 0.1785 | 0.1689 | 0.1626 | 0.8981 | 63.36% |
| Narratives | Grouped | 26,809 | 0.1356 | 0.1260 | 0.1211 | 0.9302 | 60.50% |

We averaged scores over test samples for each participant, then averaged participants equally. The Pereira “All five” row pools each participant’s out-of-fold predictions before averaging across participants. It reuses the five test folds. The CSV also includes permuted brain input (`perm`) and text alone (`text`). It reports wins as fractions on `brain` rows only.

For generation, we capped each prediction at the reference continuation’s token count. For scoring, we also truncated the tokenized prediction to the reference word count. These metrics therefore assess continuations with a known length limit.

## Replay the experiments

The commands below use the archived candidate configurations and a consolidated launcher based on [revision 11497fb](https://github.com/YeZiyi1998/Brain-language-generation/tree/11497fb3d325b51d7619de9c0f32f461c2ecc1ff). Run them from the repository root on a Linux GPU host with Python 3.10. The launcher runs locally on the allocated GPU and submits no scheduler jobs.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install transformers==4.53.3 tokenizers==0.21.4 numpy==1.26.4 nltk==3.9.1 rouge==1.0.1
python -m nltk.downloader -d exp_log/inputs/nltk_data punkt_tab
```

Place the authorized [preprocessed dataset](../README.md#dataset) and local Hugging Face model directories under `exp_log/inputs/`. Symlinks are supported. The ZIP must contain `released/Pereira/`, `released/Huth/` and `released/Narratives/` with the original compressed pickles.

```text
exp_log/inputs/
├── released.zip
├── Llama-2-7b-hf/
├── Qwen3-4B/
└── nltk_data/
```

Each command runs all participants on both models, one participant at a time. Qwen saves the sample IDs and control permutation first. Llama checks them before evaluation. Add `--subject M02` to a Pereira command to limit it to one participant. Append `--plan` to preview any command without loading data or weights.

```bash
# Pereira                         validation    test
python exp_log/run.py Pereira 1  # 2        1
python exp_log/run.py Pereira 2  # 3        2
python exp_log/run.py Pereira 3  # 4        3
python exp_log/run.py Pereira 4  # 5        4
python exp_log/run.py Pereira 5  # 1        5

# One grouped split per dataset
python exp_log/run.py Huth 1
python exp_log/run.py Narratives 1

# Aggregate completed paired splits
python exp_log/summarize.py > exp_log/runs/summary.csv
```

Outputs stay under `exp_log/runs/<dataset>/<fold>/<participant>/`. Each model writes `metrics.json`, `paper_metrics.json`, `predictions.csv` and `generations.csv`. Keep these files private. The launcher skips scored runs and locks each participant and fold against concurrent writers. Use a fresh output directory if the inputs change.

## Split and selection details

- **Pereira.** We shuffled individual samples with seed 2021 and assigned them round-robin to five folds. Three folds were used for training, the next fold after the test fold for validation, and the held-out fold for testing. After selection we refit on the four non-test folds. Segments from the same source sentence can span folds. In fold 1, 1,035 of 1,255 test samples shared a source sentence with the refit set.
- **Huth and Narratives.** We grouped samples linked by an identical normalized continuation, a matching four-frame window within a story, or identical signal values. We allocated groups approximately 3:1:1 and refit on training plus validation. Adjacent windows may share frames. The argument `1` identifies the sole recorded split.
- **Model selection.** We selected Qwen and Pereira Llama configurations by validation NLL. For Huth and Narratives, Llama candidates advanced by validation win rate with NLL as the tiebreaker. We evaluated finalists across five validation permutations. Huth participant 1 had a longer search schedule. The [engine](engine/) includes the candidate settings and training schedules.
- **Original CLI.** In [config.py](../language_generation/src/config.py), `test_trail_ids` and `valid_trail_ids` default to the same interval. [The original splitter](../language_generation/src/data.py#L228-L247) assigns matching samples to the test set first. With no separate validation samples, it reuses the test set for validation. Training with a separate validation set requires disjoint numeric intervals. At revision 11497fb, the original CLI accepts these arguments as strings without converting them to numeric intervals. The replay launcher constructs partitions directly in [split.py](engine/split.py) and bypasses these defaults.

## Verification and limitations

The tables summarize 122 archived model–participant–split runs. We checked sample pairing and rescored the saved predictions.

Some Narratives jobs wrote to the same output locations during training. Rescoring verifies the retained outputs but cannot exclude an effect on training.

The consolidated replay scripts have been checked for syntax and split coverage. They have not been rerun end to end on a GPU.
