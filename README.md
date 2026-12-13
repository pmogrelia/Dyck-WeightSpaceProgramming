# Weight-Space Programming for Dyck-2 Recognition

**LIGN 167 Final Project** · Paz Mogrelia, Tejas Mani, Daniel Ahossou, and Max Xu

Can a language model write or repair the weights of a small neural network that
recognizes nested structure? We tested Grok 4.7 and GPT-6 Astra on **Dyck-2**,
the language of correctly nested parentheses and square brackets. Both editors
worked with the same 2,163-parameter LSTM architecture. In repair, they edited
an existing checkpoint. In scratch generation, they specified a full parameter
state from the grammar and architecture alone.

[Start with the results](results/final_comparison/README.md) ·
[Download the scores and intervals](results/final_comparison/scores.csv) ·
[Replay the comparison](#reproduce-the-paper-results)

## Results

Balanced accuracy (%) on the four held-out test splits.

| Condition | In-distribution | Deeper | Longer | Deeper and longer |
| --- | ---: | ---: | ---: | ---: |
| Stack oracle | 100.00 | 100.00 | 100.00 | 100.00 |
| Bracket-count rule | 87.50 | 87.50 | 87.50 | 87.50 |
| Trained LSTM | 100.00 | 81.56 | 96.88 | 81.35 |
| Gradient fine-tuning | 100.00 | 82.66 | 97.46 | 79.69 |
| One-shot and tool-assisted V1 repair (both editors) | 100.00 | 81.72 | 96.97 | 81.05 |
| Tool-assisted V3 repair (Grok) | 100.00 | 80.63 | 96.58 | 80.86 |
| Tool-assisted V3 repair (Astra) | 100.00 | 80.31 | 96.78 | 80.76 |
| Grok scratch (original prompt) | 100.00 | 100.00 | 100.00 | 99.80 |
| Astra scratch (original prompt) | 50.00 | 50.00 | 50.00 | 50.00 |
| Astra scratch (corrected prompt) | 99.11 | 92.34 | 99.51 | 96.09 |

- **Repair.** The four one-shot and V1 runs changed only the output bias. They
  made the same predictions as a separate bias-only fit on all 1,750 test
  strings. V3 changed classifier weights, reached perfect adaptation scores,
  and scored below baseline on the three generalization splits.
- **Scratch generation.** Grok's original checkpoint classified 1,748 of 1,750
  strings correctly. The original prompt described start and end tokens even
  though the evaluator passed raw brackets. Astra's corrected run reached
  96.09% balanced accuracy on the combined split and rejected 68.75% of
  closing-order swaps there. The trained LSTM rejected 89.84% of those swaps.
  Grok's corrected attempt reached its time limit without a checkpoint.

![Balanced accuracy and closing-order rejection for selected seed-167 conditions](results/final_comparison/test_comparison.png)

The [figure and score files](results/final_comparison/README.md) distinguish
the prompt versions and report paired 95% bootstrap intervals. The
[attempt history](EXPERIMENT_STATUS.md) covers the budget-limited and
exploratory runs.

## Reproduce the paper results

From the repository root, use Python 3.9 or later with a compatible PyTorch
build. The replay uses the committed checkpoint, edits, programs, and dataset.
It makes no API calls.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[model,analysis]'
python scripts/reproduce_paper.py artifacts/paper-replay
```

The script replays the 13 scored conditions and verifies the four split
scores against the published CSV. It also verifies the bias-only predictions
against both editors' one-shot and V1 repairs. The output contains per-example predictions,
metrics, and provenance for each condition. Use a fresh output directory on
each replay. To run the unit tests:

```sh
python -m unittest discover -s tests -v
```

## Data and methods

The frozen V1 dataset contains **2,600 strings**. Each of 520 groups contains
one valid string and four matched corruptions. Whole groups stay in the same
split. The four final test splits contain **1,750 strings** in total. Balanced
accuracy averages valid and invalid recall. Closing-order rejection measures
how often a model rejects a string made invalid by swapping two closing
brackets while preserving the counts of each bracket type.

| Find | Where |
| --- | --- |
| Dataset schema, split counts, and generation | [Data guide](data/README.md) · [Frozen manifest](data/master/v1/manifest.json) |
| LSTM architecture, initial training, and matched fine-tuning | [Model and training](MODEL_HANDOFF.md) |
| One-shot repair and tool-assisted V1/V3 | [Repair harness](HARNESS_GUIDE.md) · [Finalized edits](results/final_comparison/repair_edits/) |
| One-shot generation, weight format, and prompt versions | [Scratch harness](SCRATCH_HARNESS_GUIDE.md) · [Original prompt](results/final_comparison/original_framed_prompt.txt) · [Corrected prompt](results/final_comparison/raw_brackets_prompt.txt) |
| Scoring, checkpoint lineage, and uncertainty | [Evaluation protocol](evaluation_protocol.md) · [Run provenance](results/final_comparison/provenance.json) |
| Extra seeds and failed attempts | [Repair coverage](results/repair_comparison/grok_seed_coverage.md) · [Attempt history](EXPERIMENT_STATUS.md) |

The LSTM design draws on work on bounded hierarchical languages, and the
editing and generation experiments draw on the original weight-space
programming demonstrations. [Hewitt et al. (2020)](https://aclanthology.org/2020.emnlp-main.156/) ·
[Takehi et al. (2026)](https://rikiyat.github.io/blog/weight-space-programming/)
