<h1 align="center">Weight-Space Programming with LLMs</h1>

<p align="center"><b>Can a large language model write the weights of a neural network directly, with no training?</b></p>

<p align="center">
  <a href="#what-grok-wrote"><img src="docs/badges/research.svg" alt="Research: LLM-written weights"></a>
  <a href="#run-it"><img src="docs/badges/python.svg" alt="Python 3.9 or later"></a>
  <a href="#run-it"><img src="docs/badges/pytorch.svg" alt="PyTorch 2.1 or later"></a>
  <a href="data/README.md"><img src="docs/badges/dataset.svg" alt="Dataset: 2,600 strings"></a>
  <a href="#run-it"><img src="docs/badges/replay.svg" alt="Replay: offline, no API key"></a>
</p>

<table align="center">
  <tr>
    <td align="center"><a href="https://github.com/pmogrelia"><img src="https://avatars.githubusercontent.com/u/65773563?s=144" width="64" height="64" alt="Paz Mogrelia on GitHub"><br><sub><b>Paz Mogrelia</b></sub></a></td>
    <td align="center"><a href="https://github.com/dahossou"><img src="https://avatars.githubusercontent.com/u/181898398?s=144" width="64" height="64" alt="Daniel Ahossou on GitHub"><br><sub><b>Daniel Ahossou</b></sub></a></td>
    <td align="center"><a href="https://github.com/tejassmani"><img src="https://avatars.githubusercontent.com/u/165973498?s=144" width="64" height="64" alt="Tejas Mani on GitHub"><br><sub><b>Tejas Mani</b></sub></a></td>
    <td align="center"><a href="https://github.com/max-009-ucsd"><img src="https://avatars.githubusercontent.com/u/335727321?s=144" width="64" height="64" alt="Max Xu on GitHub"><br><sub><b>Max Xu</b></sub></a></td>
  </tr>
</table>

In its best run, Grok 4.7 filled in all 2,163 parameters of a small LSTM that checks whether brackets are correctly nested: `([()])` is valid, `([(]))` is not. The result classified **1,748 of 1,750** held-out strings correctly.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/accuracy-dark.png">
  <img src="docs/figures/accuracy-light.png" width="100%" alt="Balanced accuracy on four test sets. Trained with gradient descent: 100.0, 96.9 on longer strings, 81.6 on deeper strings, 81.3 on both. Written by GPT-6 Astra: 99.1, 99.5, 92.3, 96.1. Written by Grok 4.7: 100.0, 100.0, 100.0, 99.8. A rule that only counts brackets scores 87.5 on every set.">
</picture>

We gave Grok 4.7 and GPT-6 Astra only the rules and the network's shape, with no examples and one response. On the deepest and longest strings, Grok's network scored **99.8%** balanced accuracy, against **81.3%** for the same network trained with gradient descent on shallower, shorter examples. It was also the only one of seven Grok attempts that produced a usable network.

**What I built:** the dataset generator, the LSTM and its baseline training, the harnesses that let a language model write or edit weights, and the offline replay that checks every score below. This was a [four-person project](#team).

[Run it](#run-it) · [All scores and intervals](results/final_comparison/README.md) · [Experiment log](docs/experiment-log.md)

## What Grok wrote

Grok set 269 nonzero weights that make the LSTM work as a stack. Each of its 16 hidden units stands for one bracket type at one depth. An opening bracket switches a unit on, the matching closing bracket switches it off, and the network accepts only if every unit is off at the end.

These are the hidden units of the rebuilt network on a real test pair. The two strings differ only in the order of the last two brackets.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/hidden-stack-dark.png">
  <img src="docs/figures/hidden-stack-light.png" width="100%" alt="Two grids of the 16 hidden units after each bracket. For the valid string, units switch on and off as brackets open and close, and all are off at the end, so the network accepts. With the last two closing brackets swapped, the unit for the first round bracket is still on, so the network rejects.">
</picture>

## Results

Balanced accuracy (%), which weights valid and invalid strings equally. Training strings were 4 to 16 brackets long and at most 4 levels deep. "Deeper" goes to depth 8 and "longer" to length 24.

| Network | Same range | Longer | Deeper | Deeper and longer |
| --- | ---: | ---: | ---: | ---: |
| Counting brackets, ignoring order | 87.50 | 87.50 | 87.50 | 87.50 |
| Trained LSTM | 100.00 | 96.88 | 81.56 | 81.35 |
| Trained, then fine-tuned | 100.00 | 97.46 | 82.66 | 79.69 |
| Trained, then edited by an LLM (one-shot and V1) | 100.00 | 96.97 | 81.72 | 81.05 |
| **Written by Grok** | **100.00** | **100.00** | **100.00** | **99.80** |
| Written by Astra, original prompt | 50.00 | 50.00 | 50.00 | 50.00 |
| Written by Astra, corrected prompt | 99.11 | 99.51 | 92.34 | 96.09 |

- **Editing a trained network barely helped.** In the one-shot and V1 runs, both models changed a single number, the output bias. Fitting that number with a simple search gave identical predictions on all 1,750 strings. A stricter protocol (V3) led them to change two or three weights, and those edits scored below the unedited network on all three harder sets.
- **Astra's network is weaker than its average suggests.** It missed 61% of strings in the deeper set where two closing brackets had been swapped. The trained LSTM missed 10%.

## How the comparison stays fair

- Each valid string comes with four corrupted copies of the same length. In one, two closing brackets are swapped, so counting brackets cannot catch it. Each group of five stays in one split.
- No prompt contains test data. Writing from scratch uses only the rules and the architecture. Editing uses a separate 135-string set. The harness rejects malformed, non-finite, or out-of-range weights before anything is scored.
- The evaluator verifies the dataset checksum and that each edited or fine-tuned network descends from the same trained checkpoint.

## Run it

You need Python 3.9 or later. This rebuilds every network in the comparison from the saved weights and checks its scores against the published CSV. It makes no API calls and took 13 seconds on CPU.

```sh
git clone https://github.com/pmogrelia/Dyck-WeightSpaceProgramming.git
cd Dyck-WeightSpaceProgramming
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[model,analysis]'
python scripts/reproduce_results.py artifacts/replay
```

It ends with `Verified 13 conditions on all four V1 test splits and the bias-only control.` Use a new output directory for each run.

Built with Python, PyTorch, NumPy, and Matplotlib. The harnesses call the xAI and OpenAI APIs.

## Limitations

- One success says little about reliability. Grok's other six from-scratch attempts timed out, hit a server error, were stopped, or returned conflicting weights.
- The two approaches had different information. The language models were told the rules, while the trained LSTM had to infer them from 615 examples.
- The prompt changed partway through. The original prompt wrongly described start and end tokens. Grok's result came from that prompt. Astra's 96.09% came from a corrected one, written after we had seen its first scores. Grok's one attempt with the corrected prompt ran out of time.
- The task is small and bounded. Grok's stack has eight levels, the deepest nesting we tested, and it rejects a valid string nested nine deep. The full comparison covers one training seed.

## More detail

| Topic | Document |
| --- | --- |
| Dataset construction and split counts | [Data guide](data/README.md) |
| LSTM architecture, training, and fine-tuning | [Model and training](docs/model-and-training.md) |
| Editing a trained network | [Repair harness](docs/repair-harness.md) |
| Writing a network from scratch, with both prompts | [Scratch harness](docs/scratch-harness.md) |
| Metrics, intervals, and lineage checks | [Evaluation protocol](docs/evaluation-protocol.md) |
| Every attempt, including failures and API costs | [Experiment log](docs/experiment-log.md) |

## Team

- **[Paz Mogrelia](https://github.com/pmogrelia):** dataset generator, LSTM and baseline training, repair and scratch harnesses, and offline replay.
- **[Daniel Ahossou](https://github.com/dahossou):** evaluator, score aggregation, and evaluation protocol.
- **[Tejas Mani](https://github.com/tejassmani):** gradient fine-tuning script and dataset documentation.
- **[Max Xu](https://github.com/max-009-ucsd):** first gradient fine-tuning run.

The LSTM's size follows [Hewitt et al. (2020)](https://aclanthology.org/2020.emnlp-main.156/) on bounded nested languages. The idea of having a language model write weights comes from [Takehi et al. (2026)](https://rikiyat.github.io/blog/weight-space-programming/).
