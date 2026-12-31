"""Draw the README figures from the published scores and the archived Grok weight program."""

import csv
import json
import logging
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.patches import FancyBboxPatch, Rectangle

from dyck.vocabulary import TOKEN_TO_ID
from dyck.weight_editing import load_checkpoint
from dyck.wsp_provider import StaticResponseClient
from dyck.wsp_scratch_harness import ScratchHarnessSettings, run_scratch_one_shot


ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "results" / "final_comparison"
OUTPUT = ROOT / "docs" / "figures"
THEMES = {
    "light": dict(surface="#ffffff", text="#191919", muted="#666666", grid="#e4e4e4",
                  empty="#f0f0f0", series=("#257de0", "#f47230", "#00b894")),
    "dark": dict(surface="#0d1117", text="#efefef", muted="#9c9c9c", grid="#2b3038",
                 empty="#1c222b", series=("#338ced", "#e76624", "#00a888")),
}
SERIES = (
    ("Trained LSTM", "Trained with gradient descent"),
    ("Astra scratch (corrected)", "Written by GPT-6 Astra (corrected prompt)"),
    ("Grok scratch (original)", "Written by Grok 4.7"),
)
SPLITS = (
    ("test_in_distribution", "Same depth and\nlength as training"),
    ("test_length_generalization", "Longer"),
    ("test_depth_generalization", "Deeper"),
    ("test_depth_and_length_generalization", "Deeper and longer"),
)
VALID_ID = "ex-f2c2a41c4ef26400"
SWAPPED_ID = "ex-08502d73c28506da"
LEVELS = 8


def plot_accuracy(theme, path):
    with (BUNDLE / "scores.csv").open(newline="", encoding="utf-8") as handle:
        scores = {(row["condition"], row["split"]): 100 * float(row["balanced_accuracy"])
                  for row in csv.DictReader(handle)}
    figure, axis = plt.subplots(figsize=(10, 4.9), facecolor=theme["surface"])
    axis.set_facecolor(theme["surface"])
    width = 0.25
    for offset, ((condition, label), color) in enumerate(zip(SERIES, theme["series"])):
        for index, (split, _) in enumerate(SPLITS):
            value = scores[condition, split]
            center = index + (offset - 1) * (width + 0.015)
            axis.bar(center, value, width, color=color, label=label if index == 0 else None, zorder=2)
            axis.text(center, value + 2.4, f"{value:.1f}", ha="center", color=theme["text"], fontsize=12,
                      zorder=4, bbox=dict(facecolor=theme["surface"], edgecolor="none", pad=0.6))
    rule = scores["Bracket-count reference", SPLITS[0][0]]
    axis.axhline(rule, color=theme["muted"], linewidth=1.5, dashes=(6, 4), zorder=3)
    axis.text(3.47, rule, f"Counting\nbrackets\nonly: {rule:.1f}", color=theme["muted"],
              fontsize=11, va="center")
    axis.set_xlim(-0.5, 3.45)
    axis.set_ylim(0, 108)
    axis.set_yticks((0, 25, 50, 75, 100))
    axis.set_xticks(range(len(SPLITS)), [label for _, label in SPLITS], fontsize=13)
    axis.tick_params(length=0, colors=theme["muted"], labelsize=12)
    axis.tick_params(axis="x", colors=theme["text"], pad=8)
    axis.grid(axis="y", color=theme["grid"], linewidth=1, zorder=0)
    axis.set_axisbelow(True)
    for name, spine in axis.spines.items():
        spine.set_visible(name == "bottom")
        spine.set_color(theme["grid"])
    figure.text(0.055, 0.945, "Balanced accuracy on held-out bracket strings (%)",
                color=theme["text"], fontsize=16, fontweight="semibold")
    figure.legend(loc="upper left", bbox_to_anchor=(0.046, 0.93), ncols=3, frameon=False,
                  fontsize=11.5, labelcolor=theme["text"], handlelength=1, handleheight=1,
                  columnspacing=1.4, handletextpad=0.5)
    figure.subplots_adjust(left=0.055, right=0.89, top=0.8, bottom=0.15)
    figure.savefig(path, dpi=200, facecolor=theme["surface"])
    plt.close(figure)


def rebuild_grok_model(directory):
    program = BUNDLE / next(
        run["weight_program"]
        for run in json.loads((BUNDLE / "replay_manifest.json").read_text(encoding="utf-8"))["runs"]
        if run["label"] == "Grok scratch (original)"
    )
    run_dir = Path(directory) / "grok"
    run_scratch_one_shot(
        ROOT / "data" / "master" / "v1", run_dir, StaticResponseClient.from_file(program),
        ScratchHarnessSettings(run_id="figure", seed=167, zero_default=True, prompt_version="framed-v1"),
    )
    model, _ = load_checkpoint(run_dir / "generated_checkpoint.pt")
    return model


def load_test_strings():
    with (ROOT / "data" / "master" / "v1" / "records.jsonl").open(encoding="utf-8") as handle:
        records = {record["example_id"]: record for record in map(json.loads, handle)}
    valid, swapped = records[VALID_ID], records[SWAPPED_ID]
    if swapped["source_valid_id"] != VALID_ID or swapped["corruption_type"] != "closing_order":
        raise ValueError("the plotted strings are not a closing-order pair")
    return "".join(valid["tokens"]), "".join(swapped["tokens"])


def trace(model, text):
    ids = torch.tensor([[TOKEN_TO_ID[token] for token in text]])
    with torch.no_grad():
        states, _ = model.lstm(model.embedding(ids))
        return states[0], model.classifier(states[0]).squeeze(-1)


def plot_stack(model, theme, path):
    figure, axes = plt.subplots(1, 2, figsize=(10, 5.4), facecolor=theme["surface"])
    round_color, square_color = theme["series"][:2]
    valid, swapped = load_test_strings()
    for axis, text, verdict in ((axes[0], valid, "accepts"), (axes[1], swapped, "rejects")):
        states, logits = trace(model, text)
        accepted = logits[-1].item() >= 0
        if accepted != (verdict == "accepts"):
            raise ValueError(f"unexpected verdict for {text}")
        axis.set_facecolor(theme["surface"])
        for step in range(len(text)):
            for unit in range(2 * LEVELS):
                value = abs(states[step, unit].item())
                if 0.05 < value < 0.7:
                    raise ValueError("a hidden unit is neither on nor off")
                row = unit % LEVELS + (LEVELS + 0.9 if unit < LEVELS else 0)
                color = round_color if unit < LEVELS else square_color
                axis.add_patch(FancyBboxPatch(
                    (step + 0.06, row + 0.06), 0.88, 0.88, linewidth=0,
                    boxstyle="round,pad=0,rounding_size=0.1",
                    facecolor=color if value > 0.5 else theme["empty"],
                ))
            axis.text(step + 0.5, -0.75, text[step], ha="center", va="center",
                      color=theme["text"], fontsize=17, family="DejaVu Sans Mono")
        axis.add_patch(Rectangle((len(text) - 1.02, -0.12), 1.04, 2 * LEVELS + 1.14,
                                 fill=False, edgecolor=theme["text"], linewidth=1.5))
        left_on = int((states[-1].abs() > 0.5).sum())
        outcome = "Stack empty at the end" if left_on == 0 else "Stack not empty at the end"
        axis.set_title(f"{outcome}: network {verdict}", loc="left", color=theme["text"],
                       fontsize=13.5, fontweight="semibold", pad=10)
        axis.set_xlim(-0.05, len(text) + 0.05)
        axis.set_ylim(-1.3, 2 * LEVELS + 1.15)
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)
    for start, name in ((LEVELS + 0.9, "Open ( at depth 1 to 8"), (0, "Open [ at depth 1 to 8")):
        axes[0].text(-1.35, start + LEVELS / 2, name, rotation=90, ha="center", va="center",
                     color=theme["text"], fontsize=12.5)
        for level in (0, LEVELS - 1):
            axes[0].text(-0.5, start + level + 0.5, str(level + 1), ha="center", va="center",
                         color=theme["muted"], fontsize=11)
    figure.subplots_adjust(left=0.06, right=0.99, top=0.92, bottom=0.01, wspace=0.05)
    figure.savefig(path, dpi=200, facecolor=theme["surface"])
    plt.close(figure)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    with tempfile.TemporaryDirectory() as directory:
        model = rebuild_grok_model(directory)
    for name, theme in THEMES.items():
        plot_accuracy(theme, OUTPUT / f"accuracy-{name}.png")
        plot_stack(model, theme, OUTPUT / f"hidden-stack-{name}.png")


if __name__ == "__main__":
    main()
