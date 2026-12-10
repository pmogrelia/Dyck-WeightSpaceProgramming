import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .evaluation import FAMILIES, MODEL_CONDITIONS, REFERENCE_BASELINES

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 167
CI_LEVEL = 0.95
COMPARABLE_MARGIN = 0.02  
PRIMARY_METRICS = ("balanced_accuracy", "closing_order_accuracy")
SECONDARY_METRICS = ("accuracy", "pair_group_accuracy", "auroc", "valid_recall", "invalid_recall")
CONDITION_ORDER = list(MODEL_CONDITIONS) + ["reference:" + name for name in REFERENCE_BASELINES]


class Run:
    """One evaluated condition: a seed and attempt of a model, or a reference."""

    def __init__(self, directory: Path):
        self.directory = Path(directory)
        with (self.directory / "provenance.json").open("r", encoding="utf-8") as handle:
            self.provenance = json.load(handle)
        with (self.directory / "metrics.json").open("r", encoding="utf-8") as handle:
            self.metrics = json.load(handle)
        self.rows: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        with (self.directory / "predictions.jsonl").open("r", encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                self.rows[row["split"]].append(row)

    @property
    def condition(self) -> str:
        return self.provenance["condition"]

    @property
    def seed(self) -> Optional[int]:
        return self.provenance.get("seed")

    @property
    def attempt(self) -> Optional[str]:
        return self.provenance.get("attempt")

    @property
    def key(self) -> Tuple[str, Optional[int], Optional[str]]:
        return (self.condition, self.seed, self.attempt)


def discover_runs(root: Path) -> List[Run]:
    """Load every directory under ``root`` that contains a provenance file."""

    directories = sorted(path.parent for path in Path(root).rglob("provenance.json"))
    if not directories:
        raise ValueError("no evaluation outputs found under {}".format(root))
    return [Run(directory) for directory in directories]


def validate_runs(runs: Sequence[Run]) -> List[str]:
    """Check that the runs are comparable; return the shared split list."""

    keys = [run.key for run in runs]
    duplicates = sorted({str(key) for key in keys if keys.count(key) > 1})
    if duplicates:
        raise ValueError("duplicate evaluation outputs for: " + ", ".join(duplicates))
    for field in ("dataset_manifest_sha256", "threshold", "evaluator_version"):
        values = {json.dumps(run.provenance.get(field)) for run in runs}
        if len(values) != 1:
            raise ValueError("runs disagree on {}: {}".format(field, sorted(values)))
    split_lists = {tuple(run.provenance["splits"]) for run in runs}
    if len(split_lists) != 1:
        raise ValueError("runs were scored on different splits")
    splits = list(split_lists.pop())
    for split in splits:
        reference_ids = [row["example_id"] for row in runs[0].rows[split]]
        for run in runs[1:]:
            if [row["example_id"] for row in run.rows[split]] != reference_ids:
                raise ValueError(
                    "{} has different examples for {}".format(run.directory, split)
                )

    
    baselines = {
        run.seed: run.provenance["checkpoint_sha256"]
        for run in runs
        if run.condition == "baseline"
    }
    for run in runs:
        if (
            run.provenance.get("kind") != "model"
            or run.condition in {"baseline", "wsp_one_shot_scratch"}
        ):
            continue
        expected = baselines.get(run.seed)
        if expected is not None and run.provenance.get("source_checkpoint_sha256") != expected:
            raise ValueError(
                "{} (seed {}) does not descend from that seed's baseline".format(
                    run.condition, run.seed
                )
            )
    return splits


def group_counts(rows: Sequence[Dict[str, Any]], pair_ids: Sequence[str]) -> Dict[str, np.ndarray]:
    """Per-pair-group correct/total counts used by the primary metrics."""

    index = {pair_id: position for position, pair_id in enumerate(pair_ids)}
    size = len(pair_ids)
    counts = {name: np.zeros(size) for name in ("vc", "vn", "ic", "in", "cc", "cn")}
    for row in rows:
        position = index[row["pair_id"]]
        correct = 1.0 if row["correct"] else 0.0
        if row["label"] == 1:
            counts["vc"][position] += correct
            counts["vn"][position] += 1
        else:
            counts["ic"][position] += correct
            counts["in"][position] += 1
        if row["corruption_type"] == "closing_order":
            counts["cc"][position] += correct
            counts["cn"][position] += 1
    return counts


def _safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(
        numerator, denominator, out=np.full_like(numerator, np.nan, dtype=float),
        where=denominator > 0,
    )


def primary_metrics(counts: Dict[str, np.ndarray], weights: np.ndarray) -> Dict[str, np.ndarray]:
    """Primary metrics for each row of a (resamples x groups) weight matrix."""

    valid_recall = _safe_divide(weights @ counts["vc"], weights @ counts["vn"])
    invalid_recall = _safe_divide(weights @ counts["ic"], weights @ counts["in"])
    return {
        "balanced_accuracy": (valid_recall + invalid_recall) / 2,
        "closing_order_accuracy": _safe_divide(weights @ counts["cc"], weights @ counts["cn"]),
    }


def bootstrap_weights(group_count: int, resamples: int, seed: int) -> np.ndarray:
    """Row r counts how often each pair group appears in bootstrap sample r."""

    rng = np.random.default_rng(seed)
    return rng.multinomial(
        group_count, np.full(group_count, 1.0 / group_count), size=resamples
    ).astype(float)


def _interval(values: np.ndarray) -> List[Optional[float]]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return [None, None]
    tail = (1 - CI_LEVEL) / 2 * 100
    low, high = np.percentile(finite, [tail, 100 - tail])
    return [round(float(low), 6), round(float(high), 6)]


def _value(value: Any) -> Optional[float]:
    if value is None:
        return None
    value = float(value)
    return None if np.isnan(value) else round(value, 6)


def verdict(mean: Optional[float], interval: Sequence[Optional[float]]) -> str:
    """Section 7 claim labels, fixed before results exist."""

    low, high = interval
    if mean is None or low is None or high is None:
        return "undefined"
    if mean > 0 and low > 0:
        return "improvement"
    if mean < 0 and high < 0:
        return "harm"
    if low >= -COMPARABLE_MARGIN and high <= COMPARABLE_MARGIN:
        return "comparable"
    return "no clear difference"

def _by_condition(runs: Sequence[Run]) -> Dict[str, Dict[Optional[int], List[Run]]]:
    """condition -> seed -> attempts."""

    nested: Dict[str, Dict[Optional[int], List[Run]]] = defaultdict(lambda: defaultdict(list))
    for run in runs:
        nested[run.condition][run.seed].append(run)
    return nested


def _seed_matrix(
    seeds: Dict[Optional[int], List[Run]], counts: Dict[Tuple, Dict[str, np.ndarray]],
    weights: np.ndarray, metric: str,
) -> Dict[Optional[int], np.ndarray]:
    """Per seed, the metric averaged over attempts, for each weight row."""

    per_seed = {}
    for seed, attempts in seeds.items():
        values = [primary_metrics(counts[run.key], weights)[metric] for run in attempts]
        per_seed[seed] = np.mean(values, axis=0)
    return per_seed


def _mean_secondary(attempts_by_seed: Dict[Optional[int], List[Run]], split: str,
                    getter) -> Optional[float]:
    seed_values = []
    for attempts in attempts_by_seed.values():
        values = [getter(run.metrics[split]) for run in attempts]
        values = [value for value in values if value is not None]
        if values:
            seed_values.append(float(np.mean(values)))
    return _value(np.mean(seed_values)) if seed_values else None


def aggregate(
    runs: Sequence[Run],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = BOOTSTRAP_SEED,
) -> Dict[str, Any]:
    splits = validate_runs(runs)
    nested = _by_condition(runs)
    conditions = [name for name in CONDITION_ORDER if name in nested]
    conditions += sorted(set(nested) - set(conditions))
    summary: Dict[str, Any] = {
        "bootstrap": {"ci_level": CI_LEVEL, "resamples": resamples, "seed": bootstrap_seed,
                      "unit": "pair_group"},
        "conditions": {},
        "dataset_manifest_sha256": runs[0].provenance["dataset_manifest_sha256"],
        "paired_differences": {},
        "splits": splits,
        "threshold": runs[0].provenance["threshold"],
    }

    for split in splits:
        pair_ids = sorted({row["pair_id"] for row in runs[0].rows[split]})
        weights = bootstrap_weights(len(pair_ids), resamples, bootstrap_seed)
        point = np.ones((1, len(pair_ids)))
        counts = {run.key: group_counts(run.rows[split], pair_ids) for run in runs}

        for condition in conditions:
            seeds = nested[condition]
            entry = summary["conditions"].setdefault(condition, {})
            cell: Dict[str, Any] = {
                "attempts_per_seed": {str(seed): len(attempts) for seed, attempts in seeds.items()},
                "pair_groups": len(pair_ids),
                "seeds": sorted(str(seed) for seed in seeds),
            }
            for metric in PRIMARY_METRICS:
                per_seed_point = _seed_matrix(seeds, counts, point, metric)
                per_seed_boot = _seed_matrix(seeds, counts, weights, metric)
                seed_values = {str(seed): _value(values[0]) for seed, values in per_seed_point.items()}
                finite = [value for value in seed_values.values() if value is not None]
                cell[metric] = {
                    "ci95": _interval(np.mean(list(per_seed_boot.values()), axis=0)),
                    "max": max(finite) if finite else None,
                    "mean": _value(np.mean(finite)) if finite else None,
                    "min": min(finite) if finite else None,
                    "per_seed": seed_values,
                }
            for metric in SECONDARY_METRICS:
                cell[metric] = _mean_secondary(seeds, split, lambda m, k=metric: m.get(k))
            cell["family_accuracy"] = {
                family: _mean_secondary(
                    seeds, split, lambda m, f=family: m["family_accuracy"].get(f)
                )
                for family in FAMILIES
            }
            entry[split] = cell

        
        if "baseline" not in nested:
            continue
        for condition in conditions:
            if condition == "baseline" or condition not in MODEL_CONDITIONS:
                continue
            shared = sorted(set(nested[condition]) & set(nested["baseline"]), key=str)
            if not shared:
                continue
            target = summary["paired_differences"].setdefault(condition, {}).setdefault(split, {})
            for metric in PRIMARY_METRICS:
                cand_point = _seed_matrix({s: nested[condition][s] for s in shared}, counts, point, metric)
                base_point = _seed_matrix({s: nested["baseline"][s] for s in shared}, counts, point, metric)
                cand_boot = _seed_matrix({s: nested[condition][s] for s in shared}, counts, weights, metric)
                base_boot = _seed_matrix({s: nested["baseline"][s] for s in shared}, counts, weights, metric)
                per_seed = {str(s): _value(cand_point[s][0] - base_point[s][0]) for s in shared}
                finite = [value for value in per_seed.values() if value is not None]
                mean = _value(np.mean(finite)) if finite else None
                diffs = np.mean([cand_boot[s] - base_boot[s] for s in shared], axis=0)
                interval = _interval(diffs)
                target[metric] = {
                    "ci95": interval,
                    "mean_difference": mean,
                    "per_seed": per_seed,
                    "seeds": [str(s) for s in shared],
                    "verdict": verdict(mean, interval),
                }

    summary["depth_curves"] = _breakdown_curves(nested, conditions, splits, "by_depth")
    summary["length_curves"] = _breakdown_curves(nested, conditions, splits, "by_length")
    summary["wsp"] = _wsp_summary(nested)
    return summary


def _breakdown_curves(nested, conditions, splits, key) -> List[Dict[str, Any]]:
    """Mean primary metrics per depth (or length) cell for each condition."""

    rows = []
    for condition in conditions:
        for split in splits:
            cells = sorted(
                {cell for attempts in nested[condition].values() for run in attempts
                 for cell in run.metrics[split][key]},
                key=int,
            )
            for cell in cells:
                record = {"condition": condition, "split": split, key[3:]: int(cell)}
                for metric in PRIMARY_METRICS + ("pair_groups", "low_count"):
                    record[metric] = _mean_secondary(
                        nested[condition], split,
                        lambda m, c=cell, k=metric: (
                            None if c not in m[key] or m[key][c][k] is None
                            else float(m[key][c][k])
                        ),
                    )
                record["low_count"] = bool(record["low_count"])
                rows.append(record)
    return rows


def _wsp_summary(nested) -> Dict[str, Any]:
    """Section 5 edit-cost summary per WSP mode, failures included."""

    result = {}
    for condition in ("wsp_one_shot", "wsp_one_shot_scratch", "wsp_tool_assisted",
                      "wsp_tool_assisted_v3"):
        attempts = [run for runs in nested.get(condition, {}).values() for run in runs]
        if not attempts:
            continue
        details = [run.provenance.get("wsp") or {} for run in attempts]
        failures = sum(1 for run in attempts if run.provenance.get("edit_failed"))

        def mean_of(field):
            values = [d[field] for d in details if d.get(field) is not None]
            return _value(np.mean(values)) if values else None

        def total_of(field):
            values = [d[field] for d in details if d.get(field) is not None]
            return _value(np.sum(values)) if values else None

        result[condition] = {
            "attempts": len(attempts),
            "failed_attempts": failures,
            "failure_rate": _value(failures / len(attempts)),
            "mean_changed_parameter_count": mean_of("changed_parameter_count"),
            "mean_changed_parameter_fraction": mean_of("changed_parameter_fraction"),
            "mean_max_absolute_delta": mean_of("max_absolute_delta"),
            "mean_cost_usd": mean_of("cost_usd"),
            "total_cost_usd": total_of("cost_usd"),
            "mean_input_tokens": mean_of("input_tokens"),
            "mean_output_tokens": mean_of("output_tokens"),
            "mean_runtime_seconds": mean_of("runtime_seconds"),
        }
    return result


def _pct(value: Optional[float]) -> str:
    return "—" if value is None else "{:.1f}".format(100 * value)


def _cell(stats: Dict[str, Any]) -> str:
    low, high = stats["ci95"]
    if stats["mean"] is None:
        return "—"
    if low is None:
        return _pct(stats["mean"])
    return "{} [{}, {}]".format(_pct(stats["mean"]), _pct(low), _pct(high))


def _short(split: str) -> str:
    return split.replace("test_", "").replace("_generalization", "").replace("_and_", "+")


def main_table_markdown(summary: Dict[str, Any]) -> str:
    splits = summary["splits"]
    lines = [
        "Table 1. Balanced accuracy / closing_order accuracy (%), mean over seeds "
        "[95% pair-group bootstrap CI]. Threshold {}.".format(summary["threshold"]),
        "",
        "| Condition | " + " | ".join(_short(s) for s in splits) + " |",
        "| --- | " + " | ".join("---" for _ in splits) + " |",
    ]
    for condition, by_split in summary["conditions"].items():
        cells = []
        for split in splits:
            cell = by_split[split]
            cells.append("{} / {}".format(
                _cell(cell["balanced_accuracy"]), _cell(cell["closing_order_accuracy"])
            ))
        seeds = len(next(iter(by_split.values()))["seeds"])
        label = condition if condition.startswith("reference:") else "{} (n={})".format(condition, seeds)
        lines.append("| {} | {} |".format(label, " | ".join(cells)))
    return "\n".join(lines) + "\n"


def paired_table_markdown(summary: Dict[str, Any]) -> str:
    lines = [
        "Table 2. Difference from baseline in percentage points, mean over seeds "
        "[95% paired bootstrap CI] and Section 7 verdict.",
        "",
        "| Condition | Split | Balanced accuracy | closing_order accuracy |",
        "| --- | --- | --- | --- |",
    ]
    for condition, by_split in summary["paired_differences"].items():
        for split, metrics in by_split.items():
            cells = []
            for metric in PRIMARY_METRICS:
                stats = metrics[metric]
                low, high = stats["ci95"]
                cells.append("{:+.1f} [{:+.1f}, {:+.1f}] {}".format(
                    100 * (stats["mean_difference"] or 0), 100 * (low or 0), 100 * (high or 0),
                    stats["verdict"],
                ) if stats["mean_difference"] is not None else "—")
            lines.append("| {} | {} | {} |".format(condition, _short(split), " | ".join(cells)))
    return "\n".join(lines) + "\n"


def wsp_table_markdown(summary: Dict[str, Any]) -> str:
    lines = [
        "Table 3. Weight-editing cost and edit size (failed attempts included).",
        "",
        "| Mode | Attempts | Failed | Mean params changed | Mean fraction changed | "
        "Mean max abs change | Mean cost (USD) | Total cost (USD) | Mean in/out tokens |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def show(value, digits=4):
        return "—" if value is None else ("{:." + str(digits) + "g}").format(value)

    for mode, stats in summary["wsp"].items():
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} / {} |".format(
            mode, stats["attempts"], stats["failed_attempts"],
            show(stats["mean_changed_parameter_count"]),
            show(stats["mean_changed_parameter_fraction"]),
            show(stats["mean_max_absolute_delta"]),
            show(stats["mean_cost_usd"]), show(stats["total_cost_usd"]),
            show(stats["mean_input_tokens"], 6), show(stats["mean_output_tokens"], 6),
        ))
    return "\n".join(lines) + "\n"


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _main_table_rows(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    for condition, by_split in summary["conditions"].items():
        for split, cell in by_split.items():
            row = {"condition": condition, "split": split, "seeds": len(cell["seeds"])}
            for metric in PRIMARY_METRICS:
                row[metric + "_mean"] = cell[metric]["mean"]
                row[metric + "_ci_low"], row[metric + "_ci_high"] = cell[metric]["ci95"]
                row[metric + "_min"] = cell[metric]["min"]
                row[metric + "_max"] = cell[metric]["max"]
            for metric in SECONDARY_METRICS:
                row[metric] = cell[metric]
            for family in FAMILIES:
                row["family_" + family] = cell["family_accuracy"][family]
            rows.append(row)
    return rows


def write_figures(summary: Dict[str, Any], output_dir: Path) -> List[str]:
    """Figures 1 and 2. Skipped quietly when matplotlib is not installed."""

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    written = []
    model_conditions = [c for c in summary["conditions"] if not c.startswith("reference:")]
    references = [c for c in summary["conditions"] if c == "reference:shallow_rule"]

   
    depth_splits = [s for s in ("test_in_distribution", "test_depth_generalization")
                    if s in summary["splits"]] or list(summary["splits"])
    figure, axis = plt.subplots(figsize=(6.5, 4))
    all_depths = set()
    for condition in model_conditions + references:
        points: Dict[int, List[float]] = defaultdict(list)
        for row in summary["depth_curves"]:
            if (row["condition"] == condition and row["split"] in depth_splits
                    and row["closing_order_accuracy"] is not None):
                points[row["depth"]].append(row["closing_order_accuracy"])
        depths = sorted(points)
        all_depths.update(depths)
        if depths:
            axis.plot(depths, [100 * np.mean(points[d]) for d in depths], marker="o",
                      label=condition, linestyle="--" if condition.startswith("reference") else "-")
    axis.axvspan(0.5, 4.5, alpha=0.08, color="gray")
    axis.set_xticks(sorted(all_depths))
    axis.set_xlabel("Reference depth (shaded: training range); splits: "
                    + ", ".join(_short(s) for s in depth_splits))
    axis.set_ylabel("closing_order accuracy (%)")
    axis.set_ylim(-5, 105)
    axis.legend(fontsize=8, loc="lower left")
    figure.tight_layout()
    path = output_dir / "figure1_closing_order_by_depth.png"
    figure.savefig(path, dpi=200)
    plt.close(figure)
    written.append(path.name)

    splits = summary["splits"]
    figure, axes = plt.subplots(1, len(splits), figsize=(4 * len(splits), 3.6), squeeze=False)
    shown = model_conditions + references
    width = 0.8 / max(len(shown), 1)
    for panel, split in zip(axes[0], splits):
        for offset, condition in enumerate(shown):
            values = [summary["conditions"][condition][split]["family_accuracy"][f] for f in FAMILIES]
            panel.bar(np.arange(len(FAMILIES)) + offset * width,
                      [100 * (v if v is not None else np.nan) for v in values],
                      width, label=condition)
        panel.set_title(_short(split), fontsize=9)
        panel.set_xticks(np.arange(len(FAMILIES)) + 0.4 - width / 2)
        panel.set_xticklabels(FAMILIES, rotation=35, ha="right", fontsize=7)
        panel.set_ylim(0, 105)
    axes[0][0].set_ylabel("Accuracy (%)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=min(len(shown), 2 * len(splits)), fontsize=7,
                  frameon=False)
    figure.tight_layout(rect=(0, 0, 1, 0.86))
    path = output_dir / "figure2_family_accuracy.png"
    figure.savefig(path, dpi=200)
    plt.close(figure)
    written.append(path.name)
    return written


def write_outputs(summary: Dict[str, Any], output_dir: Path, figures: bool = True) -> List[str]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    tables = [main_table_markdown(summary)]
    if summary["paired_differences"]:
        tables.append(paired_table_markdown(summary))
    if summary["wsp"]:
        tables.append(wsp_table_markdown(summary))
    (output_dir / "tables.md").write_text("\n".join(tables), encoding="utf-8")
    _write_csv(output_dir / "main_table.csv", _main_table_rows(summary))
    _write_csv(output_dir / "depth_curve.csv", summary["depth_curves"])
    _write_csv(output_dir / "length_curve.csv", summary["length_curves"])
    written = ["summary.json", "tables.md", "main_table.csv", "depth_curve.csv", "length_curve.csv"]
    if figures:
        written += write_figures(summary, output_dir)
    return written


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Aggregate evaluation outputs into tables (docs/evaluation_protocol.md)."
    )
    parser.add_argument("results_root", type=Path, help="directory containing evaluation outputs")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    if args.resamples < 100:
        parser.error("use at least 100 bootstrap resamples")
    output_dir = args.output_dir.resolve()
    runs = [run for run in discover_runs(args.results_root)
            if output_dir not in run.directory.resolve().parents
            and run.directory.resolve() != output_dir]
    try:
        summary = aggregate(runs, resamples=args.resamples)
    except ValueError as error:
        parser.error(str(error))
    written = write_outputs(summary, args.output_dir, figures=not args.no_figures)
    print("wrote " + ", ".join(written) + " to " + str(args.output_dir))
    print()
    print(main_table_markdown(summary))
    return 0
