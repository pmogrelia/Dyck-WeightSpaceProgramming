"""Dataset serialization, reports, checksums, and manifests."""

import hashlib
import json
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .corruptions import CORRUPTION_PROPERTIES
from .dataset_schema import ExampleRecord, GenerationConfig, GenerationStats
from .splits import audit_records


def _json_dump(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit(directory: Path) -> Optional[str]:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(directory),
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def _counter(records: Iterable[ExampleRecord], attribute: str) -> Dict[str, int]:
    counts = Counter(str(getattr(record, attribute)) for record in records)
    return dict(sorted(counts.items()))


def _token_composition(records: Iterable[ExampleRecord]) -> Dict[str, Any]:
    totals: Counter = Counter()
    compositions: Counter = Counter()
    for record in records:
        counts = dict(record.token_counts)
        totals.update(counts)
        key = " ".join("{}:{}".format(token, counts.get(token, 0)) for token in ("(", ")", "[", "]"))
        compositions[key] += 1
    return {
        "total_tokens": dict(sorted(totals.items())),
        "records_by_composition": dict(sorted(compositions.items())),
    }


def _stratum_report(
    records: Tuple[ExampleRecord, ...], config: GenerationConfig
) -> Dict[str, Any]:
    observed = Counter(
        "depth={}:length={}".format(record.reference_depth, record.length)
        for record in records
        if record.is_valid
    )
    requested: Dict[str, int] = {}
    if config.valid_per_stratum is not None:
        for length in range(config.min_length, config.max_length + 1, 2):
            for depth in range(config.min_depth, config.max_depth + 1):
                if 2 * depth <= length:
                    requested["depth={}:length={}".format(depth, length)] = config.quota_for(
                        depth, length
                    )
    observed_dict = dict(sorted(observed.items()))
    return {
        "requested": dict(sorted(requested.items())),
        "observed": observed_dict,
        "passed": not requested or requested == observed_dict,
    }


def _depth_length_match_report(
    records: Tuple[ExampleRecord, ...], config: GenerationConfig
) -> Dict[str, Any]:
    by_length: Dict[str, Dict[str, Any]] = {}
    valid_records = [record for record in records if record.is_valid]
    for length in sorted({record.length for record in valid_records}):
        train_depth_pairs = sum(
            record.length == length
            and record.reference_depth <= config.split.train_max_depth
            for record in valid_records
        )
        depth_ood_pairs = sum(
            record.length == length
            and config.split.depth_ood_min
            <= record.reference_depth
            <= config.split.depth_ood_max
            for record in valid_records
        )
        by_length[str(length)] = {
            "in_range_depth_pairs": train_depth_pairs,
            "depth_generalization_pairs": depth_ood_pairs,
            "matched_depth_comparison_available": bool(
                train_depth_pairs
                and depth_ood_pairs
                and length <= config.split.train_max_length
            ),
            "is_length_generalization": length >= config.split.length_ood_min,
        }
    return by_length


def build_quality_report(
    records: Tuple[ExampleRecord, ...],
    stats: GenerationStats,
    config: GenerationConfig,
) -> Dict[str, Any]:
    pair_ids = {record.pair_id for record in records}
    pairs_by_split = Counter(record.split for record in records if record.is_valid)
    return {
        "record_count": len(records),
        "pair_count": len(pair_ids),
        "by_split": _counter(records, "split"),
        "pairs_by_split": dict(sorted(pairs_by_split.items())),
        "by_validity": _counter(records, "is_valid"),
        "by_length": _counter(records, "length"),
        "by_reference_depth": _counter(records, "reference_depth"),
        "by_observed_depth": _counter(records, "max_depth_reached"),
        "by_corruption_type": _counter(records, "corruption_type"),
        "by_first_error_index": _counter(records, "first_error_index"),
        "bracket_composition": _token_composition(records),
        "stratum_quotas": _stratum_report(records, config),
        "depth_length_matching": _depth_length_match_report(records, config),
        "corruption_properties": CORRUPTION_PROPERTIES,
        "generation_stats": stats.to_dict(),
        "integrity_audit": audit_records(records),
    }


def write_dataset(
    output_dir: Path,
    config: GenerationConfig,
    records: Tuple[ExampleRecord, ...],
    stats: GenerationStats,
    *,
    repository_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Write records, configuration, report, and a checksum manifest."""

    output_dir.mkdir(parents=True, exist_ok=True)
    records_path = output_dir / "records.jsonl"
    config_path = output_dir / "config.json"
    report_path = output_dir / "quality_report.json"

    with records_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.to_dict(), sort_keys=True, separators=(",", ":")))
            handle.write("\n")

    _json_dump(config_path, config.to_dict())
    report = build_quality_report(records, stats, config)
    if not report["integrity_audit"]["passed"]:
        raise ValueError("refusing to write a dataset that failed its integrity audit")
    _json_dump(report_path, report)

    repo = repository_dir if repository_dir is not None else Path.cwd()
    manifest = {
        "schema_version": config.schema_version,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": _git_commit(repo),
        "record_count": len(records),
        "pair_count": len({record.pair_id for record in records}),
        "files": {
            path.name: {"sha256": _sha256(path), "bytes": path.stat().st_size}
            for path in (records_path, config_path, report_path)
        },
        "statistics": {
            "by_split": report["by_split"],
            "pairs_by_split": report["pairs_by_split"],
            "by_validity": report["by_validity"],
            "generation_stats": report["generation_stats"],
            "stratum_quotas_passed": report["stratum_quotas"]["passed"],
        },
    }
    _json_dump(output_dir / "manifest.json", manifest)
    return manifest


def read_records(path: Path) -> Tuple[ExampleRecord, ...]:
    records: List[ExampleRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(ExampleRecord.from_dict(json.loads(line)))
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError("invalid record on line {}: {}".format(line_number, error)) from error
    return tuple(records)


def verify_dataset_directory(directory: Path) -> Dict[str, Any]:
    """Recheck a generated dataset against its manifest and integrity audits."""

    errors = []
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        return {"passed": False, "errors": ["manifest.json is missing"]}
    manifest = json.loads(manifest_path.read_text())
    for filename, expected in manifest.get("files", {}).items():
        path = directory / filename
        if not path.is_file():
            errors.append("{} is missing".format(filename))
            continue
        if path.stat().st_size != expected["bytes"]:
            errors.append("{} byte count does not match".format(filename))
        if _sha256(path) != expected["sha256"]:
            errors.append("{} checksum does not match".format(filename))

    try:
        records = read_records(directory / "records.jsonl")
        record_audit = audit_records(records)
        if not record_audit["passed"]:
            errors.append("record integrity audit failed")
    except (OSError, ValueError, json.JSONDecodeError) as error:
        errors.append("records could not be validated: {}".format(error))

    try:
        report = json.loads((directory / "quality_report.json").read_text())
        if not report.get("integrity_audit", {}).get("passed"):
            errors.append("saved integrity audit is not passing")
        if not report.get("stratum_quotas", {}).get("passed"):
            errors.append("saved stratum quota audit is not passing")
    except (OSError, json.JSONDecodeError) as error:
        errors.append("quality report could not be validated: {}".format(error))

    return {"passed": not errors, "errors": errors}
