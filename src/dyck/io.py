"""Dataset serialization, reports, checksums, and manifests."""

import hashlib
import json
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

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


def build_quality_report(
    records: Tuple[ExampleRecord, ...], stats: GenerationStats
) -> Dict[str, Any]:
    pair_ids = {record.pair_id for record in records}
    return {
        "record_count": len(records),
        "pair_count": len(pair_ids),
        "by_split": _counter(records, "split"),
        "by_validity": _counter(records, "is_valid"),
        "by_length": _counter(records, "length"),
        "by_reference_depth": _counter(records, "reference_depth"),
        "by_observed_depth": _counter(records, "max_depth_reached"),
        "by_corruption_type": _counter(records, "corruption_type"),
        "by_first_error_index": _counter(records, "first_error_index"),
        "bracket_composition": _token_composition(records),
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
    report = build_quality_report(records, stats)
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
            "by_validity": report["by_validity"],
            "generation_stats": report["generation_stats"],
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
