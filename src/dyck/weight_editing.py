"""Versioned checkpoint, weight export, and validated sparse-edit utilities."""

import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import torch
from torch import nn

from .gru_acceptor import (
    MODEL_ARCHITECTURE as GRU_ARCHITECTURE,
    MODEL_FORMAT_VERSION,
    GRUAcceptor,
    GRUAcceptorConfig,
)
from .lstm_acceptor import (
    MODEL_ARCHITECTURE as LSTM_ARCHITECTURE,
    LSTMAcceptor,
    LSTMAcceptorConfig,
)


EDIT_FORMAT_VERSION = "sparse-weight-edit-v1"
WEIGHT_SNAPSHOT_VERSION = "weight-snapshot-v1"

MODEL_REGISTRY = {
    GRU_ARCHITECTURE: (GRUAcceptorConfig, GRUAcceptor),
    LSTM_ARCHITECTURE: (LSTMAcceptorConfig, LSTMAcceptor),
}


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def model_contract(model: nn.Module) -> dict:
    return {
        "architecture": model.config.architecture,
        "config": asdict(model.config),
        "format_version": MODEL_FORMAT_VERSION,
        "parameter_count": trainable_parameter_count(model),
        "state_shapes": {
            name: list(tensor.shape) for name, tensor in model.state_dict().items()
        },
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_state_dict(state_dict: Dict[str, torch.Tensor]) -> None:
    if not state_dict:
        raise ValueError("checkpoint state_dict cannot be empty")
    for name, tensor in state_dict.items():
        if not isinstance(name, str) or not isinstance(tensor, torch.Tensor):
            raise TypeError("state_dict must map names to tensors")
        if not tensor.is_floating_point():
            raise TypeError("parameter {!r} must be floating point".format(name))
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError("parameter {!r} contains non-finite values".format(name))


def _write_checkpoint_manifest(path: Path, payload: dict) -> dict:
    manifest = {
        "architecture": payload["architecture"],
        "checkpoint_sha256": sha256_file(path),
        "config": payload["config"],
        "format_version": payload["format_version"],
        "metadata": payload["metadata"],
        "parameter_count": sum(tensor.numel() for tensor in payload["state_dict"].values()),
        "state_shapes": {
            name: list(tensor.shape) for name, tensor in payload["state_dict"].items()
        },
    }
    manifest_path = Path(str(path) + ".manifest.json")
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return manifest


def save_checkpoint(path: Path, model: nn.Module, metadata: Optional[dict] = None) -> dict:
    """Save the shared checkpoint plus a human-readable integrity manifest."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    architecture = getattr(getattr(model, "config", None), "architecture", None)
    if architecture not in MODEL_REGISTRY:
        raise ValueError("unsupported acceptor architecture: {!r}".format(architecture))
    state_dict = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
    _validate_state_dict(state_dict)
    payload = {
        "architecture": architecture,
        "config": asdict(model.config),
        "format_version": MODEL_FORMAT_VERSION,
        "metadata": dict(metadata or {}),
        "state_dict": state_dict,
    }
    torch.save(payload, path)
    return _write_checkpoint_manifest(path, payload)


def load_checkpoint(path: Path) -> Tuple[nn.Module, dict]:
    """Load only the agreed format and reject malformed or non-finite weights."""

    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise TypeError("checkpoint must contain a dictionary")
    if payload.get("format_version") != MODEL_FORMAT_VERSION:
        raise ValueError("unsupported checkpoint format")
    architecture = payload.get("architecture")
    if architecture not in MODEL_REGISTRY:
        raise ValueError("unsupported checkpoint architecture: {!r}".format(architecture))
    config_type, model_type = MODEL_REGISTRY[architecture]
    config = config_type.from_dict(payload.get("config", {}))
    state_dict = payload.get("state_dict")
    if not isinstance(state_dict, dict):
        raise TypeError("checkpoint state_dict is missing")
    _validate_state_dict(state_dict)
    model = model_type(config)
    expected = model.state_dict()
    if set(state_dict) != set(expected):
        raise ValueError("checkpoint parameter names do not match the model contract")
    for name, tensor in state_dict.items():
        if tensor.shape != expected[name].shape or tensor.dtype != expected[name].dtype:
            raise ValueError("checkpoint tensor contract mismatch for {!r}".format(name))
    model.load_state_dict(state_dict, strict=True)
    return model, dict(payload.get("metadata") or {})


def export_weight_snapshot(checkpoint_path: Path, output_path: Path) -> dict:
    """Export all tensors to deterministic JSON for an authorized editing call."""

    model, metadata = load_checkpoint(checkpoint_path)
    source_sha256 = sha256_file(checkpoint_path)
    snapshot = {
        "architecture": model.config.architecture,
        "checkpoint_metadata": metadata,
        "format_version": WEIGHT_SNAPSHOT_VERSION,
        "model_contract": model_contract(model),
        "source_checkpoint_sha256": source_sha256,
        "tensors": {},
    }
    for name, tensor in sorted(model.state_dict().items()):
        cpu_tensor = tensor.detach().cpu().contiguous()
        snapshot["tensors"][name] = {
            "dtype": str(cpu_tensor.dtype).replace("torch.", ""),
            "shape": list(cpu_tensor.shape),
            "values": cpu_tensor.reshape(-1).tolist(),
        }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(snapshot, handle, separators=(",", ":"), sort_keys=True)
        handle.write("\n")
    return {
        "parameter_count": trainable_parameter_count(model),
        "snapshot_bytes": output_path.stat().st_size,
        "snapshot_sha256": sha256_file(output_path),
        "source_checkpoint_sha256": source_sha256,
    }


def apply_sparse_edit(
    source_checkpoint_path: Path,
    edit_path: Path,
    output_checkpoint_path: Path,
    *,
    allowed_parameters: Optional[Sequence[str]] = None,
    max_changed_fraction: float = 1.0,
    max_abs_value: float = 100.0,
) -> dict:
    """Validate and apply a JSON edit to a copy of the shared checkpoint."""

    if not 0.0 <= max_changed_fraction <= 1.0:
        raise ValueError("max_changed_fraction must be between zero and one")
    with Path(edit_path).open("r", encoding="utf-8") as handle:
        edit = json.load(handle)
    if edit.get("format_version") != EDIT_FORMAT_VERSION:
        raise ValueError("unsupported edit format")
    source_sha256 = sha256_file(source_checkpoint_path)
    if edit.get("source_checkpoint_sha256") != source_sha256:
        raise ValueError("edit was produced for a different source checkpoint")

    model, source_metadata = load_checkpoint(source_checkpoint_path)
    state_dict = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    allowed = set(allowed_parameters) if allowed_parameters is not None else set(state_dict)
    seen = set()
    changes = []
    for tensor_edit in edit.get("edits", []):
        name = tensor_edit.get("parameter")
        if name not in state_dict or name not in allowed:
            raise ValueError("parameter is unknown or outside allowed scope: {!r}".format(name))
        flattened = state_dict[name].reshape(-1)
        for update in tensor_edit.get("updates", []):
            index = update.get("flat_index")
            value = update.get("new_value")
            if not isinstance(index, int) or not 0 <= index < flattened.numel():
                raise ValueError("flat index is invalid for {!r}".format(name))
            key = (name, index)
            if key in seen:
                raise ValueError("duplicate edit for {}[{}]".format(name, index))
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("edited values must be finite numbers")
            if abs(float(value)) > max_abs_value:
                raise ValueError("edited value exceeds max_abs_value")
            old_value = float(flattened[index].item())
            flattened[index] = float(value)
            stored_value = float(flattened[index].item())
            if stored_value == old_value:
                raise ValueError("edit for {}[{}] is a no-op".format(name, index))
            seen.add(key)
            changes.append((name, index, old_value, stored_value))

    if not changes:
        raise ValueError("edit must change at least one scalar")
    total_parameters = sum(tensor.numel() for tensor in state_dict.values())
    if len(changes) / total_parameters > max_changed_fraction:
        raise ValueError("edit exceeds max_changed_fraction")
    _validate_state_dict(state_dict)
    model.load_state_dict(state_dict, strict=True)

    edit_sha256 = sha256_file(edit_path)
    metadata = dict(source_metadata)
    metadata.update(
        {
            "condition": "weight_edited",
            "edit_sha256": edit_sha256,
            "parent_checkpoint_sha256": source_sha256,
        }
    )
    manifest = save_checkpoint(output_checkpoint_path, model, metadata)
    absolute_deltas = [abs(new - old) for _, _, old, new in changes]
    return {
        "changed_parameter_count": len(changes),
        "changed_parameter_fraction": len(changes) / total_parameters,
        "edit_sha256": edit_sha256,
        "max_absolute_delta": max(absolute_deltas),
        "mean_absolute_delta": sum(absolute_deltas) / len(absolute_deltas),
        "output_checkpoint_sha256": manifest["checkpoint_sha256"],
        "source_checkpoint_sha256": source_sha256,
    }
