"""One-shot and bounded tool-assisted weight-editing harnesses."""

import json
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch

from .lstm_acceptor import LSTMAcceptor
from .protocol import RunRecord, write_run_record
from .weight_editing import (
    EDIT_FORMAT_VERSION,
    apply_sparse_edit,
    export_weight_snapshot,
    load_checkpoint,
    sha256_file,
)
from .wsp_diagnostics import build_adaptation_diagnostics, compare_diagnostics
from .wsp_provider import EditingClient, ProviderResult, estimate_cost


ACTION_FORMAT_VERSION = "wsp-action-v1"


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _append_jsonl(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, sort_keys=True, separators=(",", ":")))
        handle.write("\n")


def _extract_objects(text: str) -> List[dict]:
    decoder = json.JSONDecoder()
    objects = []
    position = 0
    while position < len(text):
        start = text.find("{", position)
        if start < 0:
            break
        try:
            value, end = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            position = start + 1
            continue
        if isinstance(value, dict):
            objects.append(value)
        position = start + end
    return objects


def extract_unique_edit(text: str) -> dict:
    edits = [
        value
        for value in _extract_objects(text)
        if value.get("format_version") == EDIT_FORMAT_VERSION
    ]
    if len(edits) != 1:
        raise ValueError("response must contain exactly one sparse-weight-edit-v1 object")
    return edits[0]


def extract_unique_action(text: str) -> dict:
    actions = [
        value
        for value in _extract_objects(text)
        if value.get("format_version") == ACTION_FORMAT_VERSION
    ]
    if len(actions) != 1:
        raise ValueError("response must contain exactly one wsp-action-v1 object")
    return actions[0]


def build_initial_prompt(
    snapshot: dict, diagnostics: dict, *, tool_assisted: bool,
    max_traces: int = 0, require_full_budget: bool = False,
) -> str:
    """Build the common deterministic editor prompt."""

    common = """You are directly editing the weights of a small Dyck-2 binary acceptor.

TASK
Improve the model's behavior on the supplied adaptation examples while preserving what it already does correctly. A sequence is valid only when round and square brackets are properly nested and matched. Token IDs are: <pad>=0, <bos>=1, <eos>=2, (=3, )=4, [=5, ]=6.

MODEL
The target is a one-layer unidirectional PyTorch LSTM. It embeds each token, consumes the complete sequence, and sends the final hidden state to a binary linear head. A positive logit means valid. PyTorch concatenates every LSTM gate tensor in the order input, forget, cell candidate, output: i, f, g, o. The complete architecture and all current weights are supplied below.

DATA BOUNDARY
You may use only the supplied adaptation examples and their source-model predictions. Validation and test information is unavailable. Do not request it or infer that you will receive it.

RESTRICTIONS
Do not use gradients, backpropagation, optimizers, loss fitting, or a training loop. Propose deliberate direct weight changes. The checkpoint hash in every edit must exactly match the supplied source_checkpoint_sha256.
"""
    if tool_assisted:
        mode = """
TOOL-ASSISTED SESSION
Reply with exactly one JSON action per turn and no other JSON object. Available actions are:

1. List or inspect weights:
{"format_version":"wsp-action-v1","action":"inspect","parameter":null}
{"format_version":"wsp-action-v1","action":"inspect","parameter":"classifier.bias","start":0,"stop":1}
Set "view" to "source", "candidate", or "delta"; candidate is the default.

2. Submit or replace the current candidate edit:
{"format_version":"wsp-action-v1","action":"submit_edit","edit":{"format_version":"sparse-weight-edit-v1","source_checkpoint_sha256":"...","rationale":"...","edits":[{"parameter":"classifier.bias","updates":[{"flat_index":0,"new_value":0.0}]}]}}

3. Spend one adaptation feedback pass on the current valid candidate:
{"format_version":"wsp-action-v1","action":"evaluate"}

4. Save a short note:
{"format_version":"wsp-action-v1","action":"note","text":"..."}

5. Finalize the current valid candidate:
{"format_version":"wsp-action-v1","action":"finalize"}

Inspection and invalid submissions do not run the model. Evaluation is available only through the counted adaptation feedback action. Finalize when you are satisfied.
"""
        if max_traces:
            mode += """
6. Trace the forward pass of a matched adaptation pair:
{"format_version":"wsp-action-v1","action":"trace_pair","negative_example_id":"COPY_INVALID_ID_FROM_DIAGNOSTICS","view":"source"}
The trace returns hidden and cell states after each token and final logits for the invalid example and its matched valid string. Use source or candidate; candidate requires a submitted edit. There are %d trace calls, separate from full adaptation evaluations. Try tracing a failing pair when useful. There is no local code execution. Any model parameter, including the output bias, is eligible under the usual edit budget.
""" % max_traces
    else:
        mode = """
ONE-SHOT SESSION
You receive no tools, execution feedback, or second message. Return exactly one JSON object and no Markdown:
{"format_version":"sparse-weight-edit-v1","source_checkpoint_sha256":"COPY_FROM_SNAPSHOT","rationale":"short explanation","edits":[{"parameter":"exact.parameter.name","updates":[{"flat_index":0,"new_value":0.0}]}]}

Every parameter name and flat index must exist. Values must be finite numbers. Make at least one real change.
"""
    if require_full_budget:
        mode += """
V3 REQUIRED PROCEDURE
Before submitting any edit, trace four different matched adaptation pair IDs in the source view. Start with a failing pair if present and compare it with correctly handled pairs. Once all traces are used, submit and evaluate four distinct candidate checkpoints. Each candidate is an independent edit to the original checkpoint. The evaluation reports overall balanced accuracy, closing-order accuracy, valid recall, and matched valid-minus-invalid logit margins, which a pure bias shift leaves unchanged. Use the feedback to compare hypotheses while preserving valid acceptance. Every parameter remains eligible, and you may use bias-only candidates. After four evaluations, finalize any evaluated candidate using its reported index:
{"format_version":"wsp-action-v1","action":"finalize","candidate_index":1}
"""
    diagnostic_json = json.dumps(diagnostics, sort_keys=True, separators=(",", ":"))
    snapshot_json = json.dumps(snapshot, sort_keys=True, separators=(",", ":"))
    return (
        common
        + mode
        + "\nADAPTATION DIAGNOSTICS (JSON)\n"
        + diagnostic_json
        + "\n\nCOMPLETE WEIGHT SNAPSHOT (JSON)\n"
        + snapshot_json
        + "\n"
    )


@dataclass(frozen=True)
class HarnessSettings:
    run_id: str
    max_changed_fraction: float = 0.25
    max_abs_value: float = 100.0
    allowed_parameters: Optional[Sequence[str]] = None
    threshold: float = 0.5
    input_cost_per_million: Optional[float] = None
    output_cost_per_million: Optional[float] = None
    max_total_input_tokens: Optional[int] = None
    max_total_output_tokens: Optional[int] = None
    max_cost_usd: Optional[float] = None
    max_runtime_seconds: Optional[float] = None

    def validate(self) -> None:
        if not self.run_id:
            raise ValueError("run_id is required")
        if not 0.0 < self.max_changed_fraction <= 1.0:
            raise ValueError("max_changed_fraction must be in (0, 1]")
        if self.max_abs_value <= 0:
            raise ValueError("max_abs_value must be positive")
        if not 0.0 < self.threshold < 1.0:
            raise ValueError("threshold must be in (0, 1)")
        for name, value in (
            ("max_total_input_tokens", self.max_total_input_tokens),
            ("max_total_output_tokens", self.max_total_output_tokens),
            ("max_cost_usd", self.max_cost_usd),
            ("max_runtime_seconds", self.max_runtime_seconds),
        ):
            if value is not None and value <= 0:
                raise ValueError("{} must be positive".format(name))
        if self.max_cost_usd is not None and (
            self.input_cost_per_million is None
            or self.output_cost_per_million is None
        ):
            raise ValueError("cost rates are required when max_cost_usd is set")


def _prepare_common(
    checkpoint_path: Path,
    dataset_dir: Path,
    output_dir: Path,
    settings: HarnessSettings,
    *,
    tool_assisted: bool,
    max_traces: int = 0,
    require_full_budget: bool = False,
) -> tuple:
    settings.validate()
    source_model, _ = load_checkpoint(checkpoint_path)
    if not isinstance(source_model, LSTMAcceptor):
        raise ValueError(
            "WSP requires the shared LSTMAcceptor baseline used by lstm_fine_tune.py"
        )
    if output_dir.exists():
        raise FileExistsError("output directory already exists")
    output_dir.mkdir(parents=True)
    snapshot_path = output_dir / (
        "initial_weight_snapshot.json" if tool_assisted else "weight_snapshot.json"
    )
    export_weight_snapshot(checkpoint_path, snapshot_path)
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    diagnostics = build_adaptation_diagnostics(
        checkpoint_path, dataset_dir, threshold=settings.threshold
    )
    diagnostic_path = output_dir / "adaptation_diagnostics.json"
    _write_json(diagnostic_path, diagnostics)
    prompt = build_initial_prompt(snapshot, diagnostics, tool_assisted=tool_assisted,
                                  max_traces=max_traces, require_full_budget=require_full_budget)
    prompt_path = output_dir / ("initial_prompt.txt" if tool_assisted else "prompt.txt")
    prompt_path.write_text(prompt, encoding="utf-8")
    return snapshot, diagnostics, prompt, prompt_path


def _run_record(
    *,
    checkpoint_path: Path,
    output_checkpoint_path: Path,
    dataset_dir: Path,
    output_dir: Path,
    settings: HarnessSettings,
    client: EditingClient,
    prompt_path: Path,
    response_path: Path,
    edit_report: dict,
    input_tokens: int,
    output_tokens: int,
    cost_usd: Optional[float],
    runtime_seconds: float,
    configuration: dict,
) -> None:
    model, metadata = load_checkpoint(checkpoint_path)
    output_hash = sha256_file(output_checkpoint_path)
    artifacts = tuple(
        sorted(str(path.relative_to(output_dir)) for path in output_dir.rglob("*") if path.is_file())
    )
    record = RunRecord(
        run_id=settings.run_id,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        condition="weight_edited",
        stage="weight_editing",
        seed=int(metadata.get("seed", 0)),
        source_checkpoint_id=sha256_file(checkpoint_path),
        output_checkpoint_id=output_hash,
        dataset_manifest_sha256=sha256_file(Path(dataset_dir) / "manifest.json"),
        visible_splits=("adaptation",),
        command="dyck-wsp harness",
        configuration=configuration,
        target_architecture=model.config.architecture,
        objective="binary_acceptor",
        editing_provider=client.provider_name,
        editing_model=client.model_name,
        prompt_path=str(prompt_path.relative_to(output_dir)),
        response_path=str(response_path.relative_to(output_dir)),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=cost_usd,
        runtime_seconds=runtime_seconds,
        changed_parameter_count=edit_report["changed_parameter_count"],
        changed_parameter_fraction=edit_report["changed_parameter_fraction"],
        artifact_paths=artifacts,
    )
    write_run_record(output_dir / "run_record.json", record)


def run_one_shot(
    checkpoint_path: Path,
    dataset_dir: Path,
    output_dir: Path,
    client: EditingClient,
    settings: HarnessSettings,
) -> dict:
    """Run exactly one provider response and apply its single valid edit."""

    configuration = {
        "condition": "one_shot_wsp",
        "provider": client.provider_name,
        "provider_configuration": client.configuration(),
        "model": client.model_name,
        "run_id": settings.run_id,
        "threshold": settings.threshold,
        "max_changed_fraction": settings.max_changed_fraction,
        "max_abs_value": settings.max_abs_value,
        "allowed_parameters": list(settings.allowed_parameters or []),
        "input_cost_per_million": settings.input_cost_per_million,
        "output_cost_per_million": settings.output_cost_per_million,
        "max_total_input_tokens": settings.max_total_input_tokens,
        "max_total_output_tokens": settings.max_total_output_tokens,
        "max_cost_usd": settings.max_cost_usd,
        "max_runtime_seconds": settings.max_runtime_seconds,
    }
    result: Optional[ProviderResult] = None
    cost: Optional[float] = None
    try:
        _, _, prompt, prompt_path = _prepare_common(
            checkpoint_path, dataset_dir, output_dir, settings, tool_assisted=False
        )
        _write_json(output_dir / "configuration.json", configuration)
        messages = [
            {"role": "system", "content": "Follow the experiment protocol exactly."},
            {"role": "user", "content": prompt},
        ]
        result = client.complete(messages)
        _write_json(output_dir / "provider_request.json", result.request)
        _write_json(output_dir / "provider_response.json", result.response)
        _write_json(
            output_dir / "provider_metadata.json",
            {
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "runtime_seconds": result.runtime_seconds,
                "transport_attempts": result.transport_attempts,
            },
        )
        response_path = output_dir / "response.txt"
        response_path.write_text(result.text, encoding="utf-8")
        cost = estimate_cost(
            result,
            input_cost_per_million=settings.input_cost_per_million,
            output_cost_per_million=settings.output_cost_per_million,
        )
        if settings.max_total_input_tokens is not None and (
            result.input_tokens is None
            or result.input_tokens > settings.max_total_input_tokens
        ):
            raise RuntimeError("one-shot input-token budget was exceeded or unreported")
        if settings.max_total_output_tokens is not None and (
            result.output_tokens is None
            or result.output_tokens > settings.max_total_output_tokens
        ):
            raise RuntimeError("one-shot output-token budget was exceeded or unreported")
        if settings.max_runtime_seconds is not None and result.runtime_seconds > settings.max_runtime_seconds:
            raise RuntimeError("one-shot runtime budget was exceeded")
        if settings.max_cost_usd is not None and (cost is None or cost > settings.max_cost_usd):
            raise RuntimeError("one-shot cost budget was exceeded or could not be measured")
        edit = extract_unique_edit(result.text)
        edit_path = output_dir / "edit.json"
        _write_json(edit_path, edit)
        checkpoint_output = output_dir / "edited_checkpoint.pt"
        edit_report = apply_sparse_edit(
            checkpoint_path,
            edit_path,
            checkpoint_output,
            allowed_parameters=settings.allowed_parameters,
            max_changed_fraction=settings.max_changed_fraction,
            max_abs_value=settings.max_abs_value,
        )
        _write_json(output_dir / "edit_report.json", edit_report)
        _run_record(
            checkpoint_path=checkpoint_path,
            output_checkpoint_path=checkpoint_output,
            dataset_dir=dataset_dir,
            output_dir=output_dir,
            settings=settings,
            client=client,
            prompt_path=prompt_path,
            response_path=response_path,
            edit_report=edit_report,
            input_tokens=result.input_tokens or 0,
            output_tokens=result.output_tokens or 0,
            cost_usd=cost,
            runtime_seconds=result.runtime_seconds,
            configuration=configuration,
        )
        status = {"condition": "one_shot_wsp", "run_id": settings.run_id, "status": "complete"}
        _write_json(output_dir / "status.json", status)
        return {**status, **edit_report}
    except Exception as error:
        if output_dir.exists():
            failure = {
                "condition": "one_shot_wsp",
                "error": "{}: {}".format(type(error).__name__, error),
                "run_id": settings.run_id,
                "status": "failed",
            }
            if result is not None:
                failure.update(
                    {
                        "cost_usd": cost,
                        "input_tokens": result.input_tokens,
                        "output_tokens": result.output_tokens,
                        "runtime_seconds": result.runtime_seconds,
                    }
                )
            _write_json(
                output_dir / "status.json",
                failure,
            )
        raise


def _candidate_model_path(
    checkpoint_path: Path,
    candidate_path: Path,
    settings: HarnessSettings,
    directory: Path,
) -> Path:
    output = directory / "candidate.pt"
    apply_sparse_edit(
        checkpoint_path,
        candidate_path,
        output,
        allowed_parameters=settings.allowed_parameters,
        max_changed_fraction=settings.max_changed_fraction,
        max_abs_value=settings.max_abs_value,
    )
    return output


def _inspect_weights(
    checkpoint_path: Path,
    candidate_path: Optional[Path],
    settings: HarnessSettings,
    action: dict,
) -> dict:
    with tempfile.TemporaryDirectory() as temporary:
        source_model, _ = load_checkpoint(checkpoint_path)
        source_state = source_model.state_dict()
        candidate_state = source_state
        if candidate_path is not None:
            model_path = _candidate_model_path(
                checkpoint_path, candidate_path, settings, Path(temporary)
            )
            candidate_model, _ = load_checkpoint(model_path)
            candidate_state = candidate_model.state_dict()
        view = action.get("view", "candidate")
        if view not in ("source", "candidate", "delta"):
            raise ValueError("inspection view must be source, candidate, or delta")
        if view == "source":
            state = source_state
        elif view == "candidate":
            state = candidate_state
        else:
            state = {
                name: candidate_state[name] - source_state[name]
                for name in source_state
            }
        parameter = action.get("parameter")
        if parameter is None:
            return {
                "view": view,
                "parameters": {
                    name: {
                        "max": round(float(tensor.max().item()), 8),
                        "mean": round(float(tensor.mean().item()), 8),
                        "min": round(float(tensor.min().item()), 8),
                        "numel": tensor.numel(),
                        "shape": list(tensor.shape),
                        "std": round(float(tensor.float().std(unbiased=False).item()), 8),
                    }
                    for name, tensor in sorted(state.items())
                }
            }
        if parameter not in state:
            raise ValueError("unknown parameter: {!r}".format(parameter))
        flat = state[parameter].reshape(-1)
        start = action.get("start", 0)
        stop = action.get("stop", min(flat.numel(), start + 32))
        if not isinstance(start, int) or not isinstance(stop, int):
            raise ValueError("inspection bounds must be integers")
        if start < 0 or stop <= start or stop > flat.numel() or stop - start > 64:
            raise ValueError("inspection must select between 1 and 64 valid scalars")
        return {
            "parameter": parameter,
            "shape": list(state[parameter].shape),
            "start": start,
            "stop": stop,
            "values": [round(float(value), 8) for value in flat[start:stop].tolist()],
            "view": view,
        }


def _execute_tool_action(
    *,
    action: dict,
    checkpoint_path: Path,
    dataset_dir: Path,
    output_dir: Path,
    settings: HarnessSettings,
    state: dict,
    source_diagnostics: dict,
    max_passes: int,
    max_traces: int = 0,
    require_full_budget: bool = False,
) -> Dict[str, Any]:
    action_name = action.get("action")
    candidate_path = Path(state["candidate_path"]) if state.get("candidate_path") else None
    if action_name == "inspect":
        return _inspect_weights(checkpoint_path, candidate_path, settings, action)
    if action_name == "trace_pair" and require_full_budget:
        from .wsp_trace import trace_adaptation_pair

        used = state.get("traces_used", 0)
        if used >= max_traces:
            raise ValueError("adaptation trace budget is exhausted")
        view = action.get("view", "source")
        if view != "source":
            raise ValueError("V3 traces must use the source checkpoint")
        trace = trace_adaptation_pair(
            checkpoint_path, source_diagnostics, action.get("negative_example_id"),
            excluded_pair_ids=state.get("traced_pairs", ()),
        )
        state.setdefault("traced_pairs", []).append(trace["pair_id"])
        state["traces_used"] = used + 1
        return {"view": view, "trace": trace, "traces_remaining": max_traces - used - 1}
    if action_name == "note":
        note = action.get("text")
        if not isinstance(note, str) or not note.strip() or len(note) > 4000:
            raise ValueError("note must contain 1 to 4000 characters")
        with (output_dir / "editor_notes.md").open("a", encoding="utf-8") as handle:
            handle.write(note.strip() + "\n\n")
        return {"saved": True}
    if action_name == "submit_edit":
        if require_full_budget and state.get("traces_used", 0) != max_traces:
            raise ValueError("complete all four source traces before submitting a candidate")
        edit = action.get("edit")
        if not isinstance(edit, dict):
            raise ValueError("submit_edit requires an edit object")
        next_index = state["candidate_index"] + 1
        candidate_dir = output_dir / "candidates"
        new_candidate = candidate_dir / "candidate_{}.json".format(next_index)
        _write_json(new_candidate, edit)
        try:
            with tempfile.TemporaryDirectory() as temporary:
                report = apply_sparse_edit(
                    checkpoint_path,
                    new_candidate,
                    Path(temporary) / "candidate.pt",
                    allowed_parameters=settings.allowed_parameters,
                    max_changed_fraction=settings.max_changed_fraction,
                    max_abs_value=settings.max_abs_value,
                )
        except Exception:
            new_candidate.unlink(missing_ok=True)
            raise
        state["candidate_index"] = next_index
        report_path = candidate_dir / "candidate_{}_report.json".format(next_index)
        _write_json(report_path, report)
        state["candidate_path"] = str(new_candidate.resolve())
        return {"accepted": True, **report,
                **({"candidate_index": next_index} if require_full_budget else {})}
    if action_name == "evaluate":
        if candidate_path is None:
            raise ValueError("submit a valid candidate before evaluation")
        if state["passes_used"] >= max_passes:
            raise ValueError("adaptation feedback budget is exhausted")
        if require_full_budget:
            edit = json.loads(candidate_path.read_text(encoding="utf-8"))
            fingerprint = sorted(
                (tensor["parameter"], update["flat_index"], torch.tensor(
                    update["new_value"], dtype=torch.float32
                ).item())
                for tensor in edit["edits"] for update in tensor["updates"]
            )
            signature = json.dumps(fingerprint, separators=(",", ":"))
            evaluated = state.setdefault("evaluated_candidates", {})
            if signature in evaluated.values():
                raise ValueError("this checkpoint has already been evaluated; submit a distinct candidate")
        with tempfile.TemporaryDirectory() as temporary:
            candidate_model = _candidate_model_path(
                checkpoint_path, candidate_path, settings, Path(temporary)
            )
            candidate_diagnostics = build_adaptation_diagnostics(
                candidate_model, dataset_dir, threshold=settings.threshold
            )
        state["passes_used"] += 1
        comparison = compare_diagnostics(source_diagnostics, candidate_diagnostics)
        pass_path = output_dir / "candidates" / "candidate_{}_pass_{}.json".format(
            state["candidate_index"], state["passes_used"]
        )
        _write_json(pass_path, candidate_diagnostics)
        if require_full_budget:
            from .wsp_diagnostics import closing_order_margins

            evaluated[str(state["candidate_index"])] = signature
            return {
                "candidate_index": state["candidate_index"],
                "evaluated_candidates": sorted(map(int, evaluated)),
                "comparison": comparison,
                "closing_order_accuracy": candidate_diagnostics["metrics_by_corruption"]
                .get("closing_order", {}).get("negative_recall"),
                "matched_margins": closing_order_margins(candidate_diagnostics),
                "source_matched_margins": closing_order_margins(source_diagnostics),
            }
        return {
            "comparison": comparison,
            "passes_remaining": max_passes - state["passes_used"],
            "passes_used": state["passes_used"],
            "predictions": candidate_diagnostics["predictions"],
        }
    if action_name == "finalize":
        if require_full_budget:
            if state.get("traces_used", 0) != max_traces or state["passes_used"] != max_passes:
                raise ValueError("V3 requires four source traces and four candidate evaluations before finalizing")
            index = action.get("candidate_index")
            if type(index) is not int or str(index) not in state["evaluated_candidates"]:
                raise ValueError("candidate_index must identify one of the evaluated candidates")
            candidate_path = output_dir / "candidates" / f"candidate_{index}.json"
        if candidate_path is None:
            raise ValueError("submit a valid candidate before finalizing")
        final_edit_path = output_dir / "final_edit.json"
        final_edit_path.write_text(candidate_path.read_text(encoding="utf-8"), encoding="utf-8")
        checkpoint_output = output_dir / "edited_checkpoint.pt"
        edit_report = apply_sparse_edit(
            checkpoint_path,
            final_edit_path,
            checkpoint_output,
            allowed_parameters=settings.allowed_parameters,
            max_changed_fraction=settings.max_changed_fraction,
            max_abs_value=settings.max_abs_value,
        )
        _write_json(output_dir / "final_edit_report.json", edit_report)
        state["finalized"] = True
        if require_full_budget:
            state["selected_candidate_index"] = index
        return {"finalized": True, **edit_report}
    raise ValueError("unsupported action: {!r}".format(action_name))


def run_tool_assisted(
    checkpoint_path: Path,
    dataset_dir: Path,
    output_dir: Path,
    client: EditingClient,
    settings: HarnessSettings,
    *,
    max_passes: int = 10,
    max_turns: int = 40,
    max_inspections: int = 20,
    max_traces: int = 0,
    require_full_budget: bool = False,
    resume: bool = False,
) -> dict:
    """Run a persistent structured-action session with bounded feedback."""

    if not 1 <= max_passes <= 10:
        raise ValueError("max_passes must be between 1 and 10")
    if max_turns <= 0 or max_inspections < 0 or max_traces < 0:
        raise ValueError("turn budget must be positive and inspection and trace budgets non-negative")
    settings.validate()
    state_path = output_dir / "session_state.json"
    if require_full_budget and (max_traces != 4 or max_passes != 4):
        raise ValueError("V3 requires exactly four traces and four evaluations")
    if not require_full_budget and max_traces:
        raise ValueError("trace calls require V3")
    condition = "tool_assisted_wsp_v3" if require_full_budget else "tool_assisted_wsp"
    configuration = {
        "allowed_parameters": list(settings.allowed_parameters or []),
        "condition": condition,
        **({"max_traces": max_traces} if max_traces else {}),
        "input_cost_per_million": settings.input_cost_per_million,
        "max_abs_value": settings.max_abs_value,
        "max_changed_fraction": settings.max_changed_fraction,
        "max_cost_usd": settings.max_cost_usd,
        "max_inspections": max_inspections,
        "max_passes": max_passes,
        "max_runtime_seconds": settings.max_runtime_seconds,
        "max_total_input_tokens": settings.max_total_input_tokens,
        "max_total_output_tokens": settings.max_total_output_tokens,
        "max_turns": max_turns,
        "model": client.model_name,
        "output_cost_per_million": settings.output_cost_per_million,
        "provider": client.provider_name,
        "provider_configuration": client.configuration(),
        "run_id": settings.run_id,
        "threshold": settings.threshold,
    }
    checkpoint_hash = sha256_file(checkpoint_path)
    dataset_hash = sha256_file(Path(dataset_dir) / "manifest.json")
    if resume:
        if not state_path.is_file():
            raise FileNotFoundError("session_state.json is required to resume")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("configuration") != configuration:
            raise ValueError("resume configuration differs from the saved session")
        if state.get("source_checkpoint_sha256") != checkpoint_hash:
            raise ValueError("resume checkpoint differs from the saved session")
        if state.get("dataset_manifest_sha256") != dataset_hash:
            raise ValueError("resume dataset differs from the saved session")
        source_diagnostics = json.loads(
            (output_dir / "adaptation_diagnostics.json").read_text(encoding="utf-8")
        )
        prompt_path = output_dir / "initial_prompt.txt"
    else:
        _, source_diagnostics, prompt, prompt_path = _prepare_common(
            checkpoint_path, dataset_dir, output_dir, settings, tool_assisted=True,
            max_traces=max_traces, require_full_budget=require_full_budget
        )
        _write_json(output_dir / "configuration.json", configuration)
        (output_dir / "editor_notes.md").write_text("", encoding="utf-8")
        state = {
            "candidate_index": 0,
            "candidate_path": None,
            "configuration": configuration,
            "cost_known": True,
            "cost_usd": 0.0,
            "dataset_manifest_sha256": dataset_hash,
            "finalized": False,
            "input_tokens": 0,
            "inspections_used": 0,
            "messages": [
                {"role": "system", "content": "Follow the experiment protocol exactly."},
                {"role": "user", "content": prompt},
            ],
            "output_tokens": 0,
            "passes_used": 0,
            "runtime_seconds": 0.0,
            "source_checkpoint_sha256": checkpoint_hash,
            "turns_used": 0,
        }
        _write_json(state_path, state)

    response_path = output_dir / "transcript.jsonl"
    try:
        while not state["finalized"] and state["turns_used"] < max_turns:
            if settings.max_total_input_tokens is not None and state["input_tokens"] >= settings.max_total_input_tokens:
                raise RuntimeError("input-token budget is exhausted")
            if settings.max_total_output_tokens is not None and state["output_tokens"] >= settings.max_total_output_tokens:
                raise RuntimeError("output-token budget is exhausted")
            if settings.max_runtime_seconds is not None and state["runtime_seconds"] >= settings.max_runtime_seconds:
                raise RuntimeError("runtime budget is exhausted")
            if settings.max_cost_usd is not None and state["cost_usd"] >= settings.max_cost_usd:
                raise RuntimeError("cost budget is exhausted")

            result = client.complete(state["messages"])
            state["turns_used"] += 1
            state["input_tokens"] += result.input_tokens or 0
            state["output_tokens"] += result.output_tokens or 0
            state["runtime_seconds"] += result.runtime_seconds
            turn_cost = estimate_cost(
                result,
                input_cost_per_million=settings.input_cost_per_million,
                output_cost_per_million=settings.output_cost_per_million,
            )
            if turn_cost is None:
                state["cost_known"] = False
            else:
                state["cost_usd"] += turn_cost
            state["messages"].append({"role": "assistant", "content": result.text})
            _append_jsonl(
                response_path,
                {
                    "kind": "editor_response",
                    "request": result.request,
                    "response": result.response,
                    "text": result.text,
                    "transport_attempts": result.transport_attempts,
                    "turn": state["turns_used"],
                },
            )
            if (
                settings.max_total_input_tokens is not None
                and state["input_tokens"] > settings.max_total_input_tokens
            ):
                raise RuntimeError("input-token budget was exceeded")
            if (
                settings.max_total_output_tokens is not None
                and state["output_tokens"] > settings.max_total_output_tokens
            ):
                raise RuntimeError("output-token budget was exceeded")
            if (
                settings.max_runtime_seconds is not None
                and state["runtime_seconds"] > settings.max_runtime_seconds
            ):
                raise RuntimeError("runtime budget was exceeded")
            if settings.max_cost_usd is not None and (
                not state["cost_known"] or state["cost_usd"] > settings.max_cost_usd
            ):
                raise RuntimeError("cost budget was exceeded or could not be measured")

            action: Optional[dict] = None
            accepted = False
            try:
                action = extract_unique_action(result.text)
                if action.get("action") == "inspect" and state["inspections_used"] >= max_inspections:
                    raise ValueError("inspection budget is exhausted")
                tool_result = _execute_tool_action(
                    action=action,
                    checkpoint_path=checkpoint_path,
                    dataset_dir=dataset_dir,
                    output_dir=output_dir,
                    settings=settings,
                    state=state,
                    source_diagnostics=source_diagnostics,
                    max_passes=max_passes,
                    max_traces=max_traces,
                    require_full_budget=require_full_budget,
                )
                if action.get("action") == "inspect":
                    state["inspections_used"] += 1
                accepted = True
            except (KeyError, TypeError, ValueError) as action_error:
                tool_result = {
                    "accepted": False,
                    "error": "{}: {}".format(type(action_error).__name__, action_error),
                }

            tool_event = {
                "accepted": accepted,
                "action": action,
                "inspections_remaining": max_inspections - state["inspections_used"],
                "inspections_used": state["inspections_used"],
                "kind": "tool_result",
                "passes_remaining": max_passes - state["passes_used"],
                "passes_used": state["passes_used"],
                "result": tool_result,
                "turn": state["turns_used"],
                **({"traces_used": state.get("traces_used", 0)} if max_traces else {}),
            }
            _append_jsonl(output_dir / "tool_calls.jsonl", tool_event)
            if not state["finalized"]:
                state["messages"].append(
                    {
                        "role": "user",
                        "content": "TOOL RESULT\n" + json.dumps(tool_event, sort_keys=True),
                    }
                )
            _write_json(state_path, state)

        if not state["finalized"]:
            raise RuntimeError("session ended without a finalized valid edit")
        edit_report = json.loads(
            (output_dir / "final_edit_report.json").read_text(encoding="utf-8")
        )
        _run_record(
            checkpoint_path=checkpoint_path,
            output_checkpoint_path=output_dir / "edited_checkpoint.pt",
            dataset_dir=dataset_dir,
            output_dir=output_dir,
            settings=settings,
            client=client,
            prompt_path=prompt_path,
            response_path=response_path,
            edit_report=edit_report,
            input_tokens=state["input_tokens"],
            output_tokens=state["output_tokens"],
            cost_usd=state["cost_usd"] if state["cost_known"] else None,
            runtime_seconds=state["runtime_seconds"],
            configuration=configuration,
        )
        status = {
            "condition": condition,
            **({"traces_used": state.get("traces_used", 0)} if max_traces else {}),
            **({"selected_candidate_index": state["selected_candidate_index"]} if require_full_budget else {}),
            "passes_used": state["passes_used"],
            "run_id": settings.run_id,
            "status": "complete",
            "turns_used": state["turns_used"],
        }
        _write_json(output_dir / "status.json", status)
        return {**status, **edit_report}
    except Exception as error:
        if output_dir.exists():
            _write_json(state_path, state)
            _write_json(
                output_dir / "status.json",
                {
                    "condition": condition,
                    **({"traces_used": state.get("traces_used", 0)} if max_traces else {}),
                    "error": "{}: {}".format(type(error).__name__, error),
                    "passes_used": state.get("passes_used", 0),
                    "input_tokens": state.get("input_tokens", 0),
                    "output_tokens": state.get("output_tokens", 0),
                    "cost_usd": (
                        state.get("cost_usd") if state.get("cost_known", False) else None
                    ),
                    "runtime_seconds": state.get("runtime_seconds", 0.0),
                    "run_id": settings.run_id,
                    "status": "failed",
                    "turns_used": state.get("turns_used", 0),
                },
            )
        raise
