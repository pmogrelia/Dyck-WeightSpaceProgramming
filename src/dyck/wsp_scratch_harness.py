"""One-shot dense weight generation, kept separate from checkpoint repair."""

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from .lstm_acceptor import LSTMAcceptor, LSTMAcceptorConfig
from .protocol import RunRecord, write_run_record
from .weight_editing import model_contract, save_checkpoint, sha256_file
from .wsp_provider import EditingClient, ProviderResult, estimate_cost


DENSE_PROGRAM_FORMAT_VERSION = "dense-weight-program-v1"
ZERO_DEFAULT_PROGRAM_FORMAT_VERSION = "zero-default-weight-program-v1"
LEGACY_SCRATCH_PROMPT = "framed-v1"
RAW_BRACKET_SCRATCH_PROMPT = "raw-brackets-v2"
SCRATCH_PROMPT_VERSIONS = (LEGACY_SCRATCH_PROMPT, RAW_BRACKET_SCRATCH_PROMPT)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _extract_objects(text: str):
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


def extract_unique_dense_program(text: str, *, format_version: str = DENSE_PROGRAM_FORMAT_VERSION) -> dict:
    programs = [
        value
        for value in _extract_objects(text)
        if value.get("format_version") == format_version
    ]
    if len(programs) != 1:
        raise ValueError(f"response must contain exactly one {format_version} object")
    return programs[0]


def build_scratch_prompt(
    config: LSTMAcceptorConfig,
    *,
    zero_default: bool = False,
    prompt_version: str = RAW_BRACKET_SCRATCH_PROMPT,
) -> str:
    """Describe the task and architecture without exposing any trained weights."""

    model = LSTMAcceptor(config)
    contract = model_contract(model)
    shapes = contract["state_shapes"]
    if prompt_version not in SCRATCH_PROMPT_VERSIONS:
        raise ValueError(f"unsupported scratch prompt version: {prompt_version}")

    raw_input = (
        "Sequences contain only bracket tokens, with no BOS or EOS. "
        "The classifier reads the hidden state after the final bracket."
    )
    legacy_prompt = prompt_version == LEGACY_SCRATCH_PROMPT
    if zero_default:
        input_description = (
            "Sequences include BOS and EOS. Recurrent hidden and cell states start at zero. "
            "The classifier reads the hidden state after EOS."
            if legacy_prompt
            else raw_input + " Recurrent hidden and cell states start at zero."
        )
        template = {
            "format_version": ZERO_DEFAULT_PROGRAM_FORMAT_VERSION,
            "architecture": config.architecture,
            "default_value": 0,
            "rationale": "one sentence describing the design",
            "tensors": {name: [] for name in sorted(shapes)},
        }
        return (
            "Design the entire parameter state of the supplied LSTM from scratch in one response. "
            "It is a bounded Dyck-2 binary acceptor for correctly nested, matching round and square brackets. "
            "Its final logit is >= 0 for valid and < 0 for invalid. "
            "Token IDs are <pad>=0, <bos>=1, <eos>=2, (=3, )=4, [=5, ]=6. "
            f"{input_description} PyTorch concatenates gate rows in i, f, g, o order. "
            "The input, forget, and output gates use sigmoid and the cell proposal uses tanh. "
            "No source checkpoint, examples, tools, training, feedback, or second response is available.\n\n"
            "Return one JSON object using the template below. Explicitly declare default_value as 0. "
            "For each named tensor, list its nonzero entries as [flat_row_major_index, numeric_value] "
            "pairs with zero-based indices. Include every tensor name; an empty list sets the whole tensor "
            "to zero. Every unlisted coordinate is explicitly assigned zero by the declared default. "
            "Each index may appear once per tensor. Values must be finite and have absolute value <= 100. "
            "Return only data, without code, formulas, or placeholders.\n\n"
            f"Template: {json.dumps(template, separators=(',', ':'))}\n"
            f"Architecture: {json.dumps(contract, sort_keys=True, separators=(',', ':'))}\n"
        )
    tensor_schema = {
        name: {"shape": shape, "values": ["EXACTLY_{}_FINITE_NUMBERS".format(
            math.prod(shape)
        )]}
        for name, shape in shapes.items()
    }
    return """You are writing every weight of a small neural network from scratch in one response.

TASK
Create a binary acceptor for bounded Dyck-2 strings. A positive final logit means valid. A string is valid only when round and square brackets are properly nested, matched, and completely closed. Token IDs are <pad>=0, <bos>=1, <eos>=2, (=3, )=4, [=5, ]=6. {input_description}

MODEL
The fixed target is a one-layer unidirectional PyTorch LSTM. It embeds each token, consumes the complete packed sequence, takes the final hidden state, and applies a one-output linear classifier. PyTorch gate rows are concatenated in i, f, g, o order. The LSTM equations use sigmoid input/forget/output gates and tanh cell candidates. The architecture contract is supplied below.

FROM-SCRATCH BOUNDARY
No trained checkpoint, existing weights, predictions, examples, gradients, optimizer, training loop, tools, execution feedback, or second message are available. You must directly choose all parameter values. Every required scalar must be explicitly present in your response; do not use ellipses, formulas, repetition syntax, code, NaN, or infinity.

OUTPUT
Return exactly one JSON object and no Markdown. Use this format, replacing every placeholder with flat row-major numeric values:
{{"format_version":"dense-weight-program-v1","architecture":"{architecture}","rationale":"short explanation","tensors":{tensor_schema}}}

Every tensor name, shape, and value count must exactly match the contract. Keep absolute values at or below 100.

ARCHITECTURE CONTRACT (JSON)
{contract}
""".format(
        architecture=config.architecture,
        input_description="Inputs include <bos> and <eos>." if legacy_prompt else raw_input,
        tensor_schema=json.dumps(tensor_schema, sort_keys=True, separators=(",", ":")),
        contract=json.dumps(contract, sort_keys=True, separators=(",", ":")),
    )


def materialize_dense_program(
    program: dict,
    output_checkpoint: Path,
    *,
    config: LSTMAcceptorConfig,
    seed: int,
    dataset_manifest_sha256: str,
    max_abs_value: float,
) -> dict:
    """Validate a complete dense program and save it without a source checkpoint."""

    format_version = program.get("format_version")
    zero_default = format_version == ZERO_DEFAULT_PROGRAM_FORMAT_VERSION
    if format_version not in (DENSE_PROGRAM_FORMAT_VERSION, ZERO_DEFAULT_PROGRAM_FORMAT_VERSION):
        raise ValueError("unsupported dense program format")
    if zero_default and (type(program.get("default_value")) not in (int, float) or program["default_value"] != 0):
        raise ValueError("the zero-default program must explicitly declare default_value as 0")
    if program.get("architecture") != config.architecture:
        raise ValueError("dense program names the wrong architecture")
    tensors = program.get("tensors")
    if not isinstance(tensors, dict):
        raise ValueError("dense program tensors must be an object")

    model = LSTMAcceptor(config)
    expected = model.state_dict()
    if set(tensors) != set(expected):
        missing = sorted(set(expected) - set(tensors))
        extra = sorted(set(tensors) - set(expected))
        raise ValueError("dense program tensor mismatch; missing={} extra={}".format(missing, extra))

    state: Dict[str, torch.Tensor] = {}
    maximum = 0.0
    for name, reference in expected.items():
        specification = tensors[name]
        if zero_default:
            if not isinstance(specification, list):
                raise ValueError(f"tensor {name!r} must be a list of coordinate-value pairs")
            values = [0.0] * reference.numel()
            seen = set()
            for entry in specification:
                if not isinstance(entry, list) or len(entry) != 2:
                    raise ValueError(f"tensor {name!r} entries must be [index, value] pairs")
                index, value = entry
                if type(index) is not int or not 0 <= index < len(values) or index in seen:
                    raise ValueError(f"tensor {name!r} has an invalid or duplicate index: {index!r}")
                seen.add(index)
                values[index] = value
        else:
            if not isinstance(specification, dict):
                raise ValueError("tensor {!r} must be an object".format(name))
            if specification.get("shape") != list(reference.shape):
                raise ValueError("tensor {!r} has the wrong shape".format(name))
            values = specification.get("values")
            if not isinstance(values, list) or len(values) != reference.numel():
                raise ValueError("tensor {!r} has the wrong value count".format(name))
        converted = []
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("all generated weights must be numeric")
            number = float(value)
            if not math.isfinite(number) or abs(number) > max_abs_value:
                raise ValueError("generated weight is non-finite or exceeds max_abs_value")
            maximum = max(maximum, abs(number))
            converted.append(number)
        state[name] = torch.tensor(converted, dtype=reference.dtype).reshape(reference.shape)

    model.load_state_dict(state, strict=True)
    parameter_count = sum(tensor.numel() for tensor in state.values())
    manifest = save_checkpoint(
        output_checkpoint,
        model,
        {
            "condition": "weight_generated",
            "dataset_manifest_sha256": dataset_manifest_sha256,
            "generation_protocol": format_version,
            "seed": seed,
        },
    )
    return {
        "changed_parameter_count": parameter_count,
        "changed_parameter_fraction": 1.0,
        "generated_parameter_count": parameter_count,
        "max_absolute_value": maximum,
        "output_checkpoint_sha256": manifest["checkpoint_sha256"],
        "source_checkpoint_sha256": None,
    }


@dataclass(frozen=True)
class ScratchHarnessSettings:
    run_id: str
    seed: int = 167
    max_abs_value: float = 100.0
    input_cost_per_million: Optional[float] = None
    output_cost_per_million: Optional[float] = None
    max_total_input_tokens: Optional[int] = None
    max_total_output_tokens: Optional[int] = None
    max_cost_usd: Optional[float] = None
    max_runtime_seconds: Optional[float] = None
    zero_default: bool = False
    prompt_version: str = RAW_BRACKET_SCRATCH_PROMPT

    def validate(self) -> None:
        if not self.run_id:
            raise ValueError("run_id is required")
        if self.prompt_version not in SCRATCH_PROMPT_VERSIONS:
            raise ValueError(f"unsupported scratch prompt version: {self.prompt_version}")
        if self.max_abs_value <= 0:
            raise ValueError("max_abs_value must be positive")
        for name, value in (
            ("max_total_input_tokens", self.max_total_input_tokens),
            ("max_total_output_tokens", self.max_total_output_tokens),
            ("max_cost_usd", self.max_cost_usd),
            ("max_runtime_seconds", self.max_runtime_seconds),
        ):
            if value is not None and value <= 0:
                raise ValueError("{} must be positive".format(name))
        if self.max_cost_usd is not None and (
            self.input_cost_per_million is None or self.output_cost_per_million is None
        ):
            raise ValueError("cost rates are required when max_cost_usd is set")


def run_scratch_one_shot(
    dataset_dir: Path,
    output_dir: Path,
    client: EditingClient,
    settings: ScratchHarnessSettings,
    config: LSTMAcceptorConfig = LSTMAcceptorConfig(),
) -> dict:
    """Ask for one complete dense LSTM program and save it as a checkpoint."""

    settings.validate()
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError("output directory already exists")
    output_dir.mkdir(parents=True)
    dataset_hash = sha256_file(Path(dataset_dir) / "manifest.json")
    format_version = (
        ZERO_DEFAULT_PROGRAM_FORMAT_VERSION if settings.zero_default else DENSE_PROGRAM_FORMAT_VERSION
    )
    configuration = {
        "condition": "one_shot_scratch_wsp",
        "model_config": asdict(config),
        "program_format": format_version,
        "prompt_version": settings.prompt_version,
        "provider": client.provider_name,
        "provider_configuration": client.configuration(),
        "run_id": settings.run_id,
        "seed": settings.seed,
        "max_abs_value": settings.max_abs_value,
        "input_cost_per_million": settings.input_cost_per_million,
        "output_cost_per_million": settings.output_cost_per_million,
        "max_total_input_tokens": settings.max_total_input_tokens,
        "max_total_output_tokens": settings.max_total_output_tokens,
        "max_cost_usd": settings.max_cost_usd,
        "max_runtime_seconds": settings.max_runtime_seconds,
    }
    _write_json(output_dir / "configuration.json", configuration)
    prompt = build_scratch_prompt(
        config, zero_default=settings.zero_default, prompt_version=settings.prompt_version
    )
    prompt_path = output_dir / "prompt.txt"
    prompt_path.write_text(prompt, encoding="utf-8")
    result: Optional[ProviderResult] = None
    cost: Optional[float] = None
    try:
        messages = [
            {"role": "system", "content": "Follow the from-scratch experiment protocol exactly."},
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
            result.input_tokens is None or result.input_tokens > settings.max_total_input_tokens
        ):
            raise RuntimeError("scratch input-token budget was exceeded or unreported")
        if settings.max_total_output_tokens is not None and (
            result.output_tokens is None or result.output_tokens > settings.max_total_output_tokens
        ):
            raise RuntimeError("scratch output-token budget was exceeded or unreported")
        if settings.max_runtime_seconds is not None and result.runtime_seconds > settings.max_runtime_seconds:
            raise RuntimeError("scratch runtime budget was exceeded")
        if settings.max_cost_usd is not None and (cost is None or cost > settings.max_cost_usd):
            raise RuntimeError("scratch cost budget was exceeded or could not be measured")

        program = extract_unique_dense_program(result.text, format_version=format_version)
        program_path = output_dir / "dense_program.json"
        _write_json(program_path, program)
        checkpoint_path = output_dir / "generated_checkpoint.pt"
        report = materialize_dense_program(
            program,
            checkpoint_path,
            config=config,
            seed=settings.seed,
            dataset_manifest_sha256=dataset_hash,
            max_abs_value=settings.max_abs_value,
        )
        report["program_sha256"] = sha256_file(program_path)
        _write_json(output_dir / "generation_report.json", report)
        artifacts = tuple(
            sorted(str(path.relative_to(output_dir)) for path in output_dir.rglob("*") if path.is_file())
        )
        record = RunRecord(
            run_id=settings.run_id,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            condition="weight_generated",
            stage="weight_generation",
            seed=settings.seed,
            source_checkpoint_id="none:generated-from-scratch",
            output_checkpoint_id=report["output_checkpoint_sha256"],
            dataset_manifest_sha256=dataset_hash,
            visible_splits=(),
            command="dyck-wsp-scratch",
            configuration=configuration,
            target_architecture=config.architecture,
            objective="binary_acceptor",
            editing_provider=client.provider_name,
            editing_model=client.model_name,
            prompt_path=str(prompt_path.relative_to(output_dir)),
            response_path=str(response_path.relative_to(output_dir)),
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            cost_usd=cost,
            runtime_seconds=result.runtime_seconds,
            changed_parameter_count=report["changed_parameter_count"],
            changed_parameter_fraction=1.0,
            artifact_paths=artifacts,
            notes="All weights generated without a source checkpoint or visible data split.",
        )
        write_run_record(output_dir / "run_record.json", record)
        status = {
            "condition": "one_shot_scratch_wsp",
            "cost_usd": cost,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "run_id": settings.run_id,
            "runtime_seconds": result.runtime_seconds,
            "status": "complete",
        }
        _write_json(output_dir / "status.json", status)
        return {**status, **report}
    except (Exception, KeyboardInterrupt) as error:
        failure = {
            "condition": "one_shot_scratch_wsp",
            "error": "{}: {}".format(type(error).__name__, error),
            "run_id": settings.run_id,
            "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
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
        _write_json(output_dir / "status.json", failure)
        raise
