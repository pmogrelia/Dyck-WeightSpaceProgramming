"""Provider-neutral clients used by the weight-editing harnesses."""

import json
import os
import socket
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence


@dataclass(frozen=True)
class ProviderResult:
    text: str
    request: Dict[str, Any]
    response: Dict[str, Any]
    input_tokens: Optional[int]
    output_tokens: Optional[int]
    runtime_seconds: float
    transport_attempts: int


class EditingClient:
    provider_name = "unknown"
    model_name = "unknown"

    def complete(self, messages: Sequence[Dict[str, str]]) -> ProviderResult:
        raise NotImplementedError

    def configuration(self) -> Dict[str, Any]:
        return {"model": self.model_name, "provider": self.provider_name}


class StaticResponseClient(EditingClient):
    """Deterministic offline client for dry runs and tests."""

    provider_name = "static"

    def __init__(self, responses: Sequence[str], model_name: str = "static-response"):
        if not responses:
            raise ValueError("at least one static response is required")
        self.responses = list(responses)
        self.model_name = model_name

    def complete(self, messages: Sequence[Dict[str, str]]) -> ProviderResult:
        assistant_turns = sum(message.get("role") == "assistant" for message in messages)
        if assistant_turns >= len(self.responses):
            raise RuntimeError("static response sequence is exhausted")
        text = self.responses[assistant_turns]
        request = {"messages": list(messages), "model": self.model_name}
        return ProviderResult(
            text=text,
            request=request,
            response={"choices": [{"message": {"content": text}}], "mock": True},
            input_tokens=0,
            output_tokens=0,
            runtime_seconds=0.0,
            transport_attempts=1,
        )

    def configuration(self) -> Dict[str, Any]:
        return {"model": self.model_name, "provider": self.provider_name}

    @classmethod
    def from_file(cls, path: Path, model_name: str = "static-response"):
        text = Path(path).read_text(encoding="utf-8")
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            responses = [text]
        else:
            if isinstance(value, list):
                responses = [item if isinstance(item, str) else json.dumps(item) for item in value]
            elif isinstance(value, dict) and isinstance(value.get("responses"), list):
                responses = [
                    item if isinstance(item, str) else json.dumps(item)
                    for item in value["responses"]
                ]
            else:
                responses = [text]
        return cls(responses, model_name=model_name)


class OpenAICompatibleClient(EditingClient):
    """Minimal `/chat/completions` client for configurable compatible APIs."""

    provider_name = "openai-compatible"

    def __init__(
        self,
        *,
        base_url: str,
        api_key_env: str,
        model_name: str,
        temperature: float = 0.0,
        max_output_tokens: int = 4096,
        reasoning_effort: Optional[str] = None,
        timeout_seconds: float = 300.0,
        max_retries: int = 1,
    ):
        if not base_url.startswith("https://"):
            raise ValueError("base_url must use HTTPS")
        if max_output_tokens <= 0 or timeout_seconds <= 0 or max_retries < 0:
            raise ValueError("provider limits must be positive")
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.model_name = model_name
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.reasoning_effort = reasoning_effort
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

    def complete(self, messages: Sequence[Dict[str, str]]) -> ProviderResult:
        api_key = os.environ.get(self.api_key_env)
        if not api_key:
            raise RuntimeError("required API key environment variable is not set")
        payload: Dict[str, Any] = {
            "messages": list(messages),
            "model": self.model_name,
            "temperature": self.temperature,
            "max_tokens": self.max_output_tokens,
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=body,
            headers={
                "Authorization": "Bearer " + api_key,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        started = time.monotonic()
        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(
                    request, timeout=self.timeout_seconds
                ) as response_handle:
                    raw = response_handle.read().decode("utf-8")
                response = json.loads(raw)
                text = response["choices"][0]["message"]["content"]
                usage = response.get("usage") or {}
                return ProviderResult(
                    text=text,
                    request=payload,
                    response=response,
                    input_tokens=usage.get("prompt_tokens") or usage.get("input_tokens"),
                    output_tokens=usage.get("completion_tokens") or usage.get("output_tokens"),
                    runtime_seconds=time.monotonic() - started,
                    transport_attempts=attempt + 1,
                )
            except urllib.error.HTTPError as error:
                last_error = error
                break
            except (json.JSONDecodeError, KeyError) as error:
                last_error = error
                break
            except (urllib.error.URLError, TimeoutError, socket.timeout) as error:
                last_error = error
                if attempt >= self.max_retries:
                    break
                time.sleep(min(2 ** attempt, 8))
        raise RuntimeError("provider request failed: {}".format(last_error))

    def configuration(self) -> Dict[str, Any]:
        return {
            "api_key_env": self.api_key_env,
            "base_url": self.base_url,
            "max_output_tokens": self.max_output_tokens,
            "max_retries": self.max_retries,
            "model": self.model_name,
            "provider": self.provider_name,
            "reasoning_effort": self.reasoning_effort,
            "temperature": self.temperature,
            "timeout_seconds": self.timeout_seconds,
        }


class ResponsesClient(EditingClient):
    """Client for a ``/responses`` text-generation endpoint."""

    provider_name = "openai-responses"

    def __init__(
        self,
        *,
        base_url: str,
        api_key_env: str,
        model_name: str,
        temperature: Optional[float] = None,
        max_output_tokens: int = 4096,
        reasoning_effort: Optional[str] = None,
        timeout_seconds: float = 300.0,
        max_retries: int = 1,
        stream: bool = False,
    ):
        if not base_url.startswith("https://"):
            raise ValueError("base_url must use HTTPS")
        if max_output_tokens <= 0 or timeout_seconds <= 0 or max_retries < 0:
            raise ValueError("provider limits must be positive")
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.model_name = model_name
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.reasoning_effort = reasoning_effort
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.stream = stream

    def _trace(self, message: str) -> None:
        print(f"{self.provider_name}: {message}", file=sys.stderr, flush=True)

    def _read_stream(self, handle) -> Dict[str, Any]:
        """Read SSE frames and expose progress without logging model content."""
        data = []
        seen = set()
        last_event = "HTTP headers"
        response_id = None
        started = time.monotonic()
        next_update = started + 30
        frames = 0
        try:
            for raw_line in handle:
                line = raw_line.decode("utf-8").rstrip("\r\n")
                if line.startswith("data:"):
                    data.append(line[5:].lstrip(" "))
                    continue
                if line or not data:
                    continue
                event = json.loads("\n".join(data))
                data.clear()
                event_type = event.get("type", "unknown")
                frames += 1
                response = event.get("response") or {}
                response_id = response.get("id") or response_id
                last_event = event_type
                if event_type not in seen:
                    suffix = f" (response ID {response_id})" if response_id else ""
                    self._trace(f"received {event_type} at +{time.monotonic() - started:.1f}s{suffix}")
                    seen.add(event_type)
                now = time.monotonic()
                if now >= next_update:
                    self._trace(f"stream active at +{now - started:.1f}s ({frames} events, latest {last_event})")
                    next_update = now + 30
                if event_type == "response.completed":
                    return response
                if event_type in {"response.failed", "response.incomplete", "error"}:
                    details = response.get("error") or response.get("incomplete_details") or event
                    code = details.get("code") or details.get("reason") or "unspecified"
                    raise RuntimeError(f"{event_type}: {code} (response ID {response_id})")
        except (socket.timeout, TimeoutError) as error:
            raise RuntimeError(
                f"stream read timed out after {last_event} (response ID {response_id})"
            ) from error
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise RuntimeError(
                f"stream read failed after {last_event} ({type(error).__name__}, response ID {response_id})"
            ) from error
        raise RuntimeError(
            f"stream closed before completion after {last_event} (response ID {response_id})"
        )

    @staticmethod
    def _output_text(response: Dict[str, Any]) -> str:
        parts = []
        for item in response.get("output") or []:
            if item.get("type") != "message":
                continue
            for content in item.get("content") or []:
                if content.get("type") == "output_text" and isinstance(content.get("text"), str):
                    parts.append(content["text"])
        if not parts:
            raise KeyError("Responses API result contains no output_text")
        return "\n".join(parts)

    def complete(self, messages: Sequence[Dict[str, str]]) -> ProviderResult:
        api_key = os.environ.get(self.api_key_env)
        if not api_key:
            raise RuntimeError("required API key environment variable is not set")
        payload: Dict[str, Any] = {
            "input": list(messages),
            "max_output_tokens": self.max_output_tokens,
            "model": self.model_name,
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.reasoning_effort:
            payload["reasoning"] = {"effort": self.reasoning_effort}
        if self.stream:
            payload["stream"] = True
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.base_url + "/responses",
            data=body,
            headers={
                "Authorization": "Bearer " + api_key,
                "Content-Type": "application/json",
                "Accept": "text/event-stream" if self.stream else "application/json",
            },
            method="POST",
        )
        started = time.monotonic()
        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                if self.stream:
                    turn = 1 + sum(message.get("role") == "assistant" for message in messages)
                    self._trace(f"sending turn {turn} ({len(body):,} request bytes)")
                with urllib.request.urlopen(request, timeout=self.timeout_seconds) as handle:
                    if self.stream:
                        content_type = handle.headers.get_content_type()
                        request_id = handle.headers.get("x-request-id")
                        self._trace(f"HTTP {handle.status} {content_type} (request ID {request_id})")
                        if content_type != "text/event-stream":
                            raise RuntimeError(f"expected an SSE stream, got {content_type}")
                        response = self._read_stream(handle)
                    else:
                        response = json.loads(handle.read().decode("utf-8"))
                if response.get("status") != "completed" or response.get("error"):
                    raise RuntimeError(
                        "Responses API status={!r} error={!r}".format(
                            response.get("status"), response.get("error")
                        )
                    )
                usage = response.get("usage") or {}
                return ProviderResult(
                    text=self._output_text(response),
                    request=payload,
                    response=response,
                    input_tokens=usage.get("input_tokens"),
                    output_tokens=usage.get("output_tokens"),
                    runtime_seconds=time.monotonic() - started,
                    transport_attempts=attempt + 1,
                )
            except urllib.error.HTTPError as error:
                try:
                    detail = error.read().decode("utf-8")[:2000]
                except Exception:
                    detail = ""
                last_error = RuntimeError("HTTP {}: {}".format(error.code, detail))
                break
            except (json.JSONDecodeError, KeyError, RuntimeError) as error:
                last_error = error
                break
            except (urllib.error.URLError, TimeoutError, socket.timeout) as error:
                last_error = RuntimeError(f"failed before HTTP headers: {error}") if self.stream else error
                if self.stream or attempt >= self.max_retries:
                    break
                time.sleep(min(2 ** attempt, 8))
        raise RuntimeError("provider request failed: {}".format(last_error))

    def configuration(self) -> Dict[str, Any]:
        return {
            "api_key_env": self.api_key_env,
            "base_url": self.base_url,
            "endpoint": "/responses",
            "max_output_tokens": self.max_output_tokens,
            "max_retries": self.max_retries,
            "model": self.model_name,
            "provider": self.provider_name,
            "reasoning_effort": self.reasoning_effort,
            **({"stream": True} if self.stream else {}),
            "temperature": self.temperature,
            "timeout_seconds": self.timeout_seconds,
        }


class XAIResponsesClient(ResponsesClient):
    """xAI Responses transport with its existing default sampling setting."""

    provider_name = "xai-responses"

    def __init__(self, *, temperature: float = 0.0, **kwargs):
        super().__init__(temperature=temperature, **kwargs)


def estimate_cost(
    result: ProviderResult,
    *,
    input_cost_per_million: Optional[float],
    output_cost_per_million: Optional[float],
) -> Optional[float]:
    if input_cost_per_million is None or output_cost_per_million is None:
        return None
    if result.input_tokens is None or result.output_tokens is None:
        return None
    return (
        result.input_tokens * input_cost_per_million
        + result.output_tokens * output_cost_per_million
    ) / 1_000_000
