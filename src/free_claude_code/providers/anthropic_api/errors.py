"""Anthropic upstream HTTP and SSE error classification.

Wire error-*type* strings (``"rate_limit_error"``, ...) are owned by
:mod:`core.anthropic.errors`; this module only maps HTTP status integers to
FCC's neutral failure semantics for the rare case Anthropic returns a non-2xx
response whose body does not parse into that vocabulary at all.
"""

import json
from collections.abc import Mapping
from typing import Any

import httpx

from free_claude_code.core.anthropic import anthropic_failure_for_error_type
from free_claude_code.core.diagnostics import (
    ERROR_DETAIL_DISPLAY_CAP_BYTES,
    attach_upstream_error_body,
)
from free_claude_code.core.failures import ExecutionFailure, FailureKind

_STATUS_FAILURE_KINDS: dict[int, tuple[FailureKind, bool]] = {
    400: (FailureKind.INVALID_REQUEST, False),
    401: (FailureKind.AUTHENTICATION, False),
    402: (FailureKind.PERMISSION, False),
    403: (FailureKind.PERMISSION, False),
    404: (FailureKind.INVALID_REQUEST, False),
    413: (FailureKind.INVALID_REQUEST, False),
    429: (FailureKind.RATE_LIMIT, True),
}


class AnthropicStreamFailure(RuntimeError):
    """A top-level ``event: error`` arrived on an already-open Anthropic SSE stream."""

    def __init__(self, error_type: str, message: str) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.message = message


class AnthropicHttpError(RuntimeError):
    """A non-2xx Anthropic HTTP response, parsed from its body exactly once."""

    def __init__(self, status_code: int, error_type: str | None, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_type = error_type
        self.message = message


def anthropic_failure_override(exc: Exception) -> ExecutionFailure | None:
    """Provider-owned override consumed by ``classify_provider_failure``."""
    if isinstance(exc, AnthropicStreamFailure):
        return anthropic_failure_for_error_type(exc.error_type, exc.message)
    if isinstance(exc, AnthropicHttpError):
        if exc.error_type is not None:
            return anthropic_failure_for_error_type(exc.error_type, exc.message)
        kind, retryable = _STATUS_FAILURE_KINDS.get(
            exc.status_code, (FailureKind.UPSTREAM, exc.status_code >= 500)
        )
        return ExecutionFailure(
            kind=kind,
            status_code=exc.status_code,
            message=exc.message,
            retryable=retryable,
        )
    return None


def anthropic_stream_failure_from_event(
    data: Mapping[str, object],
) -> AnthropicStreamFailure:
    """Parse one top-level Anthropic ``error`` SSE event into a typed failure.

    An unrecognized or missing ``error.type`` still classifies safely: the
    empty string is not a real Anthropic wire type, so
    ``anthropic_failure_for_error_type`` falls back to its own neutral
    upstream/retryable default rather than one owned here.
    """
    error = data.get("error")
    error_type = ""
    message = "Anthropic stream reported an error."
    if isinstance(error, Mapping):
        raw_type = error.get("type")
        raw_message = error.get("message")
        if isinstance(raw_type, str) and raw_type:
            error_type = raw_type
        if isinstance(raw_message, str) and raw_message:
            message = raw_message
    return AnthropicStreamFailure(error_type, message)


async def anthropic_response_error(response: httpx.Response) -> AnthropicHttpError:
    """Read one bounded error body and classify it exactly once."""
    body, truncated = await _read_bounded_body(response)
    error_type, message = _parse_error_body(body)
    if message is None:
        message = (
            f"Anthropic returned HTTP {response.status_code} with an unreadable body."
        )
    error = AnthropicHttpError(response.status_code, error_type, message)
    attach_upstream_error_body(error, body, truncated=truncated)
    return error


def _parse_error_body(body: bytes) -> tuple[str | None, str | None]:
    try:
        parsed: Any = json.loads(body)
    except json.JSONDecodeError, UnicodeDecodeError:
        return None, None
    if not isinstance(parsed, dict):
        return None, None
    error = parsed.get("error")
    if not isinstance(error, dict):
        return None, None
    error_type = error.get("type")
    message = error.get("message")
    return (
        error_type if isinstance(error_type, str) else None,
        message if isinstance(message, str) else None,
    )


async def _read_bounded_body(response: httpx.Response) -> tuple[bytes, bool]:
    limit = ERROR_DETAIL_DISPLAY_CAP_BYTES
    body = bytearray()
    async for chunk in response.aiter_bytes():
        remaining = limit + 1 - len(body)
        if remaining <= 0:
            break
        body.extend(chunk[:remaining])
        if len(body) > limit:
            break
    truncated = len(body) > limit
    return bytes(body[:limit]), truncated
