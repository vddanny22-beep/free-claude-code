"""Parse a raw Anthropic Messages SSE response into discrete events."""

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from free_claude_code.providers.stream_recovery import TruncatedProviderStreamError


async def iter_anthropic_sse(
    response: httpx.Response,
) -> AsyncIterator[tuple[str, dict[str, Any]]]:
    """Yield ``(event_type, data)`` pairs from one Anthropic Messages SSE body."""

    event_type = ""
    data_lines: list[str] = []
    async for line in response.aiter_lines():
        if not line:
            if not data_lines:
                event_type = ""
                continue
            raw_data = "\n".join(data_lines)
            data_lines = []
            try:
                payload = json.loads(raw_data)
            except json.JSONDecodeError as exc:
                raise TruncatedProviderStreamError(
                    "Anthropic returned malformed Messages SSE."
                ) from exc
            if not isinstance(payload, dict):
                raise TruncatedProviderStreamError(
                    "Anthropic returned a non-object Messages event."
                )
            resolved_type = event_type or payload.get("type")
            event_type = ""
            if isinstance(resolved_type, str) and resolved_type:
                yield resolved_type, payload
            continue
        if line.startswith("event:"):
            event_type = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
    if data_lines:
        raise TruncatedProviderStreamError(
            "Anthropic Messages stream ended during an SSE event."
        )
