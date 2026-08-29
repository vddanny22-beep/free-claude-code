"""Direct OpenAI Responses-to-Anthropic Messages request translation."""

import json
import re
from collections.abc import Mapping, Sequence
from typing import cast

from free_claude_code.core.anthropic import (
    anthropic_reasoning_fields,
    apply_thinking_budget_constraints,
)
from free_claude_code.core.json_types import JsonValue
from free_claude_code.core.reasoning import ReasoningPolicy

from .errors import ResponsesConversionError
from .models import OpenAIResponsesRequest
from .tools import (
    call_id_from_item,
    convert_tool_choice,
    convert_tools,
    custom_tool_input_text,
    parse_arguments,
    required_str,
)

_DATA_URL_PATTERN = re.compile(
    r"data:([^;,]+);base64,(.*)", flags=re.IGNORECASE | re.DOTALL
)


class _ResponsesAnthropicInputBuilder:
    """Fold Responses input items into Anthropic ``messages`` and ``system``."""

    def __init__(self) -> None:
        self.system_parts: list[str] = []
        self.messages: list[dict[str, object]] = []
        self._quarantined_call_ids: set[str] = set()

    def add(self, item: JsonValue) -> None:
        if isinstance(item, str):
            self._append_user_text(item)
            return
        if not isinstance(item, Mapping):
            return

        item_type = item.get("type")
        if item_type in (None, "message") or "role" in item:
            self._add_message(item)
            return
        if item_type == "reasoning":
            # Replaying a "thinking" block requires a valid Anthropic signature
            # FCC cannot fabricate for content produced by this or another
            # provider. Dropping it here mirrors Anthropic's own documented
            # cross-model behavior: an unreplayable thinking block is silently
            # dropped rather than sent as (rejected) fake verified content.
            return
        if item_type in {"function_call", "custom_tool_call"}:
            self._add_tool_call(item, custom=item_type == "custom_tool_call")
            return
        if item_type in {"function_call_output", "custom_tool_call_output"}:
            self._add_tool_output(item, function=item_type == "function_call_output")
            return
        if item_type in {"input_text", "output_text", "text"}:
            self._append_user_text(_text_from_part(item))
            return
        if item_type == "input_image":
            self._append_user_content([_image_block(item, context="input_image")])
            return
        # Other item types (computer_call*, mcp*, reasoning summaries of a shape
        # we don't recognize, ...) have no Anthropic content-block equivalent and
        # are silently skipped rather than failing the whole request.

    def finish(self) -> tuple[list[str], list[dict[str, object]]]:
        return self.system_parts, self.messages

    def _add_message(self, item: Mapping[str, JsonValue]) -> None:
        role = required_str(item.get("role", "user"), "input.role")
        if role in {"developer", "system"}:
            text = _content_text(item.get("content"))
            if text:
                self.system_parts.append(text)
            return
        if role not in {"user", "assistant"}:
            raise ResponsesConversionError(
                f"Unsupported Responses message role: {role!r}"
            )
        content = _message_content(item.get("content"), allow_images=role == "user")
        if not content:
            return
        self.messages.append({"role": role, "content": content})

    def _add_tool_call(self, item: Mapping[str, JsonValue], *, custom: bool) -> None:
        call_id = call_id_from_item(item)
        name = required_str(item.get("name"), f"{item.get('type')}.name")
        if custom:
            tool_input: object = {"input": custom_tool_input_text(item.get("input"))}
        else:
            try:
                tool_input = parse_arguments(item.get("arguments"))
            except ResponsesConversionError:
                self._quarantined_call_ids.add(call_id)
                return
        block: dict[str, object] = {
            "type": "tool_use",
            "id": call_id,
            "name": name,
            "input": tool_input,
        }
        last = self.messages[-1] if self.messages else None
        if (
            last is not None
            and last.get("role") == "assistant"
            and isinstance(last.get("content"), list)
        ):
            cast("list[object]", last["content"]).append(block)
            return
        self.messages.append({"role": "assistant", "content": [block]})

    def _add_tool_output(
        self, item: Mapping[str, JsonValue], *, function: bool
    ) -> None:
        call_id = call_id_from_item(item)
        if function and call_id in self._quarantined_call_ids:
            return
        content = _tool_result_text(item.get("output"))
        self._append_tool_result(
            {"type": "tool_result", "tool_use_id": call_id, "content": content}
        )

    def _append_user_text(self, text: str) -> None:
        if text:
            self._append_user_content([{"type": "text", "text": text}])

    def _append_user_content(self, blocks: list[dict[str, object]]) -> None:
        last = self.messages[-1] if self.messages else None
        if (
            last is not None
            and last.get("role") == "user"
            and isinstance(last.get("content"), list)
        ):
            cast("list[object]", last["content"]).extend(blocks)
            return
        self.messages.append({"role": "user", "content": list(blocks)})

    def _append_tool_result(self, block: dict[str, object]) -> None:
        last = self.messages[-1] if self.messages else None
        if (
            last is not None
            and last.get("role") == "user"
            and isinstance(last.get("content"), list)
        ):
            cast("list[object]", last["content"]).append(block)
            return
        self.messages.append({"role": "user", "content": [block]})


def build_anthropic_provider_request(
    request: OpenAIResponsesRequest,
    *,
    reasoning: ReasoningPolicy,
) -> dict[str, object]:
    """Build a stateless Anthropic Messages body without a Chat intermediary."""

    builder = _ResponsesAnthropicInputBuilder()
    if request.instructions:
        builder.system_parts.append(request.instructions)
    for item in _input_items(request.input):
        builder.add(item)
    system_parts, messages = builder.finish()
    if not messages:
        raise ResponsesConversionError(
            "Responses request must contain usable input for Anthropic Messages"
        )

    body: dict[str, object] = {"model": request.model, "messages": messages}
    if system_parts:
        body["system"] = "\n\n".join(system_parts)

    tools = convert_tools(request.tools)
    if request.tool_choice != "none" and tools:
        body["tools"] = tools
        if (choice := convert_tool_choice(request.tool_choice)) is not None:
            body["tool_choice"] = choice

    if request.temperature is not None:
        body["temperature"] = request.temperature
    if request.top_p is not None:
        body["top_p"] = request.top_p
    if request.max_output_tokens is not None:
        body["max_tokens"] = request.max_output_tokens

    body.update(anthropic_reasoning_fields(reasoning))
    apply_thinking_budget_constraints(body)
    return body


def _input_items(value: JsonValue) -> Sequence[JsonValue]:
    if value is None:
        return ()
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return value
    return (value,)


def _text_from_part(part: Mapping[str, JsonValue]) -> str:
    for key in ("text", "input_text", "output_text", "refusal"):
        value = part.get(key)
        if isinstance(value, str):
            return value
    return ""


def _content_text(value: JsonValue) -> str:
    parts = [
        str(block["text"])
        for block in _message_content(value, allow_images=False)
        if block.get("type") == "text"
    ]
    return "\n\n".join(parts)


def _message_content(
    value: JsonValue, *, allow_images: bool
) -> list[dict[str, object]]:
    if isinstance(value, str):
        return [{"type": "text", "text": value}] if value else []
    if not isinstance(value, Sequence) or isinstance(value, bytes | bytearray):
        if isinstance(value, Mapping):
            text = _text_from_part(value)
            return [{"type": "text", "text": text}] if text else []
        return []

    blocks: list[dict[str, object]] = []
    for part in value:
        if isinstance(part, str):
            if part:
                blocks.append({"type": "text", "text": part})
            continue
        if not isinstance(part, Mapping):
            continue
        part_type = part.get("type")
        if part_type in {"input_text", "output_text", "text", "refusal"} or (
            "text" in part
        ):
            if text := _text_from_part(part):
                blocks.append({"type": "text", "text": text})
            continue
        if allow_images and part_type == "input_image":
            blocks.append(_image_block(part, context="input_image"))
    return blocks


def _image_block(part: Mapping[str, JsonValue], *, context: str) -> dict[str, object]:
    source = part.get("image_url")
    url: str | None = None
    if isinstance(source, str) and source:
        url = source
    elif isinstance(source, Mapping):
        candidate = source.get("url")
        if isinstance(candidate, str) and candidate:
            url = candidate
    if url is None:
        raise ResponsesConversionError(f"{context}.image_url requires a non-empty URL")
    return {"type": "image", "source": _anthropic_image_source(url)}


def _anthropic_image_source(url: str) -> dict[str, object]:
    match = _DATA_URL_PATTERN.fullmatch(url)
    if match is None:
        return {"type": "url", "url": url}
    media_type, data = match.groups()
    return {"type": "base64", "media_type": media_type, "data": data}


def _tool_result_text(value: JsonValue) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, separators=(",", ":"))
