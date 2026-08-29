"""Client-protocol presenters over one upstream Anthropic Messages attempt.

Mirrors :mod:`providers.openai_responses.presentation`: the outer per-attempt
retry loop only depends on the shared :class:`AnthropicStreamPresenter`
protocol, so it does not need to know whether the client is Messages-native
(plain relay) or Responses-native (full conversion). Anthropic's stream
already gives explicit block boundaries (``content_block_start``/``stop``),
so unlike an OpenAI Chat source this presenter never has to infer a block
boundary from delta shape alone, and needs no intermediate Chat-shaped writer.
"""

import time
import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Protocol

from free_claude_code.core.anthropic import NativeMessagesRelay
from free_claude_code.core.failures import ExecutionFailure
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.openai_responses import (
    OpenAIResponsesRequest,
    ReasoningBlockState,
    ResponseBlockCompleter,
    ResponseEventBuilder,
    ResponsesConversionError,
    ResponsesOutputLedger,
    TextBlockState,
    ToolBlockState,
    new_message_item_id,
    new_reasoning_item_id,
    new_response_id,
    openai_error_from_failure,
    reasoning_output_item,
    replay_unsafe_function_call_error,
    responses_tool_identity_from_anthropic_name,
    tool_item,
)
from free_claude_code.core.trace import trace_event


class AnthropicStreamPresenter(Protocol):
    """One client-protocol view over an upstream Anthropic Messages attempt."""

    @property
    def completed(self) -> bool: ...

    @property
    def terminal_failure_completes_wire(self) -> bool: ...

    def start(self) -> Iterable[str]: ...

    def feed(self, event_type: str, payload: JsonObject) -> Iterable[str]: ...

    def terminal_failure(
        self,
        raw_error: Exception,
        failure: ExecutionFailure,
    ) -> Iterable[str]: ...


class NativeMessagesPresenter:
    """Relay one Anthropic Messages attempt as native Anthropic Messages SSE."""

    def __init__(self, *, public_model: str) -> None:
        self._relay = NativeMessagesRelay(public_model=public_model)

    @property
    def completed(self) -> bool:
        return self._relay.completed

    @property
    def terminal_failure_completes_wire(self) -> bool:
        # Anthropic Messages' own terminal failure event is stateless, so the
        # public response-streaming layer synthesizes it, same as every other
        # provider whose client-facing output is Anthropic Messages.
        return False

    def start(self) -> Iterable[str]:
        return ()

    def feed(self, event_type: str, payload: JsonObject) -> Iterable[str]:
        return (self._relay.feed(event_type, payload),)

    def terminal_failure(
        self,
        raw_error: Exception,
        failure: ExecutionFailure,
    ) -> Iterable[str]:
        del raw_error, failure
        return ()


@dataclass(frozen=True, slots=True)
class _StreamUsage:
    """Anthropic usage normalized into Responses usage fields."""

    input_tokens: int
    output_tokens: int
    cached_tokens: int = 0
    cache_write_tokens: int | None = None


class MessagesResponsesPresenter:
    """Translate one Anthropic Messages attempt into OpenAI Responses SSE."""

    def __init__(
        self,
        request: OpenAIResponsesRequest,
        *,
        input_tokens: int,
        response_model: str,
    ) -> None:
        self._request = request
        self._response_model = response_model
        self._response_id = new_response_id()
        self._created_at = int(time.time())
        self._ledger = ResponsesOutputLedger()
        self._events = ResponseEventBuilder()
        self._completer = ResponseBlockCompleter(
            self._ledger,
            events=self._events,
            on_invalid_function_call=self._fail_invalid_function_call,
        )
        self._text_state: TextBlockState | None = None
        self._reasoning_state: ReasoningBlockState | None = None
        self._tool_states: dict[int, ToolBlockState] = {}
        self._usage = _StreamUsage(input_tokens=input_tokens, output_tokens=0)
        self._stop_reason = "end_turn"
        self._seen_message_stop = False
        self._started = False
        self._provisional_error: JsonObject | None = None

    @property
    def completed(self) -> bool:
        return self._seen_message_stop

    @property
    def terminal_failure_completes_wire(self) -> bool:
        # A valid Responses terminal frame carries the full accumulated
        # response state (output items, response id, ...), so only this
        # presenter can build it.
        return True

    def start(self) -> Iterable[str]:
        if self._started:
            return ()
        self._started = True
        return (
            self._events.response_created(self._response_payload(status="in_progress")),
        )

    def feed(self, event_type: str, payload: JsonObject) -> Iterable[str]:
        if event_type == "content_block_start":
            return self._block_start(payload)
        if event_type == "content_block_delta":
            return self._block_delta(payload)
        if event_type == "content_block_stop":
            return self._block_stop(payload)
        if event_type == "message_start":
            self._usage = _merge_usage(
                self._usage, _nested(payload, "message", "usage")
            )
            return ()
        if event_type == "message_delta":
            self._stop_reason = _reported_stop_reason(payload) or self._stop_reason
            self._usage = _merge_usage(self._usage, payload.get("usage"))
            return ()
        if event_type == "message_stop":
            self._seen_message_stop = True
            return self._finish_success()
        return ()

    def terminal_failure(
        self,
        raw_error: Exception,
        failure: ExecutionFailure,
    ) -> Iterable[str]:
        del raw_error
        response = self._response_payload(
            status="failed",
            error=openai_error_from_failure(failure),
        )
        return (self._events.response_failed(response),)

    def _block_start(self, payload: JsonObject) -> list[str]:
        index = payload.get("index")
        block = payload.get("content_block")
        if not isinstance(index, int) or not isinstance(block, Mapping):
            return []
        block_type = block.get("type")
        if block_type == "text":
            return self._start_text_block(block)
        if block_type == "thinking":
            return self._start_reasoning_block(block)
        if block_type == "redacted_thinking":
            return self._emit_opaque_reasoning(block)
        if block_type == "tool_use":
            return self._start_tool_block(index, block)
        # server_tool_use, web_search_tool_result, web_fetch_tool_result, and
        # any future block type have no Responses equivalent; dropped rather
        # than failing a stream the client never asked Anthropic-side tools
        # to open.
        return []

    def _start_text_block(self, block: Mapping[str, object]) -> list[str]:
        output_index = self._ledger.reserve_output_slot()
        state = TextBlockState(
            index=output_index, output_index=output_index, item_id=new_message_item_id()
        )
        self._text_state = state
        self._ledger.set_active_block(state)
        item = {
            "id": state.item_id,
            "type": "message",
            "status": "in_progress",
            "role": "assistant",
            "content": [],
        }
        events = [
            self._events.output_item_added(output_index, item),
            self._events.content_part_added(state.item_id, output_index),
        ]
        eager = block.get("text")
        if isinstance(eager, str) and eager:
            state.text_parts.append(eager)
            events.append(
                self._events.output_text_delta(state.item_id, output_index, eager)
            )
        return events

    def _start_reasoning_block(self, block: Mapping[str, object]) -> list[str]:
        output_index = self._ledger.reserve_output_slot()
        state = ReasoningBlockState(
            index=output_index,
            output_index=output_index,
            item_id=new_reasoning_item_id(),
        )
        self._reasoning_state = state
        self._ledger.set_active_block(state)
        events = [
            self._events.output_item_added(
                output_index, reasoning_output_item(state, status="in_progress")
            )
        ]
        eager = block.get("thinking")
        if isinstance(eager, str) and eager:
            state.text_parts.append(eager)
            events.append(
                self._events.reasoning_text_delta(state.item_id, output_index, eager)
            )
        return events

    def _emit_opaque_reasoning(self, block: Mapping[str, object]) -> list[str]:
        opaque = block.get("data")
        output_index = self._ledger.reserve_output_slot()
        state = ReasoningBlockState(
            index=output_index,
            output_index=output_index,
            item_id=new_reasoning_item_id(),
            encrypted_content=opaque if isinstance(opaque, str) else "",
        )
        self._ledger.set_active_block(state)
        events = [
            self._events.output_item_added(
                output_index, reasoning_output_item(state, status="in_progress")
            )
        ]
        self._ledger.pop_active_block(state.index)
        events.extend(self._completer.complete_block(state))
        return events

    def _start_tool_block(self, index: int, block: Mapping[str, object]) -> list[str]:
        tool_id = block.get("id")
        name = block.get("name")
        if not isinstance(tool_id, str) or not isinstance(name, str):
            return []
        identity = responses_tool_identity_from_anthropic_name(
            self._request.tools, name
        )
        output_index = self._ledger.reserve_output_slot()
        state = ToolBlockState(
            index=output_index,
            output_index=output_index,
            item_id=f"{'ctc' if identity.kind == 'custom' else 'fc'}_"
            f"{uuid.uuid4().hex[:24]}",
            call_id=tool_id,
            kind=identity.kind,
            name=identity.name,
            namespace=identity.namespace,
        )
        self._tool_states[index] = state
        self._ledger.set_active_block(state)
        return [
            self._events.output_item_added(
                output_index, tool_item(state, status="in_progress")
            )
        ]

    def _block_delta(self, payload: JsonObject) -> list[str]:
        index = payload.get("index")
        delta = payload.get("delta")
        if not isinstance(index, int) or not isinstance(delta, Mapping):
            return []
        delta_type = delta.get("type")
        if delta_type == "text_delta":
            text = delta.get("text")
            state = self._text_state
            if state is None or not isinstance(text, str) or not text:
                return []
            state.text_parts.append(text)
            return [
                self._events.output_text_delta(state.item_id, state.output_index, text)
            ]
        if delta_type == "thinking_delta":
            text = delta.get("thinking")
            state = self._reasoning_state
            if state is None or not isinstance(text, str) or not text:
                return []
            state.text_parts.append(text)
            return [
                self._events.reasoning_text_delta(
                    state.item_id, state.output_index, text
                )
            ]
        if delta_type == "input_json_delta":
            partial = delta.get("partial_json")
            tool_state = self._tool_states.get(index)
            if tool_state is not None and isinstance(partial, str) and partial:
                tool_state.argument_parts.append(partial)
            return []
        # signature_delta carries an Anthropic-only verification value with no
        # Responses equivalent.
        return []

    def _block_stop(self, payload: JsonObject) -> list[str]:
        index = payload.get("index")
        if not isinstance(index, int):
            return []
        tool_state = self._tool_states.pop(index, None)
        if tool_state is not None:
            self._ledger.pop_active_block(tool_state.index)
            return self._completer.complete_block(tool_state)
        if self._text_state is not None:
            state = self._text_state
            self._text_state = None
            self._ledger.pop_active_block(state.index)
            return self._completer.complete_block(state)
        if self._reasoning_state is not None:
            state = self._reasoning_state
            self._reasoning_state = None
            self._ledger.pop_active_block(state.index)
            return self._completer.complete_block(state)
        return []

    def _response_payload(
        self,
        *,
        status: str,
        error: Mapping[str, object] | None = None,
        incomplete_details: Mapping[str, str] | None = None,
    ) -> dict[str, object]:
        return {
            "id": self._response_id,
            "object": "response",
            "created_at": self._created_at,
            "status": status,
            "model": self._response_model,
            "output": self._ledger.output(),
            "parallel_tool_calls": (
                True
                if self._request.parallel_tool_calls is None
                else self._request.parallel_tool_calls
            ),
            "tool_choice": (
                "auto"
                if self._request.tool_choice is None
                else self._request.tool_choice
            ),
            "temperature": self._request.temperature,
            "top_p": self._request.top_p,
            "max_output_tokens": self._request.max_output_tokens,
            "usage": _responses_usage(self._usage),
            "error": dict(error) if error is not None else None,
            "incomplete_details": (
                dict(incomplete_details) if incomplete_details is not None else None
            ),
        }

    def _finish_success(self) -> list[str]:
        if self._provisional_error is not None:
            response = self._response_payload(
                status="failed", error=self._provisional_error
            )
            return [self._events.response_failed(response)]
        if self._stop_reason == "max_tokens":
            response = self._response_payload(
                status="incomplete",
                incomplete_details={"reason": "max_output_tokens"},
            )
            return [self._events.response_incomplete(response)]
        response = self._response_payload(status="completed")
        return [self._events.response_completed(response)]

    def _fail_invalid_function_call(
        self, state: ToolBlockState, exc: ResponsesConversionError
    ) -> list[str]:
        trace_event(
            stage="responses",
            event="responses.output.function_call_invalid_arguments",
            source="anthropic_api",
            call_id=state.call_id,
            tool_name=state.name,
            error_type=type(exc).__name__,
        )
        if self._provisional_error is None:
            self._provisional_error = replay_unsafe_function_call_error()
        return []


@dataclass(slots=True)
class AnthropicExecutionOutcome:
    """Provider outcome retained when terminal failure is consumed on-wire."""

    failure: Exception | None = field(default=None)


type AnthropicPresenterFactory = Callable[[], AnthropicStreamPresenter]


def _reported_stop_reason(data: Mapping[str, object]) -> str | None:
    delta = data.get("delta")
    if not isinstance(delta, Mapping):
        return None
    stop_reason = delta.get("stop_reason")
    return stop_reason if isinstance(stop_reason, str) and stop_reason else None


def _merge_usage(current: _StreamUsage, usage_data: object) -> _StreamUsage:
    if not isinstance(usage_data, Mapping):
        return current

    def _int(key: str) -> int | None:
        value = usage_data.get(key)
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    return _StreamUsage(
        input_tokens=_int("input_tokens") or current.input_tokens,
        output_tokens=_int("output_tokens") or current.output_tokens,
        cached_tokens=_int("cache_read_input_tokens") or current.cached_tokens,
        cache_write_tokens=_int("cache_creation_input_tokens"),
    )


def _nested(data: Mapping[str, object], *keys: str) -> object:
    current: object = data
    for key in keys:
        if not isinstance(current, Mapping):
            return None
        current = current.get(key)
    return current


def _responses_usage(usage: _StreamUsage) -> dict[str, object]:
    cached_tokens = usage.cached_tokens
    if not 0 <= cached_tokens <= usage.input_tokens:
        cached_tokens = 0
    input_token_details = {"cached_tokens": cached_tokens}
    cache_write_tokens = usage.cache_write_tokens
    if (
        isinstance(cache_write_tokens, int)
        and 0 <= cache_write_tokens <= usage.input_tokens - cached_tokens
    ):
        input_token_details["cache_write_tokens"] = cache_write_tokens
    return {
        "input_tokens": usage.input_tokens,
        "input_tokens_details": input_token_details,
        "output_tokens": usage.output_tokens,
        # Anthropic does not report a separate thinking-token count; thinking
        # spend is already included in output_tokens.
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": usage.input_tokens + usage.output_tokens,
    }
