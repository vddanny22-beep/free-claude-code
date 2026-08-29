import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from free_claude_code.application.errors import InvalidRequestError
from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.anthropic.stream_contracts import (
    assert_anthropic_stream_contract,
    parse_sse_text,
    text_content,
)
from free_claude_code.core.failures import ExecutionFailure, FailureKind
from free_claude_code.core.openai_responses import OpenAIResponsesRequest
from free_claude_code.core.reasoning import ReasoningPolicy
from free_claude_code.providers.admission import ProviderAdmissionController
from free_claude_code.providers.anthropic_api.provider import AnthropicProvider
from tests.providers.support import make_provider_config


def _config() -> Any:
    return make_provider_config(
        api_key="test-anthropic-key",
        base_url="https://api.anthropic.com",
        rate_limit=100,
        rate_window=1,
        max_concurrency=2,
    )


def _admission() -> ProviderAdmissionController:
    return ProviderAdmissionController(
        provider_name="anthropic",
        rate_limit=100,
        rate_window=1,
        max_concurrency=2,
        base_delay=0,
        max_delay=0,
        jitter=0,
    )


def _request() -> MessagesRequest:
    return MessagesRequest(
        model="claude-real-model",
        max_tokens=1024,
        messages=[{"role": "user", "content": "hello"}],
        stream=True,
    )


def _responses_request(**overrides: object) -> OpenAIResponsesRequest:
    payload: dict[str, object] = {
        "model": "claude-real-model",
        "input": "hello",
    }
    payload.update(overrides)
    return OpenAIResponsesRequest.model_validate(payload)


def _sse(*events: tuple[str, dict[str, Any]]) -> str:
    return "".join(
        f"event: {event_type}\ndata: {json.dumps(payload)}\n\n"
        for event_type, payload in events
    )


def _text_stream(text: str) -> str:
    return _sse(
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_1",
                    "model": "claude-real-model",
                    "usage": {"input_tokens": 3, "output_tokens": 0},
                },
            },
        ),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": text},
            },
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {"output_tokens": 2},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    )


def _tool_call_stream() -> str:
    return _sse(
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_1",
                    "model": "claude-real-model",
                    "usage": {"input_tokens": 5, "output_tokens": 0},
                },
            },
        ),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "get_weather",
                    "input": {},
                },
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": '{"city":'},
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": '"NYC"}'},
            },
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use"},
                "usage": {"output_tokens": 8},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    )


async def _collect(stream: AsyncIterator[str]) -> str:
    return "".join([chunk async for chunk in stream])


@pytest.mark.asyncio
async def test_stream_messages_relays_native_sse_with_public_model_and_auth_headers() -> (
    None
):
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            content=_text_stream("hello there").encode(),
            headers={"content-type": "text/event-stream"},
            request=request,
        )

    client = httpx.AsyncClient(
        base_url="https://api.anthropic.com/",
        transport=httpx.MockTransport(handler),
    )
    provider = AnthropicProvider(_config(), admission=_admission(), client=client)

    body = await _collect(
        provider.stream_messages(
            _request(),
            request_id="req_test",
            response_model="anthropic/claude-gateway",
            reasoning=ReasoningPolicy.provider_default(),
        )
    )

    assert len(requests) == 1
    sent = requests[0]
    assert sent.url.path == "/v1/messages"
    assert sent.headers["x-api-key"] == "test-anthropic-key"
    assert sent.headers["anthropic-version"] == "2023-06-01"
    upstream_body = json.loads(sent.content)
    assert upstream_body["model"] == "claude-real-model"
    assert upstream_body["stream"] is True

    events = parse_sse_text(body)
    assert_anthropic_stream_contract(events)
    assert text_content(events) == "hello there"
    assert events[0].data["message"]["model"] == "anthropic/claude-gateway"
    await client.aclose()


@pytest.mark.asyncio
async def test_stream_responses_converts_anthropic_text_into_responses_sse() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            content=_text_stream("hi from anthropic").encode(),
            headers={"content-type": "text/event-stream"},
            request=request,
        )

    client = httpx.AsyncClient(
        base_url="https://api.anthropic.com/",
        transport=httpx.MockTransport(handler),
    )
    provider = AnthropicProvider(_config(), admission=_admission(), client=client)
    request = _responses_request()

    body = await _collect(
        provider.stream_responses(
            request,
            input_tokens=3,
            request_id="req_responses",
            response_model="anthropic/claude-gateway",
        )
    )

    assert len(requests) == 1
    upstream_body = json.loads(requests[0].content)
    assert upstream_body["model"] == "claude-real-model"
    assert upstream_body["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "hello"}]}
    ]
    assert upstream_body["stream"] is True

    events = parse_sse_text(body)
    event_types = [event.event for event in events]
    assert event_types[0] == "response.created"
    assert "response.output_text.delta" in event_types
    assert event_types[-1] == "response.completed"
    deltas = "".join(
        event.data["delta"]
        for event in events
        if event.event == "response.output_text.delta"
    )
    assert deltas == "hi from anthropic"
    assert events[-1].data["response"]["model"] == "anthropic/claude-gateway"
    await client.aclose()


@pytest.mark.asyncio
async def test_stream_responses_converts_anthropic_tool_use_into_function_call() -> (
    None
):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_tool_call_stream().encode(),
            headers={"content-type": "text/event-stream"},
            request=request,
        )

    client = httpx.AsyncClient(
        base_url="https://api.anthropic.com/",
        transport=httpx.MockTransport(handler),
    )
    provider = AnthropicProvider(_config(), admission=_admission(), client=client)
    request = _responses_request(
        tools=[{"type": "function", "name": "get_weather", "parameters": {}}]
    )

    body = await _collect(
        provider.stream_responses(request, response_model="anthropic/claude-gateway")
    )

    events = parse_sse_text(body)
    arguments = "".join(
        event.data["delta"]
        for event in events
        if event.event == "response.function_call_arguments.delta"
    )
    assert arguments == '{"city":"NYC"}'
    done_items = [
        event.data["item"]
        for event in events
        if event.event == "response.output_item.done"
    ]
    assert done_items[0]["name"] == "get_weather"
    assert done_items[0]["arguments"] == '{"city":"NYC"}'
    await client.aclose()


@pytest.mark.asyncio
async def test_list_model_infos_parses_the_data_array() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/models"
        return httpx.Response(
            200,
            json={
                "data": [
                    {"id": "claude-opus-5", "display_name": "Claude Opus 5"},
                    {"id": "claude-sonnet-5", "display_name": "Claude Sonnet 5"},
                    {"not_an_id": "oops"},
                ]
            },
            request=request,
        )

    client = httpx.AsyncClient(
        base_url="https://api.anthropic.com/",
        transport=httpx.MockTransport(handler),
    )
    provider = AnthropicProvider(_config(), admission=_admission(), client=client)

    infos = await provider.list_model_infos()

    assert infos == frozenset(
        {
            ProviderModelInfo(model_id="claude-opus-5"),
            ProviderModelInfo(model_id="claude-sonnet-5"),
        }
    )
    await client.aclose()


@pytest.mark.asyncio
async def test_stream_messages_raises_a_non_retryable_authentication_failure() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={
                "type": "error",
                "error": {
                    "type": "authentication_error",
                    "message": "invalid x-api-key",
                },
            },
            request=request,
        )

    client = httpx.AsyncClient(
        base_url="https://api.anthropic.com/",
        transport=httpx.MockTransport(handler),
    )
    provider = AnthropicProvider(_config(), admission=_admission(), client=client)

    with pytest.raises(ExecutionFailure) as exc_info:
        await _collect(
            provider.stream_messages(
                _request(), response_model="anthropic/claude-gateway"
            )
        )

    assert exc_info.value.kind is FailureKind.AUTHENTICATION
    assert exc_info.value.status_code == 401
    assert exc_info.value.retryable is False
    await client.aclose()


@pytest.mark.asyncio
async def test_stream_messages_retries_a_rate_limited_attempt_and_then_succeeds() -> (
    None
):
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(
                429,
                json={
                    "type": "error",
                    "error": {"type": "rate_limit_error", "message": "slow down"},
                },
                request=request,
            )
        return httpx.Response(
            200,
            content=_text_stream("second try worked").encode(),
            headers={"content-type": "text/event-stream"},
            request=request,
        )

    client = httpx.AsyncClient(
        base_url="https://api.anthropic.com/",
        transport=httpx.MockTransport(handler),
    )
    provider = AnthropicProvider(_config(), admission=_admission(), client=client)

    body = await _collect(
        provider.stream_messages(_request(), response_model="anthropic/claude-gateway")
    )

    assert attempts == 2
    assert text_content(parse_sse_text(body)) == "second try worked"
    await client.aclose()


@pytest.mark.asyncio
async def test_preflight_responses_rejects_input_it_cannot_translate() -> None:
    client = httpx.AsyncClient()
    provider = AnthropicProvider(_config(), admission=_admission(), client=client)

    with pytest.raises(InvalidRequestError):
        provider.preflight_responses(_responses_request(input=[]))
    await client.aclose()
