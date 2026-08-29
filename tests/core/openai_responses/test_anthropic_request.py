import pytest

from free_claude_code.core.openai_responses.anthropic_request import (
    build_anthropic_provider_request,
)
from free_claude_code.core.openai_responses.errors import ResponsesConversionError
from free_claude_code.core.openai_responses.models import OpenAIResponsesRequest
from free_claude_code.core.reasoning import ReasoningEffort, ReasoningPolicy


def _request(**overrides: object) -> OpenAIResponsesRequest:
    payload: dict[str, object] = {
        "model": "provider/model",
        "input": "Hello",
    }
    payload.update(overrides)
    return OpenAIResponsesRequest.model_validate(payload)


def _build(
    request: OpenAIResponsesRequest,
    *,
    reasoning: ReasoningPolicy | None = None,
) -> dict[str, object]:
    return build_anthropic_provider_request(
        request, reasoning=reasoning or ReasoningPolicy.provider_default()
    )


def _messages(body: dict[str, object]) -> list[object]:
    messages = body["messages"]
    assert isinstance(messages, list)
    return messages


def _content_of(body: dict[str, object], index: int) -> list[object]:
    message = _messages(body)[index]
    assert isinstance(message, dict)
    content = message["content"]
    assert isinstance(content, list)
    return content


def test_plain_text_turn_becomes_one_user_message() -> None:
    body = _build(_request(input="Hello there"))

    assert body["model"] == "provider/model"
    assert body["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "Hello there"}]}
    ]
    assert "system" not in body
    assert "max_tokens" not in body


def test_instructions_and_developer_role_both_become_system() -> None:
    body = _build(
        _request(
            instructions="Be terse.",
            input=[
                {
                    "type": "message",
                    "role": "developer",
                    "content": [{"type": "input_text", "text": "House rules."}],
                },
                {"type": "message", "role": "user", "content": "Hi"},
            ],
        )
    )

    assert body["system"] == "Be terse.\n\nHouse rules."


def test_input_image_becomes_an_anthropic_image_block() -> None:
    body = _build(
        _request(
            input=[
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "Look at this"},
                        {
                            "type": "input_image",
                            "image_url": "data:image/png;base64,AAAA",
                        },
                    ],
                }
            ]
        )
    )

    content = _content_of(body, 0)
    assert content[0] == {"type": "text", "text": "Look at this"}
    assert content[1] == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"},
    }


def test_remote_image_url_becomes_a_url_source() -> None:
    body = _build(
        _request(
            input=[
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_image",
                            "image_url": "https://example.com/cat.png",
                        }
                    ],
                }
            ]
        )
    )

    content = _content_of(body, 0)
    assert content[0] == {
        "type": "image",
        "source": {"type": "url", "url": "https://example.com/cat.png"},
    }


def test_function_call_and_output_round_trip_as_tool_use_and_tool_result() -> None:
    body = _build(
        _request(
            input=[
                {"type": "message", "role": "user", "content": "What's the weather?"},
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "get_weather",
                    "arguments": '{"city":"NYC"}',
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": "Sunny, 72F",
                },
            ]
        )
    )

    messages = _messages(body)
    assert messages[0] == {
        "role": "user",
        "content": [{"type": "text", "text": "What's the weather?"}],
    }
    assert messages[1] == {
        "role": "assistant",
        "content": [
            {
                "type": "tool_use",
                "id": "call_1",
                "name": "get_weather",
                "input": {"city": "NYC"},
            }
        ],
    }
    assert messages[2] == {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "call_1", "content": "Sunny, 72F"}
        ],
    }


def test_reasoning_items_are_dropped_not_replayed() -> None:
    body = _build(
        _request(
            input=[
                {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "thinking..."}],
                },
                {"type": "message", "role": "user", "content": "Hi"},
            ]
        )
    )

    assert body["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "Hi"}]}
    ]


def test_function_tool_becomes_an_anthropic_input_schema_tool() -> None:
    body = _build(
        _request(
            input="Hi",
            tools=[
                {
                    "type": "function",
                    "name": "get_weather",
                    "description": "Look up weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                }
            ],
            tool_choice="required",
        )
    )

    assert body["tools"] == [
        {
            "name": "get_weather",
            "description": "Look up weather",
            "input_schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
            },
        }
    ]
    assert body["tool_choice"] == {"type": "any"}


def test_tool_choice_none_omits_tools_entirely() -> None:
    body = _build(
        _request(
            input="Hi",
            tools=[{"type": "function", "name": "get_weather", "parameters": {}}],
            tool_choice="none",
        )
    )

    assert "tools" not in body
    assert "tool_choice" not in body


def test_max_output_tokens_maps_directly_when_present() -> None:
    body = _build(_request(input="Hi", max_output_tokens=2048))

    assert body["max_tokens"] == 2048


def test_temperature_and_top_p_pass_through() -> None:
    body = _build(_request(input="Hi", temperature=0.4, top_p=0.9))

    assert body["temperature"] == 0.4
    assert body["top_p"] == 0.9


def test_named_effort_is_encoded_as_output_config_effort() -> None:
    body = _build(
        _request(input="Hi"),
        reasoning=ReasoningPolicy.on(effort=ReasoningEffort.HIGH),
    )

    assert body["output_config"] == {"effort": "high"}
    assert "thinking" not in body


def test_empty_input_raises_a_conversion_error() -> None:
    with pytest.raises(ResponsesConversionError):
        build_anthropic_provider_request(
            _request(input=[]), reasoning=ReasoningPolicy.provider_default()
        )
