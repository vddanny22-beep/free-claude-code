import json

import pytest

from free_claude_code.core.anthropic import NativeMessagesRelay


def _event_payload(frame: str) -> tuple[str, dict[str, object]]:
    lines = frame.splitlines()
    return lines[0].removeprefix("event: "), json.loads(lines[1].removeprefix("data: "))


def test_feed_rewrites_the_public_model_in_message_start() -> None:
    relay = NativeMessagesRelay(public_model="gateway-model")

    frame = relay.feed(
        "message_start",
        {"type": "message_start", "message": {"id": "msg_1", "model": "claude-real"}},
    )

    event_type, payload = _event_payload(frame)
    assert event_type == "message_start"
    message = payload["message"]
    assert isinstance(message, dict)
    assert message["model"] == "gateway-model"
    assert message["id"] == "msg_1"


def test_feed_passes_through_non_message_events_unchanged() -> None:
    relay = NativeMessagesRelay(public_model="gateway-model")

    frame = relay.feed(
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "hi"},
        },
    )

    event_type, payload = _event_payload(frame)
    assert event_type == "content_block_delta"
    delta = payload["delta"]
    assert isinstance(delta, dict)
    assert delta["text"] == "hi"


def test_completed_becomes_true_only_after_a_terminal_event() -> None:
    relay = NativeMessagesRelay(public_model="gateway-model")
    assert relay.completed is False

    relay.feed("content_block_stop", {"type": "content_block_stop", "index": 0})
    assert relay.completed is False

    relay.feed("message_stop", {"type": "message_stop"})
    assert relay.completed is True


def test_feed_after_terminal_event_raises() -> None:
    relay = NativeMessagesRelay(public_model="gateway-model")
    relay.feed("message_stop", {"type": "message_stop"})

    with pytest.raises(ValueError, match="arrived after terminal"):
        relay.feed("ping", {"type": "ping"})
