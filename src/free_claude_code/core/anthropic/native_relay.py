"""Relay a native Anthropic Messages SSE stream while retaining public identity.

Mirrors :class:`core.openai_responses.native.NativeResponsesRelay` for the
Messages protocol: used by a provider whose upstream already speaks Anthropic
Messages natively, so the wire body needs no cross-protocol reconstruction.
"""

from collections.abc import Mapping

from .streaming import format_sse_event

_TERMINAL_EVENT_TYPES = frozenset({"message_stop", "error"})


class NativeMessagesRelay:
    """Relay one native Anthropic Messages lifecycle, rewriting the public model."""

    def __init__(self, *, public_model: str) -> None:
        self._public_model = public_model
        self._terminal_type: str | None = None

    @property
    def completed(self) -> bool:
        return self._terminal_type is not None

    def feed(self, event_type: str, payload: Mapping[str, object]) -> str:
        """Format one upstream event after rewriting FCC-owned model metadata."""
        if self._terminal_type is not None:
            raise ValueError(
                f"Anthropic event {event_type!r} arrived after terminal "
                f"event {self._terminal_type!r}."
            )
        data = dict(payload)
        if event_type == "message_start":
            message = data.get("message")
            if isinstance(message, Mapping):
                message = dict(message)
                message["model"] = self._public_model
                data["message"] = message
        if event_type in _TERMINAL_EVENT_TYPES:
            self._terminal_type = event_type
        return format_sse_event(event_type, data)
