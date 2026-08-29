"""Native Anthropic Messages request construction."""

from free_claude_code.application.reasoning import client_reasoning_policy
from free_claude_code.config.constants import ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS
from free_claude_code.core.anthropic import (
    MessagesRequest,
    anthropic_reasoning_fields,
    apply_thinking_budget_constraints,
    dump_messages_request,
)
from free_claude_code.core.reasoning import ReasoningPolicy


def build_native_messages_body(
    request: MessagesRequest,
    *,
    model: str,
    reasoning: ReasoningPolicy,
) -> dict[str, object]:
    """Build the stateless upstream body without translating Messages input."""

    body = dump_messages_request(request)
    body["model"] = model
    body["stream"] = True
    body.setdefault("max_tokens", ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS)

    if reasoning != client_reasoning_policy(request):
        body.pop("thinking", None)
        preserved_output_config = body.pop("output_config", None)
        overrides = anthropic_reasoning_fields(reasoning)
        if "thinking" in overrides:
            body["thinking"] = overrides["thinking"]
        if "output_config" in overrides:
            body["output_config"] = overrides["output_config"]
        elif isinstance(preserved_output_config, dict):
            preserved = {
                key: value
                for key, value in preserved_output_config.items()
                if key != "effort"
            }
            if preserved:
                body["output_config"] = preserved

    apply_thinking_budget_constraints(body)
    return body
