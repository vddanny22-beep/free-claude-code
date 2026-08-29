"""Encode FCC's neutral reasoning intent into real Anthropic wire fields.

Only needed when Anthropic is the *upstream* provider (``providers.anthropic_api``);
every other consumer of ``core.anthropic`` treats Anthropic as the client-facing
protocol only, so no encoder existed here before.
"""

from free_claude_code.core.reasoning import (
    ReasoningControl,
    ReasoningEffort,
    ReasoningPolicy,
)

# Anthropic's ``output_config.effort`` is a current, model-version-neutral named
# control (no "minimal" tier upstream; FCC's MINIMAL degrades to "low").
_EFFORT_TO_ANTHROPIC = {
    ReasoningEffort.MINIMAL: "low",
    ReasoningEffort.LOW: "low",
    ReasoningEffort.MEDIUM: "medium",
    ReasoningEffort.HIGH: "high",
    ReasoningEffort.XHIGH: "xhigh",
    ReasoningEffort.MAX: "max",
}

_THINKING_BUDGET_MARGIN_TOKENS = 1_024


def anthropic_reasoning_fields(reasoning: ReasoningPolicy) -> dict[str, object]:
    """Return the sparse Anthropic request fields for one resolved reasoning intent.

    Rule #2 (prefer a provider's named effort vocabulary over FCC's numeric scale)
    means an effort-only intent is sent as ``output_config.effort`` rather than a
    fabricated ``thinking.budget_tokens``. An exact client-supplied budget is still
    forwarded through the documented numeric field per rule #3, independent of
    effort. Provider-default intent (no explicit control, no effort) emits no
    compute-control field at all, per rule #4.
    """
    fields: dict[str, object] = {}
    if reasoning.control is ReasoningControl.OFF:
        fields["thinking"] = {"type": "disabled"}
        return fields
    if reasoning.budget_tokens is not None:
        fields["thinking"] = {
            "type": "enabled",
            "budget_tokens": reasoning.budget_tokens,
        }
    if reasoning.effort is not None:
        fields["output_config"] = {"effort": _EFFORT_TO_ANTHROPIC[reasoning.effort]}
    return fields


def apply_thinking_budget_constraints(body: dict[str, object]) -> None:
    """Keep one request internally consistent when extended thinking is enabled.

    Anthropic requires ``max_tokens`` to exceed ``thinking.budget_tokens`` and
    rejects ``temperature``/``top_p`` alongside enabled extended thinking.
    """
    thinking = body.get("thinking")
    if not isinstance(thinking, dict) or thinking.get("type") != "enabled":
        return
    budget = thinking.get("budget_tokens")
    if isinstance(budget, int) and not isinstance(budget, bool):
        max_tokens = body.get("max_tokens")
        minimum = budget + _THINKING_BUDGET_MARGIN_TOKENS
        if not isinstance(max_tokens, int) or max_tokens <= budget:
            body["max_tokens"] = minimum
    body.pop("temperature", None)
    body.pop("top_p", None)
