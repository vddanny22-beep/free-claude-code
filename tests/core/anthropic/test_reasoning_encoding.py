from free_claude_code.core.anthropic import (
    anthropic_reasoning_fields,
    apply_thinking_budget_constraints,
)
from free_claude_code.core.reasoning import ReasoningEffort, ReasoningPolicy


def test_off_sends_disabled_thinking() -> None:
    assert anthropic_reasoning_fields(ReasoningPolicy.off()) == {
        "thinking": {"type": "disabled"}
    }


def test_provider_default_sends_no_compute_control_field() -> None:
    assert anthropic_reasoning_fields(ReasoningPolicy.provider_default()) == {}


def test_named_effort_uses_output_config_effort_not_a_fabricated_budget() -> None:
    fields = anthropic_reasoning_fields(ReasoningPolicy.on(effort=ReasoningEffort.HIGH))

    assert fields == {"output_config": {"effort": "high"}}


def test_minimal_effort_degrades_to_anthropics_low_tier() -> None:
    fields = anthropic_reasoning_fields(
        ReasoningPolicy.on(effort=ReasoningEffort.MINIMAL)
    )

    assert fields == {"output_config": {"effort": "low"}}


def test_exact_client_budget_forwards_through_the_documented_numeric_field() -> None:
    fields = anthropic_reasoning_fields(ReasoningPolicy.on(budget_tokens=4000))

    assert fields == {"thinking": {"type": "enabled", "budget_tokens": 4000}}


def test_exact_budget_and_effort_can_be_set_together() -> None:
    fields = anthropic_reasoning_fields(
        ReasoningPolicy.on(effort=ReasoningEffort.MAX, budget_tokens=4000)
    )

    assert fields == {
        "thinking": {"type": "enabled", "budget_tokens": 4000},
        "output_config": {"effort": "max"},
    }


def test_thinking_budget_raises_a_low_max_tokens_ceiling() -> None:
    body: dict[str, object] = {
        "thinking": {"type": "enabled", "budget_tokens": 4000},
        "max_tokens": 1024,
        "temperature": 0.7,
        "top_p": 0.9,
    }

    apply_thinking_budget_constraints(body)

    assert body["max_tokens"] == 5024
    assert "temperature" not in body
    assert "top_p" not in body


def test_thinking_budget_leaves_an_already_sufficient_max_tokens_alone() -> None:
    body: dict[str, object] = {
        "thinking": {"type": "enabled", "budget_tokens": 4000},
        "max_tokens": 16000,
    }

    apply_thinking_budget_constraints(body)

    assert body["max_tokens"] == 16000


def test_disabled_or_absent_thinking_is_left_untouched() -> None:
    body: dict[str, object] = {
        "thinking": {"type": "disabled"},
        "max_tokens": 512,
        "temperature": 0.5,
    }

    apply_thinking_budget_constraints(body)

    assert body["max_tokens"] == 512
    assert body["temperature"] == 0.5
