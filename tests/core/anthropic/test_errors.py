import pytest

from free_claude_code.core.anthropic import (
    anthropic_error_payload,
    anthropic_failure_for_error_type,
    anthropic_status_for_error_type,
)
from free_claude_code.core.failures import FailureKind


@pytest.mark.parametrize(
    ("error_type", "status_code"),
    [
        ("invalid_request_error", 400),
        ("authentication_error", 401),
        ("billing_error", 402),
        ("permission_error", 403),
        ("not_found_error", 404),
        ("request_too_large", 413),
        ("rate_limit_error", 429),
        ("api_error", 500),
        ("timeout_error", 504),
        ("overloaded_error", 529),
        ("future_error", 500),
    ],
)
def test_anthropic_status_for_error_type(error_type: str, status_code: int) -> None:
    assert anthropic_status_for_error_type(error_type) == status_code


@pytest.mark.parametrize(
    ("error_type", "kind", "status_code", "retryable"),
    [
        ("invalid_request_error", FailureKind.INVALID_REQUEST, 400, False),
        ("authentication_error", FailureKind.AUTHENTICATION, 401, False),
        ("billing_error", FailureKind.PERMISSION, 402, False),
        ("permission_error", FailureKind.PERMISSION, 403, False),
        ("not_found_error", FailureKind.INVALID_REQUEST, 404, False),
        ("request_too_large", FailureKind.INVALID_REQUEST, 413, False),
        ("rate_limit_error", FailureKind.RATE_LIMIT, 429, True),
        ("api_error", FailureKind.UPSTREAM, 500, True),
        ("timeout_error", FailureKind.TIMEOUT, 504, True),
        ("overloaded_error", FailureKind.OVERLOADED, 529, True),
        ("some_future_type", FailureKind.UPSTREAM, 500, True),
        ("", FailureKind.UPSTREAM, 500, True),
    ],
)
def test_anthropic_failure_for_error_type(
    error_type: str, kind: FailureKind, status_code: int, retryable: bool
) -> None:
    failure = anthropic_failure_for_error_type(error_type, "boom")

    assert failure.kind is kind
    assert failure.status_code == status_code
    assert failure.retryable is retryable
    assert failure.message == "boom"


def test_anthropic_error_payload_adds_request_id_and_redacts_credentials() -> None:
    payload = anthropic_error_payload(
        error_type="api_error",
        message="failed token=SECRET authorization: Bearer ALSO_SECRET",
        request_id="req_test",
    )

    assert payload == {
        "type": "error",
        "error": {
            "type": "api_error",
            "message": "failed token=<redacted> authorization: <redacted>",
        },
        "request_id": "req_test",
    }
