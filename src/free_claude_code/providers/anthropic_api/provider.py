"""Anthropic Messages API used directly as an upstream provider."""

import asyncio
import sys
from collections.abc import AsyncIterator
from typing import Any

import httpx

from free_claude_code.application.errors import InvalidRequestError
from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.config.constants import ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.openai_responses import (
    OpenAIResponsesRequest,
    ResponsesConversionError,
    build_anthropic_provider_request,
)
from free_claude_code.core.reasoning import DEFAULT_REASONING_POLICY, ReasoningPolicy
from free_claude_code.core.trace import trace_event
from free_claude_code.providers.admission import (
    ProviderAdmissionController,
    ProviderExecution,
    ProviderOperationKind,
)
from free_claude_code.providers.base import BaseProvider, ProviderConfig
from free_claude_code.providers.failure_policy import (
    classify_provider_failure,
    is_retryable_stream_error,
)
from free_claude_code.providers.http import ProviderAttemptScope, maybe_await_aclose
from free_claude_code.providers.stream_recovery import (
    RecoveryController,
    RecoveryFailureAction,
    TruncatedProviderStreamError,
)

from .errors import (
    anthropic_failure_override,
    anthropic_response_error,
    anthropic_stream_failure_from_event,
)
from .native import build_native_messages_body
from .presentation import (
    AnthropicExecutionOutcome,
    AnthropicPresenterFactory,
    MessagesResponsesPresenter,
    NativeMessagesPresenter,
)
from .sse import iter_anthropic_sse

_ANTHROPIC_VERSION = "2023-06-01"


class AnthropicProvider(BaseProvider):
    """Route requests directly to the real Anthropic Messages API."""

    def __init__(
        self,
        config: ProviderConfig,
        *,
        admission: ProviderAdmissionController,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(config)
        self._admission = admission
        self._headers = {
            "x-api-key": config.api_key or "",
            "anthropic-version": _ANTHROPIC_VERSION,
        }
        self._client = client or httpx.AsyncClient(
            base_url=f"{config.base_url.rstrip('/')}/",
            proxy=config.proxy,
            timeout=httpx.Timeout(
                config.http_read_timeout,
                connect=config.http_connect_timeout,
                write=config.http_write_timeout,
            ),
        )
        self._owns_client = client is None

    def preflight_messages(
        self,
        request: MessagesRequest,
        *,
        reasoning: ReasoningPolicy = DEFAULT_REASONING_POLICY,
    ) -> None:
        """Validate a Messages request before opening its native SSE stream."""
        build_native_messages_body(request, model=request.model, reasoning=reasoning)

    def preflight_responses(
        self,
        request: OpenAIResponsesRequest,
        *,
        reasoning: ReasoningPolicy = DEFAULT_REASONING_POLICY,
    ) -> None:
        """Validate a Responses request before converting it to Anthropic Messages."""
        self._build_responses_body(request, reasoning=reasoning)

    async def cleanup(self) -> None:
        """Close only provider-owned transport resources."""
        if self._owns_client:
            await self._client.aclose()

    async def list_model_infos(self) -> frozenset[ProviderModelInfo]:
        """Discover the models visible to the configured Anthropic API key."""
        return _model_infos(await self._list_models_payload())

    async def _list_models_payload(self) -> Any:
        """Fetch one Anthropic model catalog page with the GET admitted once."""
        execution = self._admission.start_execution()
        while execution.can_attempt:
            scope: ProviderAttemptScope | None = None
            try:
                attempt = await execution.open_attempt(
                    ProviderOperationKind.MODEL_DISCOVERY
                )
                scope = ProviderAttemptScope(
                    attempt, provider_name="Anthropic", request_id=execution.request_id
                )
                response = scope.retain(
                    await self._client.get(
                        "v1/models",
                        params={"limit": 1000},
                        headers=self._headers,
                    )
                )
                if not response.is_success:
                    raise await anthropic_response_error(response)
                payload = response.json()
                await scope.attempt.accept()
                execution.succeed()
                return payload
            except asyncio.CancelledError:
                execution.abandon()
                raise
            except Exception as error:
                if scope is not None and not scope.attempt.accepted:
                    decision = await scope.attempt.fail(
                        error, provider_failure_override=anthropic_failure_override
                    )
                    if decision.retry_allowed:
                        continue
                execution.fail(error)
                raise
            finally:
                if scope is not None:
                    await scope.aclose(active_error=sys.exception())

        if execution.last_failure is not None:
            raise execution.last_failure
        execution.abandon()
        raise RuntimeError("Anthropic model discovery ended without an attempt outcome")

    def stream_messages(
        self,
        request: MessagesRequest,
        input_tokens: int = 0,
        *,
        request_id: str | None = None,
        response_model: str | None = None,
        reasoning: ReasoningPolicy = DEFAULT_REASONING_POLICY,
    ) -> AsyncIterator[str]:
        """Relay the upstream Anthropic Messages stream as native Messages SSE."""
        del input_tokens
        body = build_native_messages_body(
            request, model=request.model, reasoning=reasoning
        )
        public_model = response_model or request.model
        return self._run_stream(
            body,
            request_id=request_id,
            response_model=public_model,
            presenter_factory=lambda: NativeMessagesPresenter(
                public_model=public_model
            ),
        )

    def stream_responses(
        self,
        request: OpenAIResponsesRequest,
        input_tokens: int = 0,
        *,
        request_id: str | None = None,
        response_model: str | None = None,
        reasoning: ReasoningPolicy = DEFAULT_REASONING_POLICY,
    ) -> AsyncIterator[str]:
        """Stream Anthropic Messages output translated into OpenAI Responses SSE."""
        body = self._build_responses_body(request, reasoning=reasoning)
        public_model = response_model or request.model
        return self._run_stream(
            body,
            request_id=request_id,
            response_model=public_model,
            presenter_factory=lambda: MessagesResponsesPresenter(
                request,
                input_tokens=input_tokens,
                response_model=public_model,
            ),
        )

    @staticmethod
    def _build_responses_body(
        request: OpenAIResponsesRequest,
        *,
        reasoning: ReasoningPolicy,
    ) -> dict[str, object]:
        try:
            body = build_anthropic_provider_request(request, reasoning=reasoning)
        except ResponsesConversionError as exc:
            raise InvalidRequestError(str(exc)) from exc
        body["model"] = request.model
        body["stream"] = True
        body.setdefault("max_tokens", ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS)
        return body

    async def _run_stream(
        self,
        body: dict[str, object],
        *,
        request_id: str | None,
        response_model: str,
        presenter_factory: AnthropicPresenterFactory,
    ) -> AsyncIterator[str]:
        execution = self._admission.start_execution(request_id=request_id)
        outcome = AnthropicExecutionOutcome()
        provider_stream = self._run_stream_execution(
            body,
            request_id=request_id,
            response_model=response_model,
            presenter_factory=presenter_factory,
            execution=execution,
            outcome=outcome,
        )
        try:
            async for event in provider_stream:
                yield event
        except asyncio.CancelledError:
            raise
        except Exception as error:
            execution.fail(error)
            raise
        else:
            if outcome.failure is None:
                execution.succeed()
            else:
                execution.fail(outcome.failure)
        finally:
            await maybe_await_aclose(provider_stream)
            execution.abandon()

    async def _run_stream_execution(
        self,
        body: dict[str, object],
        *,
        request_id: str | None,
        response_model: str,
        presenter_factory: AnthropicPresenterFactory,
        execution: ProviderExecution,
        outcome: AnthropicExecutionOutcome,
    ) -> AsyncIterator[str]:
        """Run one Anthropic execution while retaining Messages transport ownership."""
        recovery = RecoveryController()
        trace_event(
            stage="provider",
            event="provider.request.sent",
            source="provider",
            provider="anthropic",
            request_id=request_id,
            execution_id=execution.execution_id,
            gateway_model=response_model,
            downstream_model=body.get("model"),
        )

        while execution.can_attempt:
            presenter = presenter_factory()
            start_events = tuple(presenter.start())
            presenter_started = False

            scope: ProviderAttemptScope | None = None
            stream_opened = False
            try:
                attempt = await execution.open_attempt(ProviderOperationKind.GENERATION)
                scope = ProviderAttemptScope(
                    attempt, provider_name="Anthropic", request_id=request_id
                )
                response = scope.retain(
                    await self._client.send(
                        self._client.build_request(
                            "POST",
                            "v1/messages",
                            json=body,
                            headers={**self._headers, "Accept": "text/event-stream"},
                        ),
                        stream=True,
                    )
                )
                if not response.is_success:
                    raise await anthropic_response_error(response)
                content_type = response.headers.get("content-type")
                if content_type and "text/event-stream" not in content_type.lower():
                    raise await anthropic_response_error(response)
                stream_opened = True

                async for event_type, payload in iter_anthropic_sse(response):
                    if not scope.attempt.accepted:
                        await scope.attempt.accept()
                    if not presenter_started:
                        presenter_started = True
                        for event in start_events:
                            for held in recovery.push(event):
                                yield held
                    if event_type == "error":
                        raise anthropic_stream_failure_from_event(payload)
                    for event in presenter.feed(event_type, payload):
                        for held in recovery.push(event):
                            yield held
                if not presenter.completed:
                    raise TruncatedProviderStreamError(
                        "Anthropic Messages stream ended without a terminal event."
                    )
                for event in recovery.flush():
                    yield event
                trace_event(
                    stage="provider",
                    event="provider.response.completed",
                    source="provider",
                    provider="anthropic",
                    request_id=request_id,
                )
                return
            except asyncio.CancelledError, GeneratorExit:
                raise
            except Exception as raw_error:
                error = anthropic_failure_override(raw_error) or raw_error
                attempt_failure = None
                if scope is not None and not scope.attempt.accepted:
                    attempt_failure = await scope.attempt.fail(
                        raw_error, provider_failure_override=anthropic_failure_override
                    )
                if attempt_failure is not None and attempt_failure.retry_allowed:
                    recovery.discard()
                    trace_event(
                        stage="provider",
                        event="provider.recovery.early_retry",
                        source="provider",
                        provider="anthropic",
                        request_id=request_id,
                        attempts_started=execution.attempts_started,
                        max_attempts=execution.max_attempts,
                    )
                    continue
                retryable = (
                    attempt_failure.retryable
                    if attempt_failure is not None
                    else is_retryable_stream_error(error)
                )
                decision = recovery.advance_failure(
                    retryable=retryable,
                    stream_opened=stream_opened,
                    generated_output=recovery.committed,
                    complete_tool_salvageable=False,
                    attempts_remaining=execution.attempts_remaining,
                )
                if decision.action is RecoveryFailureAction.EARLY_RETRY:
                    recovery.discard()
                    trace_event(
                        stage="provider",
                        event="provider.recovery.early_retry",
                        source="provider",
                        provider="anthropic",
                        request_id=request_id,
                        attempts_started=execution.attempts_started,
                        max_attempts=execution.max_attempts,
                    )
                    continue

                failure = classify_provider_failure(
                    raw_error,
                    provider_name="Anthropic",
                    read_timeout_s=self._config.http_read_timeout,
                    request_id=request_id,
                    provider_failure_override=anthropic_failure_override,
                )
                self._log_stream_transport_error(
                    "ANTHROPIC",
                    f" request_id={request_id}" if request_id else "",
                    raw_error,
                    request_id=request_id,
                )
                if not decision.committed:
                    recovery.discard()
                    raise failure from raw_error
                for event in presenter.terminal_failure(raw_error, failure):
                    yield event
                if presenter.terminal_failure_completes_wire:
                    outcome.failure = failure
                    return
                raise failure from raw_error
            finally:
                if scope is not None:
                    await scope.aclose(active_error=sys.exception())

        if execution.last_failure is not None:
            raise execution.last_failure
        raise RuntimeError("Anthropic execution ended without a terminal result.")


def _model_infos(payload: Any) -> frozenset[ProviderModelInfo]:
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise ValueError("Anthropic model-list response is missing the data array.")
    infos: set[ProviderModelInfo] = set()
    for model in payload["data"]:
        if not isinstance(model, dict):
            continue
        model_id = model.get("id")
        if isinstance(model_id, str) and model_id.strip():
            infos.add(ProviderModelInfo(model_id=model_id))
    if not infos:
        raise ValueError("Anthropic did not advertise any visible models.")
    return frozenset(infos)
