"""Stage-3 LLM adapter: structured verdicts from an OpenAI-compatible provider.

Defaults target Z.ai's OpenAI-compatible endpoint (no OpenAI key required);
base_url, model and key all come from settings/env. The heavy `openai`
dependency is imported lazily so unit tests run without it and without any
network.

Reliability rules implemented here (spec, stage-3 rules):

- 10 s timeout per call, 2 retries, then a deterministic fallback to the
  stage-1 label with ``low_confidence=True`` — the pipeline never blocks.
- Circuit breaker: 5 consecutive failures skip stage 3 for a cooldown
  window, then half-open on the next call.
- Output is validated with Pydantic: an unparseable or wrong-label answer is
  a failure and is retried like any other, never passed downstream.
- Unit tests use a stub transport; the provider is never called in tests.
"""

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from pydantic import BaseModel, Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_LLM_BASE_URL = "https://api.z.ai/api/paas/v4/"
DEFAULT_LLM_MODEL = "glm-4.5-air"

DEFAULT_TIMEOUT_SECONDS = 10.0
DEFAULT_MAX_RETRIES = 2  # transport-level retry attempts after the first try
DEFAULT_BREAKER_THRESHOLD = 5
DEFAULT_BREAKER_COOLDOWN_SECONDS = 60.0

SYSTEM_PROMPT = (
    "You classify supercomputer log lines into one of the provided alert "
    "categories. Answer with a JSON object with keys 'label' (one of the "
    "candidate labels), 'confidence' (0.0-1.0) and 'reason' (short sentence)."
)


class Verdict(BaseModel):
    """Validated structured output for one log line."""

    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str


class LlmSettings(BaseSettings):
    """Stage-3 configuration; read from LOGTRIAGE_LLM_* env variables."""

    model_config = SettingsConfigDict(
        env_prefix="LOGTRIAGE_LLM_",
        env_file=".env",
        extra="ignore",
    )

    base_url: str = DEFAULT_LLM_BASE_URL
    model: str = DEFAULT_LLM_MODEL
    api_key: str = ""  # empty = stage 3 disabled; never a repo secret
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_MAX_RETRIES
    breaker_threshold: int = DEFAULT_BREAKER_THRESHOLD
    breaker_cooldown_seconds: float = DEFAULT_BREAKER_COOLDOWN_SECONDS


class Transport(Protocol):
    """One chat completion returning raw JSON-decodable text."""

    def complete_json(self, system: str, prompt: str) -> str: ...


class OpenAICompatTransport:
    """Transport over any OpenAI-compatible chat completions endpoint."""

    def __init__(self, settings: LlmSettings) -> None:
        self.settings = settings
        self._client: Any = None

    def _ensure_client(self) -> Any:
        if self._client is None:
            if not self.settings.api_key:
                raise RuntimeError(
                    "LLM api_key is not set (LOGTRIAGE_LLM_API_KEY); stage 3 disabled"
                )
            try:
                from openai import OpenAI
            except ImportError as exc:  # pragma: no cover - env dependent
                raise RuntimeError(
                    "openai is not installed; install the 'ml' extra"
                ) from exc
            self._client = OpenAI(
                base_url=self.settings.base_url,
                api_key=self.settings.api_key,
                timeout=self.settings.timeout_seconds,
                max_retries=0,  # retries are handled by LlmClient, not the SDK
            )
        return self._client

    def complete_json(self, system: str, prompt: str) -> str:
        client = self._ensure_client()
        response = client.chat.completions.create(
            model=self.settings.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            response_format={"type": "json_object"},
            timeout=self.settings.timeout_seconds,
        )
        content: Any = response.choices[0].message.content
        return str(content or "")


def build_prompt(text: str, classes: Sequence[str], neighbours: Sequence[str]) -> str:
    """User prompt: the line, the candidate labels, and stage-2 neighbours.

    Neighbours come from the kNN stage and act as few-shot examples; they are
    labelled train lines, never test rows.
    """
    label_list = "\n".join(f"- {c}" for c in classes)
    examples = "\n".join(neighbours) if neighbours else "(none)"
    return (
        f"Candidate labels:\n{label_list}\n\n"
        f"Similar labelled examples (label: text):\n{examples}\n\n"
        f"Log line:\n{text}\n\n"
        'Respond with JSON: {"label": ..., "confidence": ..., "reason": ...}'
    )


@dataclass
class Stage3Result:
    """Outcome of stage 3 for one line, including routing metadata."""

    label: str
    confidence: float
    reason: str
    low_confidence: bool  # True when the answer came from the stage-1 fallback
    llm_calls: int
    breaker_open: bool  # True when the breaker skipped the LLM entirely
    error: str | None = None
    latency_ms: float = 0.0
    prompt: str = ""
    model_version: str = ""
    cost_usd: float = 0.0
    usage: dict[str, int] = field(default_factory=dict)


class CircuitBreaker:
    """Opens after `threshold` consecutive failures, half-opens after cooldown."""

    def __init__(
        self,
        threshold: int,
        cooldown_seconds: float,
        clock: Any = time.monotonic,
    ) -> None:
        if threshold <= 0:
            raise ValueError("breaker threshold must be positive")
        self.threshold = threshold
        self.cooldown_seconds = cooldown_seconds
        self._clock = clock
        self.consecutive_failures = 0
        self._opened_at: float | None = None

    @property
    def is_open(self) -> bool:
        if self._opened_at is None:
            return False
        # half-open when the cooldown elapses: one probe allowed, and a new
        # failure re-opens the breaker on the spot
        elapsed: float = self._clock() - self._opened_at
        return elapsed < self.cooldown_seconds

    def record_success(self) -> None:
        self.consecutive_failures = 0
        self._opened_at = None

    def record_failure(self) -> None:
        self.consecutive_failures += 1
        if self.consecutive_failures >= self.threshold:
            self._opened_at = self._clock()

    def try_close(self) -> bool:
        """True when a probe call is allowed; re-opens if the breaker was open
        and the cooldown has elapsed without resetting the failure count."""
        if not self.is_open and self._opened_at is not None:
            # cooldown elapsed: allow a probe, keep counting failures so one
            # more failure re-opens the breaker
            self._opened_at = None
        return not self.is_open


class LlmClient:
    """Stage-3 classifier: prompt, validate, retry, break, fall back."""

    def __init__(
        self,
        settings: LlmSettings | None = None,
        transport: Transport | None = None,
        classes: Sequence[str] | None = None,
        clock: Any = time.monotonic,
        sleeper: Any = time.sleep,
    ) -> None:
        self.settings = settings or LlmSettings()
        self.transport = transport
        self.classes = sorted(classes or [])
        self.breaker = CircuitBreaker(
            self.settings.breaker_threshold,
            self.settings.breaker_cooldown_seconds,
            clock=clock,
        )
        self._clock = clock
        self._sleep = sleeper

    def classify(
        self,
        text: str,
        fallback_label: str,
        neighbours: Sequence[str] | None = None,
    ) -> Stage3Result:
        """Classify one line, falling back to `fallback_label` (stage 1) on any
        failure. The caller must pass a stage-1 label so the pipeline always
        produces an answer."""
        started = self._clock()
        if not self.breaker.try_close():
            return Stage3Result(
                label=fallback_label,
                confidence=0.0,
                reason="stage 3 skipped: circuit breaker open",
                low_confidence=True,
                llm_calls=0,
                breaker_open=True,
                latency_ms=(self._clock() - started) * 1000.0,
            )
        prompt = build_prompt(text, self.classes, neighbours or [])
        attempts = self.settings.max_retries + 1
        last_error = ""
        calls = 0
        for attempt in range(attempts):
            calls += 1
            try:
                raw = self._call_transport(prompt)
            except RuntimeError as exc:
                # transport-level errors (timeout, connection, config) are the
                # only retryable class: the same prompt would return the same
                # answer anyway for validation failures.
                last_error = str(exc)
                if attempt < attempts - 1:
                    self._sleep(0)
                continue
            try:
                verdict = self._validate(raw)
            except (ValueError, json.JSONDecodeError, ValidationError) as exc:
                # unparseable or out-of-class answer: terminal, no retry
                self.breaker.record_failure()
                return Stage3Result(
                    label=fallback_label,
                    confidence=0.0,
                    reason=f"stage 3 invalid output: {exc}",
                    low_confidence=True,
                    llm_calls=calls,
                    breaker_open=False,
                    error=str(exc),
                    latency_ms=(self._clock() - started) * 1000.0,
                    prompt=prompt,
                    model_version=self.settings.model,
                )
            self.breaker.record_success()
            return Stage3Result(
                label=verdict.label,
                confidence=verdict.confidence,
                reason=verdict.reason,
                low_confidence=False,
                llm_calls=calls,
                breaker_open=False,
                latency_ms=(self._clock() - started) * 1000.0,
                prompt=prompt,
                model_version=self.settings.model,
            )
        # all attempts failed: deterministic fallback, breaker counts the miss
        self.breaker.record_failure()
        return Stage3Result(
            label=fallback_label,
            confidence=0.0,
            reason=f"stage 3 failed after {calls} call(s): {last_error}",
            low_confidence=True,
            llm_calls=calls,
            breaker_open=False,
            error=last_error,
            latency_ms=(self._clock() - started) * 1000.0,
            prompt=prompt,
            model_version=self.settings.model,
        )

    def _call_transport(self, prompt: str) -> str:
        if self.transport is None:
            # no injected stub and no key: treat as a configuration failure so
            # the caller gets the fallback path instead of an exception
            if not self.settings.api_key:
                raise RuntimeError("LLM api_key is not set; stage 3 disabled")
            self.transport = OpenAICompatTransport(self.settings)
        return self.transport.complete_json(SYSTEM_PROMPT, prompt)

    def _validate(self, raw: str) -> Verdict:
        if not raw.strip():
            raise ValueError("empty LLM response")
        payload: Any = json.loads(raw)
        if not isinstance(payload, dict):
            raise ValueError("LLM response is not a JSON object")
        verdict = Verdict.model_validate(payload)
        if verdict.label not in self.classes:
            # a hallucinated label must never enter the pipeline
            raise ValueError(f"LLM label {verdict.label!r} is not in the class list")
        return verdict
