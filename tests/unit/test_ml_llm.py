"""Stage-3 LLM client tests: everything is stubbed, no network, no openai dep."""

import pytest
from pydantic import ValidationError

from ml.llm import (
    DEFAULT_LLM_BASE_URL,
    LlmClient,
    LlmSettings,
    Stage3Result,
    Verdict,
    build_prompt,
)

CLASSES = ["normal", "KER"]


class StubTransport:
    """Scripted transport: pops one response per call; raises when scripted."""

    def __init__(self, responses: list[str] | Exception) -> None:
        self.responses = responses
        self.calls: list[tuple[str, str]] = []

    def complete_json(self, system: str, prompt: str) -> str:
        self.calls.append((system, prompt))
        if isinstance(self.responses, Exception):
            raise self.responses
        if not self.responses:
            raise AssertionError("transport called more times than scripted")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _client(transport: StubTransport, **overrides: object) -> LlmClient:
    defaults: dict[str, object] = {
        "api_key": "test-key",
        "breaker_threshold": 3,
        "breaker_cooldown_seconds": 0.0,
    }
    settings = LlmSettings(**{**defaults, **overrides})  # type: ignore[arg-type]
    return LlmClient(settings=settings, transport=transport, classes=CLASSES)


def _ok(label: str = "KER", confidence: float = 0.9) -> str:
    import json

    return json.dumps({"label": label, "confidence": confidence, "reason": "r"})


def test_verdict_schema_bounds() -> None:
    v = Verdict(label="normal", confidence=0.5, reason="ok")
    assert v.label == "normal"
    with pytest.raises(ValidationError):
        Verdict(label="normal", confidence=1.5, reason="bad")
    with pytest.raises(ValidationError):
        Verdict(label="normal", confidence=-0.1, reason="bad")


def test_classify_success_returns_validated_verdict() -> None:
    transport = StubTransport([_ok("normal", 0.83)])
    client = _client(transport)
    result = client.classify("genctl.nlm generated structure set 4014", "normal")
    assert isinstance(result, Stage3Result)
    assert result.label == "normal"
    assert result.confidence == pytest.approx(0.83)
    assert result.low_confidence is False
    assert result.breaker_open is False
    assert result.llm_calls == 1
    assert result.error is None
    # the prompt carries candidate labels and the line
    system, prompt = transport.calls[0]
    assert "Candidate labels" in prompt
    assert "- normal" in prompt and "- KER" in prompt
    assert "genctl.nlm" in prompt
    assert system.startswith("You classify")


def test_classify_includes_neighbours_as_few_shot() -> None:
    transport = StubTransport([_ok()])
    client = _client(transport)
    client.classify("line", "normal", neighbours=["KER: instruction cache error"])
    assert "instruction cache error" in transport.calls[0][1]


def test_transport_error_then_success_retries_and_succeeds() -> None:
    transport = StubTransport([RuntimeError("timeout"), _ok("KER", 0.7)])
    client = _client(transport)
    result = client.classify("line", "KER")
    assert result.label == "KER"
    assert result.low_confidence is False
    assert result.llm_calls == 2  # one transport retry consumed
    assert result.error is None


def test_invalid_output_is_terminal_not_retried() -> None:
    transport = StubTransport(["not json at all"])
    client = _client(transport)
    result = client.classify("line", "KER")
    assert result.label == "KER"
    assert result.low_confidence is True
    assert result.llm_calls == 1  # no paid retry on the same prompt
    assert result.error is not None


def test_hallucinated_label_is_a_failure_and_falls_back() -> None:
    transport = StubTransport([_ok("totally-new-class")])
    client = _client(transport)
    result = client.classify("line", "normal")
    assert result.label == "normal"  # stage-1 fallback
    assert result.low_confidence is True
    assert result.llm_calls == 1
    assert result.error is not None
    assert "not in the class list" in result.error


def test_transport_error_exhausts_retries_then_falls_back() -> None:
    transport = StubTransport(RuntimeError("connection refused"))
    client = _client(transport)
    result = client.classify("line", "normal")
    assert result.label == "normal"
    assert result.low_confidence is True
    assert result.llm_calls == 3  # 1 + max_retries=2
    assert "connection refused" in (result.error or "")


def test_breaker_opens_after_consecutive_failures_and_skips_calls() -> None:
    transport = StubTransport(RuntimeError("down"))
    client = _client(transport, breaker_threshold=2, breaker_cooldown_seconds=60.0)
    first = client.classify("a", "normal")
    assert first.breaker_open is False and first.llm_calls == 3
    second = client.classify("b", "normal")
    assert second.breaker_open is False and second.llm_calls == 3
    # 2 consecutive failures: breaker open, no transport call at all
    third = client.classify("c", "normal")
    assert third.breaker_open is True
    assert third.llm_calls == 0
    assert third.low_confidence is True
    assert len(transport.calls) == 6  # only the first two classifies hit it


def test_breaker_half_opens_after_cooldown_and_reopens_on_failure() -> None:
    now = [0.0]
    clock = lambda: now[0]  # noqa: E731
    transport = StubTransport(RuntimeError("down"))
    client = _client(transport, breaker_threshold=1, breaker_cooldown_seconds=10.0)
    client.breaker._clock = clock  # type: ignore[attr-defined]
    first = client.classify("a", "normal")
    assert first.breaker_open is False and first.llm_calls == 3
    assert client.breaker.is_open  # 1 failure >= threshold 1
    now[0] = 11.0  # cooldown elapsed
    probe = client.classify("b", "normal")
    # probe was attempted and failed again: breaker re-opens
    assert probe.breaker_open is False and probe.llm_calls == 3
    assert client.breaker.is_open
    skipped = client.classify("c", "normal")
    assert skipped.breaker_open is True and skipped.llm_calls == 0


def test_breaker_closes_after_success() -> None:
    now = [0.0]
    clock = lambda: now[0]  # noqa: E731
    transport = StubTransport(RuntimeError("x"))
    client = _client(transport, breaker_threshold=1, breaker_cooldown_seconds=30.0)
    client.breaker._clock = clock  # type: ignore[attr-defined]
    bad = client.classify("a", "normal")
    assert bad.low_confidence is True
    assert client.breaker.is_open  # threshold=1: open after the failed classify
    now[0] = 31.0  # cooldown elapsed; probe allowed
    transport.responses = [_ok()]  # type: ignore[assignment]
    good = client.classify("b", "normal")
    assert good.low_confidence is False
    assert client.breaker.is_open is False
    assert client.breaker.consecutive_failures == 0


def test_missing_api_key_falls_back_without_crash() -> None:
    settings = LlmSettings(api_key="", breaker_threshold=3)
    client = LlmClient(settings=settings, transport=None, classes=CLASSES)
    result = client.classify("line", "KER")
    assert result.label == "KER"
    assert result.low_confidence is True
    assert "api_key" in (result.error or "")


def test_settings_defaults_are_openai_compatible_non_openai_provider() -> None:
    settings = LlmSettings()
    assert settings.base_url == DEFAULT_LLM_BASE_URL
    assert settings.timeout_seconds == 10.0
    assert settings.max_retries == 2


def test_build_prompt_without_neighbours() -> None:
    prompt = build_prompt("some line", ["a", "b"], [])
    assert "(none)" in prompt and "some line" in prompt
