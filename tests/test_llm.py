"""Unit tests for LLM structured-output retry and fallback helper."""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from scout.llm import invoke_structured


class _DummySchema(BaseModel):
    answer: str


class _FakeRunnable:
    def __init__(self, outcomes: list[object]) -> None:
        self._outcomes = list(outcomes)
        self.calls = 0

    def invoke(self, prompt: object) -> object:
        idx = self.calls
        self.calls += 1
        outcome = self._outcomes[idx]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class _FakeModel:
    def __init__(self, outcomes: list[object]) -> None:
        self.runnable = _FakeRunnable(outcomes)

    def with_structured_output(self, schema: type[BaseModel]) -> _FakeRunnable:
        return self.runnable


def test_invoke_structured_succeeds_first_try() -> None:
    primary = _FakeModel([_DummySchema(answer="ok")])
    fallback = _FakeModel([_DummySchema(answer="fallback")])

    res = invoke_structured(_DummySchema, "test", primary_model=primary, fallback_model=fallback)
    assert res.answer == "ok"
    assert primary.runnable.calls == 1
    assert fallback.runnable.calls == 0


def test_invoke_structured_retries_primary_then_succeeds() -> None:
    primary = _FakeModel([ValueError("malformed"), _DummySchema(answer="recovered")])
    fallback = _FakeModel([_DummySchema(answer="fallback")])

    res = invoke_structured(_DummySchema, "test", primary_model=primary, fallback_model=fallback, max_retries=1)
    assert res.answer == "recovered"
    assert primary.runnable.calls == 2
    assert fallback.runnable.calls == 0


def test_invoke_structured_falls_back_after_primary_exhausted() -> None:
    primary = _FakeModel([ValueError("fail1"), ValueError("fail2")])
    fallback = _FakeModel([_DummySchema(answer="from_fallback")])

    res = invoke_structured(_DummySchema, "test", primary_model=primary, fallback_model=fallback, max_retries=1)
    assert res.answer == "from_fallback"
    assert primary.runnable.calls == 2
    assert fallback.runnable.calls == 1


def test_invoke_structured_raises_when_both_fail() -> None:
    primary = _FakeModel([ValueError("p1"), ValueError("p2")])
    fallback = _FakeModel([RuntimeError("f1")])

    with pytest.raises(RuntimeError, match="Structured output failed on primary"):
        invoke_structured(_DummySchema, "test", primary_model=primary, fallback_model=fallback, max_retries=1)
