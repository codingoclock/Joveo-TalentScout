"""Streamlit AppTest suite covering clear, ambiguous+resume, vague, plan approval, downloads, API error, and run limit."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")

from scout.schemas import (
    BatchExtractionResult,
    ClarityCheck,
    HiringRequest,
    Posting,
    PostingExtraction,
    SearchPlan,
)


def _mock_pipeline(monkeypatch: pytest.MonkeyPatch, *, ambiguous_rounds: int = 0, api_fail: bool = False) -> None:
    clarity_calls = 0

    def fake_invoke_structured(schema: type, prompt: Any, **kwargs: Any) -> Any:
        nonlocal clarity_calls
        if schema is HiringRequest:
            if "Clarification answers" in str(prompt):
                return HiringRequest(
                    raw_request="Engineer, Texas",
                    role="Software Engineer",
                    location="Austin, TX",
                    country_code="us",
                    currency="USD",
                )
            return HiringRequest(
                raw_request="Data Analyst, Bangalore",
                role="Data Analyst",
                location="Bangalore",
                country_code="in",
                currency="INR",
            )
        if schema is ClarityCheck:
            clarity_calls += 1
            if clarity_calls <= ambiguous_rounds:
                return ClarityCheck(
                    is_ambiguous=True,
                    reason="Broad role.",
                    questions=["Which engineering discipline?"],
                )
            return ClarityCheck(is_ambiguous=False, reason="Clear", questions=[])
        if schema is SearchPlan:
            return SearchPlan(title_variants=["Data Analyst"], location="Bangalore", country_code="in")
        if schema is BatchExtractionResult:
            return BatchExtractionResult(
                extractions=[PostingExtraction(posting_id="1", is_relevant=True, skills=["SQL"])]
            )
        raise AssertionError(f"Unexpected schema: {schema}")

    def fake_fetch(**kw: Any) -> dict:
        if api_fail:
            return {"postings": [], "total_count": None, "error": "Adzuna API HTTP 500"}
        return {
            "postings": [
                Posting(
                    id="1",
                    title="Data Analyst",
                    company="Oracle Corporation",
                    location="Bangalore",
                    created="2026-12-10T00:00:00Z",
                    description="SQL Python",
                )
            ],
            "total_count": 10,
            "error": None,
        }

    monkeypatch.setattr("scout.nodes.invoke_structured", fake_invoke_structured)
    monkeypatch.setattr("scout.brief.invoke_structured", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("template")))
    monkeypatch.setattr("scout.nodes.get_chat_model", lambda *a, **kw: MagicMock(side_effect=RuntimeError("direct")))
    monkeypatch.setattr("scout.tools.adzuna.fetch_adzuna_page", fake_fetch)


def _click_button(at: AppTest, label_substr: str) -> AppTest:
    for btn in at.button:
        if label_substr in btn.label:
            return btn.click().run()
    raise AssertionError(f"Button '{label_substr}' not found in {[b.label for b in at.button]}")


def test_app_clear_request_and_downloads(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_pipeline(monkeypatch, ambiguous_rounds=0)
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    at.text_input[0].input("Data Analyst, Bangalore").run()
    _click_button(at, "Run Scout")
    assert not at.exception
    assert any("Talent Market Brief" in m.value for m in at.markdown)
    # Download buttons exist in DOM
    assert len(at.get("download_button")) == 2


def test_app_ambiguous_request_resumes_same_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_pipeline(monkeypatch, ambiguous_rounds=1)
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    at.text_input[0].input("Engineer, Texas").run()
    _click_button(at, "Run Scout")
    assert any("Clarification Needed" in w.value for w in at.warning)
    tid_before = at.session_state["thread_id"]

    # Fill answer in clarification form and submit
    at.text_input[1].input("Software").run()
    _click_button(at, "Submit Answers")
    assert at.session_state["thread_id"] == tid_before
    assert any("Talent Market Brief" in m.value for m in at.markdown)


def test_app_vague_answer_completes(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_pipeline(monkeypatch, ambiguous_rounds=5)
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    at.text_input[0].input("Engineer").run()
    _click_button(at, "Run Scout")
    assert any("Clarification Needed" in w.value for w in at.warning)
    at.text_input[1].input("anything").run()
    _click_button(at, "Submit Answers")
    assert any("Clarification Needed" in w.value for w in at.warning)
    at.text_input[1].input("not sure").run()
    _click_button(at, "Submit Answers")
    assert any("Talent Market Brief" in m.value for m in at.markdown)


def test_app_plan_approval_on(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_pipeline(monkeypatch, ambiguous_rounds=0)
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    at.checkbox[0].check().run()  # enable_plan_approval
    at.text_input[0].input("Data Analyst, Bangalore").run()
    _click_button(at, "Run Scout")
    assert any("approve or edit the Search Plan" in i.value for i in at.info)
    _click_button(at, "Approve & Continue")
    assert any("Talent Market Brief" in m.value for m in at.markdown)


def test_app_api_failure_and_run_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_pipeline(monkeypatch, ambiguous_rounds=0, api_fail=True)
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    for i in range(5):
        at.text_input[0].input(f"Role {i}, Bangalore").run()
        _click_button(at, "Run Scout")
        assert any("Provisional:" in m.value for m in at.markdown)

    # 6th run hits per-session limit
    at.text_input[0].input("Role 6, Bangalore").run()
    _click_button(at, "Run Scout")
    assert any("Per-session limit reached" in e.value for e in at.error)
