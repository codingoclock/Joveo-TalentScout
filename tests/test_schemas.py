"""Unit tests for Pydantic schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from scout.schemas import (
    ClarityCheck,
    HiringRequest,
    Insight,
    MarketBrief,
    Outlook,
    Posting,
    PostingExtraction,
    Recommendations,
    RunNotes,
    SalaryBand,
    SearchPlan,
)


def test_clarity_check_valid_clear() -> None:
    check = ClarityCheck(is_ambiguous=False, reason="Role and city are clear.", questions=[])
    assert check.is_ambiguous is False
    assert check.questions == []


def test_clarity_check_valid_ambiguous() -> None:
    check = ClarityCheck(
        is_ambiguous=True,
        reason="Role and location are broad.",
        questions=["Which engineering discipline?", "Which city in Texas?"],
    )
    assert len(check.questions) == 2


def test_clarity_check_rejects_ambiguous_without_questions() -> None:
    with pytest.raises(ValidationError):
        ClarityCheck(is_ambiguous=True, reason="Ambiguous", questions=[])


def test_clarity_check_rejects_clear_with_questions() -> None:
    with pytest.raises(ValidationError):
        ClarityCheck(is_ambiguous=False, reason="Clear", questions=["Extra?"])


def test_clarity_check_rejects_more_than_three_questions() -> None:
    with pytest.raises(ValidationError):
        ClarityCheck(
            is_ambiguous=True,
            reason="Too many",
            questions=["Q1?", "Q2?", "Q3?", "Q4?"],
        )


def test_market_brief_roundtrip() -> None:
    req = HiringRequest(raw_request="Data Analyst, Bangalore", role="Data Analyst", location="Bangalore", country_code="in", currency="INR")
    plan = SearchPlan(title_variants=["Data Analyst"], location="Bangalore", country_code="in")
    posting = Posting(id="123", title="Data Analyst", company="Acme", salary_min=800000, salary_max=1200000, salary_is_predicted=False)
    extraction = PostingExtraction(posting_id="123", is_relevant=True, skills=["SQL", "Python"])
    band = SalaryBand(currency="INR", period="annual", median=1000000, disclosed_count=1, disclosed_share=1.0)
    brief = MarketBrief(
        request=req,
        summary="Strong demand for Data Analysts in Bangalore.",
        insights=[Insight(dimension="demand", finding="1 posting", confidence="Low", posting_count=1, posting_ids=["123"])],
        recommendations=Recommendations(job_title="Data Analyst", salary_band=band, top_skills=["SQL", "Python"]),
        outlook=Outlook(rating="Competitive", reason="Steady demand."),
        run_notes=RunNotes(postings_fetched=1, postings_analysed=1),
    )
    assert plan.target_postings == 100
    assert posting.salary_is_predicted is False
    assert extraction.skills == ["SQL", "Python"]
    assert brief.outlook.rating == "Competitive"
