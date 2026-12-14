"""Unit tests for pure-Python analytics, confidence, outlook, and brief grounding."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from scout.analytics import (
    canonicalize_skill,
    compute_market_stats,
    compute_outlook,
    normalize_employer_name,
    score_confidence,
)
from scout.brief import _BriefNarrative, build_market_brief, find_invented_numbers, render_brief_markdown
from scout.schemas import HiringRequest, Posting, PostingExtraction, RunNotes

NOW = datetime(2026, 12, 13, 12, 0, 0, tzinfo=timezone.utc)


def _posting(
    pid: str,
    *,
    company: str = "Acme",
    days_ago: int = 3,
    smin: float | None = None,
    smax: float | None = None,
    predicted: bool = False,
    currency: str = "USD",
    desc: str = "SQL Python",
) -> Posting:
    created = (NOW - timedelta(days=days_ago)).isoformat()
    return Posting(
        id=pid,
        title="Data Analyst",
        company=company,
        location="Austin",
        created=created,
        description=desc,
        salary_min=smin,
        salary_max=smax,
        salary_is_predicted=predicted,
        currency=currency,
    )


def test_hourly_annual_mix_and_predicted_excluded() -> None:
    postings = [
        _posting("1", smin=50.0, smax=60.0, desc="50-60 per hour"),       # 55 * 2080 = 114,400
        _posting("2", smin=100_000.0, smax=120_000.0),                     # 110,000
        _posting("3", smin=90_000.0, smax=110_000.0),                      # 100,000
        _posting("4", smin=95_000.0, smax=105_000.0),                      # 100,000
        _posting("5", smin=120_000.0, smax=140_000.0),                     # 130,000
        _posting("6", smin=150_000.0, smax=180_000.0, predicted=True),     # excluded!
    ]
    exts = [PostingExtraction(posting_id=p.id, is_relevant=True, skills=["SQL"]) for p in postings]
    stats, _ = compute_market_stats(
        raw_postings=postings,
        relevant_postings=postings,
        extractions=exts,
        total_count=6,
        target_currency="USD",
        now=NOW,
    )
    assert stats.salary_disclosed_count == 5
    assert stats.salary_band is not None
    assert stats.salary_band.median == 110_000.0
    assert stats.salary_band.disclosed_share == round(5 / 6, 4)


def test_no_salaries_and_predicted_only_returns_null_band() -> None:
    postings = [
        _posting("1", smin=None, smax=None),
        _posting("2", smin=80_000.0, smax=90_000.0, predicted=True),
    ]
    exts = [PostingExtraction(posting_id=p.id, is_relevant=True) for p in postings]
    stats, _ = compute_market_stats(
        raw_postings=postings,
        relevant_postings=postings,
        extractions=exts,
        total_count=2,
        target_currency="USD",
        now=NOW,
    )
    assert stats.salary_disclosed_count == 0
    assert stats.salary_band is None
    assert "Fewer than 5" in stats.salary_band_reason


def test_implausible_salary_values_excluded_and_logged() -> None:
    postings = [
        _posting("1", smin=5.0, smax=5.0),               # 5/hr * 2080 = 10,400 < 20,000 USD bound
        _posting("2", smin=99_000_000.0, smax=99_000_000.0),  # way above 600,000 USD bound
        _posting("3", smin=100_000.0, smax=100_000.0),
    ]
    exts = [PostingExtraction(posting_id=p.id, is_relevant=True) for p in postings]
    stats, notes = compute_market_stats(
        raw_postings=postings,
        relevant_postings=postings,
        extractions=exts,
        total_count=3,
        target_currency="USD",
        now=NOW,
    )
    assert stats.salary_disclosed_count == 1
    assert any("Excluded 2 ambiguous/implausible" in n for n in notes)


def test_postgres_alias_and_counted_once_per_posting() -> None:
    assert canonicalize_skill("postgres") == "PostgreSQL"
    assert canonicalize_skill("PostgreSQL") == "PostgreSQL"
    postings = [_posting("1"), _posting("2")]
    exts = [
        PostingExtraction(posting_id="1", is_relevant=True, skills=["postgres", "PostgreSQL", "SQL"]),
        PostingExtraction(posting_id="2", is_relevant=True, skills=["Postgres"]),
    ]
    stats, _ = compute_market_stats(
        raw_postings=postings,
        relevant_postings=postings,
        extractions=exts,
        total_count=2,
        target_currency="USD",
        now=NOW,
    )
    pg = next(s for s in stats.top_skills if s.skill == "PostgreSQL")
    assert pg.count == 2
    assert pg.posting_ids == ["1", "2"]


def test_250_postings_and_zero_postings() -> None:
    postings_250 = [_posting(f"id-{i}", company=f"Emp-{i % 25}", smin=100_000, smax=120_000) for i in range(250)]
    exts_250 = [PostingExtraction(posting_id=f"id-{i}", is_relevant=True, skills=["SQL"]) for i in range(250)]
    stats_250, _ = compute_market_stats(
        raw_postings=postings_250,
        relevant_postings=postings_250,
        extractions=exts_250,
        total_count=500,
        target_currency="USD",
        now=NOW,
    )
    assert stats_250.relevant_count == 250
    assert stats_250.confidence_by_dimension["demand"] == "High"
    assert stats_250.confidence_by_dimension["skills"] == "Medium"  # capped at Medium!

    stats_0, _ = compute_market_stats(
        raw_postings=[],
        relevant_postings=[],
        extractions=[],
        total_count=0,
        target_currency="USD",
        now=NOW,
    )
    assert stats_0.relevant_count == 0
    assert stats_0.salary_band is None
    assert stats_0.confidence_by_dimension["demand"] == "Low"


def test_confidence_boundaries() -> None:
    assert score_confidence(9, True) == "Low"
    assert score_confidence(10, False) == "Medium"
    assert score_confidence(29, True) == "Medium"
    assert score_confidence(30, False) == "Medium"
    assert score_confidence(30, True) == "High"
    assert score_confidence(50, True, cap="Medium") == "Medium"


def test_outlook_labels_and_thin_evidence() -> None:
    hard = compute_outlook(estimated_market=800, recency_share_14d=0.60, distinct_employers=30, relevant_count=50)
    assert hard.rating == "Hard to fill"

    comp = compute_outlook(estimated_market=200, recency_share_14d=0.20, distinct_employers=10, relevant_count=40)
    assert comp.rating == "Competitive"

    fav = compute_outlook(estimated_market=50, recency_share_14d=0.20, distinct_employers=5, relevant_count=8)
    assert fav.rating == "Hard to fill"
    assert fav.reason.startswith("Provisional:")
    assert "insufficient" in fav.reason.lower()

    api_err = compute_outlook(
        estimated_market=0,
        recency_share_14d=0.0,
        distinct_employers=0,
        relevant_count=0,
        had_api_error=True,
    )
    assert api_err.rating == "Hard to fill"
    assert api_err.reason.startswith("Provisional:")
    assert "API error" in api_err.reason


def test_skill_insight_uses_skill_count_and_excludes_vague_terms(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("scout.brief.invoke_structured", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("mocked")))
    assert canonicalize_skill("Artificial Intelligence") == "AI"
    assert canonicalize_skill("Data Analytics", target_role="Data Analyst") == ""
    assert canonicalize_skill("FinTech") == ""

    postings = [_posting(str(i), smin=100_000, smax=100_000) for i in range(12)]
    exts = [
        PostingExtraction(
            posting_id=str(i),
            is_relevant=True,
            skills=(["SQL", "FinTech", "Data Analytics"] if i < 4 else []),
        )
        for i in range(12)
    ]
    stats, notes = compute_market_stats(
        raw_postings=postings,
        relevant_postings=postings,
        extractions=exts,
        total_count=12,
        target_currency="USD",
        target_role="Data Analyst",
        now=NOW,
    )
    assert [s.skill for s in stats.top_skills] == ["SQL"]
    assert stats.confidence_by_dimension["skills"] == "Low"  # n=4 < 10!

    req = HiringRequest(raw_request="Data Analyst, Austin", role="Data Analyst", location="Austin", country_code="us")
    brief, _ = build_market_brief(
        req=req,
        stats=stats,
        run_notes=RunNotes(postings_fetched=12, postings_analysed=12),
        assumptions=notes,
    )
    skill_ins = next(i for i in brief.insights if i.dimension == "skills")
    assert skill_ins.posting_count == 4
    assert skill_ins.posting_ids == ["0", "1", "2", "3"]
    assert skill_ins.confidence == "Low"


def test_invented_number_rejected_and_falls_back_to_template(monkeypatch: pytest.MonkeyPatch) -> None:
    postings = [_posting(str(i), smin=100_000, smax=100_000) for i in range(6)]
    exts = [PostingExtraction(posting_id=str(i), is_relevant=True, skills=["SQL"]) for i in range(6)]
    stats, notes = compute_market_stats(
        raw_postings=postings,
        relevant_postings=postings,
        extractions=exts,
        total_count=6,
        target_currency="USD",
        now=NOW,
    )
    assert find_invented_numbers("There are 9999 open jobs", stats) == ["9999"]
    assert find_invented_numbers("There are 6 relevant postings", stats) == []

    calls = 0

    def fake_invoke(schema: type, prompt: Any, **kwargs: Any) -> _BriefNarrative:
        nonlocal calls
        calls += 1
        return _BriefNarrative(
            summary="There are 88888 openings paying 777777.",
            demand_insight="Demand is 999% higher.",
            compensation_insight="Pay is 123456.",
            skills_insight="SQL is required in 42% of roles.",
            suggested_job_title="Data Analyst",
            outlook_reason="Market is active.",
        )

    monkeypatch.setattr("scout.brief.invoke_structured", fake_invoke)
    req = HiringRequest(raw_request="Data Analyst, Austin", role="Data Analyst", location="Austin", country_code="us")
    brief, updated_assumptions = build_market_brief(
        req=req,
        stats=stats,
        run_notes=RunNotes(postings_fetched=6, postings_analysed=6),
        assumptions=notes,
    )
    assert calls == 2  # initial + 1 retry, then template fallback
    assert any("invented ungrounded numbers" in a for a in updated_assumptions)
    md = render_brief_markdown(brief, stats=stats)
    assert "Adzuna Jobs API" in md
    assert "https://www.adzuna.com/" in md


def test_primary_query_market_estimate_and_na_when_zero() -> None:
    # Primary query returned 2 postings (1 relevant = 50%) with total_count=200 -> estimate 100
    # Secondary variant returned 2 postings (both relevant) -> must NOT inflate estimate!
    p1 = _posting("1")
    p2 = _posting("2")
    p3 = _posting("3")
    p4 = _posting("4")
    relevant = [p1, p3, p4]
    exts = [
        PostingExtraction(posting_id="1", is_relevant=True),
        PostingExtraction(posting_id="2", is_relevant=False),
        PostingExtraction(posting_id="3", is_relevant=True),
        PostingExtraction(posting_id="4", is_relevant=True),
    ]
    stats, _ = compute_market_stats(
        raw_postings=[p1, p2, p3, p4],
        relevant_postings=relevant,
        extractions=exts,
        total_count=200,
        primary_total_count=200,
        primary_posting_ids=["1", "2"],
        primary_title="Data Analyst",
        target_currency="USD",
        now=NOW,
    )
    assert stats.estimated_relevant_market == 100

    # Zero primary results -> None (renders N/A, never ~0)
    stats_na, _ = compute_market_stats(
        raw_postings=[p3],
        relevant_postings=[p3],
        extractions=[PostingExtraction(posting_id="3", is_relevant=True)],
        total_count=0,
        primary_total_count=0,
        primary_posting_ids=[],
        primary_title="Rust Embedded",
        broaden_count=2,
        target_currency="INR",
        now=NOW,
    )
    assert stats_na.estimated_relevant_market is None
    assert "N/A" in stats_na.market_estimate_note


def test_employer_normalization_strips_suffixes_and_merges_variants() -> None:
    assert normalize_employer_name("Oracle Corporation") == "Oracle"
    assert normalize_employer_name("Oracle") == "Oracle"
    assert normalize_employer_name("Acme Analytics, Inc.") == "Acme Analytics"
    assert normalize_employer_name("TechSoft Pvt. Ltd.") == "TechSoft"

    postings = [
        _posting("1", company="Oracle Corporation"),
        _posting("2", company="Oracle"),
        _posting("3", company="Acme, Inc."),
        _posting("4", company="Acme"),
    ]
    exts = [PostingExtraction(posting_id=p.id, is_relevant=True) for p in postings]
    stats, _ = compute_market_stats(
        raw_postings=postings,
        relevant_postings=postings,
        extractions=exts,
        total_count=4,
        target_currency="USD",
        now=NOW,
    )
    assert stats.distinct_employers == 2
    assert stats.top_employers[0].name == "Oracle"
    assert stats.top_employers[0].count == 2


def test_client_formatting_percentages_currency_and_top5_skills(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("scout.brief.invoke_structured", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("template")))
    postings = [_posting(str(i), smin=100_000, smax=120_000) for i in range(6)]
    skills_list = ["SQL", "Python", "Excel", "Power BI", "Tableau", "Snowflake", "dbt"]
    exts = [PostingExtraction(posting_id=str(i), is_relevant=True, skills=skills_list) for i in range(6)]
    stats, notes = compute_market_stats(
        raw_postings=postings,
        relevant_postings=postings,
        extractions=exts,
        total_count=6,
        target_currency="USD",
        now=NOW,
    )
    req = HiringRequest(raw_request="Data Analyst, Austin", role="Data Analyst", location="Austin", country_code="us")
    brief, _ = build_market_brief(
        req=req,
        stats=stats,
        run_notes=RunNotes(postings_fetched=6, postings_analysed=6),
        assumptions=notes,
    )
    skills_ins = next(i for i in brief.insights if i.dimension == "skills")
    assert skills_ins.finding.count("%") == 5
    assert "Tableau" not in skills_ins.finding
    assert "dbt" not in skills_ins.finding
    assert "100.0%" in skills_ins.finding
    md = render_brief_markdown(brief, stats=stats)
    assert "Median 110,000" in md
    assert "110,000.0" not in md


def test_market_estimate_never_below_relevant_count_and_broadened_never_favourable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("scout.brief.invoke_structured", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("template")))
    postings = [_posting(str(i), company=f"Emp-{i % 10}") for i in range(34)]
    exts = [PostingExtraction(posting_id=str(i), is_relevant=True) for i in range(34)]
    stats, notes = compute_market_stats(
        raw_postings=postings,
        relevant_postings=postings,
        extractions=exts,
        total_count=10,
        primary_total_count=10,
        primary_posting_ids=["0", "1", "2", "3", "4"],
        primary_title="Nurse",
        broaden_count=2,
        target_currency="INR",
        now=NOW,
    )
    assert stats.estimated_relevant_market is None
    assert "N/A" in stats.market_estimate_note
    assert stats.outlook is not None
    assert stats.outlook.rating != "Favourable"
    assert stats.outlook.rating == "Competitive"
    assert "supply" not in stats.outlook.reason.lower()
    assert "Local postings were too few" in stats.outlook.reason

    req = HiringRequest(raw_request="Nurse, Pune", role="Nurse", location="Pune", country_code="in", currency="INR")
    brief, _ = build_market_brief(
        req=req,
        stats=stats,
        run_notes=RunNotes(postings_fetched=34, postings_analysed=34, broaden_steps=[{"broaden_step": 1}, {"broaden_step": 2}]),
        assumptions=notes,
        broaden_count=2,
    )
    assert "widened from Pune to all of India" in brief.summary
    md = render_brief_markdown(brief, stats=stats, broaden_count=2)
    assert "# Talent Market Brief: Nurse — Pune (broadened to India)" in md

    req_mysore = HiringRequest(raw_request="Rust, Mysore, India", role="Rust", location="Mysore, India", country_code="in", currency="INR")
    brief_mysore, _ = build_market_brief(
        req=req_mysore,
        stats=stats,
        run_notes=RunNotes(postings_fetched=34, postings_analysed=34, broaden_steps=[{"broaden_step": 1}, {"broaden_step": 2}]),
        assumptions=notes,
        broaden_count=2,
    )
    assert "widened from Mysore to all of India" in brief_mysore.summary


def test_brief_prompt_includes_exact_number_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_prompts: list[str] = []

    def fake_invoke(schema: type, prompt: Any, **kwargs: Any) -> _BriefNarrative:
        seen_prompts.append(str(prompt))
        return _BriefNarrative(
            summary="The market has 12 relevant postings.",
            demand_insight="Demand is 100.0% relevant.",
            compensation_insight="No salary band.",
            skills_insight="No skills.",
            suggested_job_title="Analyst",
            outlook_reason="Moderate demand.",
        )

    monkeypatch.setattr("scout.brief.invoke_structured", fake_invoke)
    postings = [_posting(str(i)) for i in range(12)]
    exts = [PostingExtraction(posting_id=str(i), is_relevant=True) for i in range(12)]
    stats, notes = compute_market_stats(
        raw_postings=postings,
        relevant_postings=postings,
        extractions=exts,
        total_count=12,
        target_currency="USD",
        now=NOW,
    )
    req = HiringRequest(raw_request="Analyst, Austin", role="Analyst", location="Austin", country_code="us")
    build_market_brief(req=req, stats=stats, run_notes=RunNotes(postings_fetched=12, postings_analysed=12), assumptions=notes)
    assert any("CRITICAL NUMBER RULE" in p for p in seen_prompts)


def test_api_error_zero_postings_says_data_could_not_be_retrieved() -> None:
    stats, notes = compute_market_stats(
        raw_postings=[],
        relevant_postings=[],
        extractions=[],
        total_count=None,
        had_api_error=True,
        target_currency="INR",
        now=NOW,
    )
    req = HiringRequest(raw_request="Rust, Mysore", role="Rust", location="Mysore", country_code="in", currency="INR")
    brief, _ = build_market_brief(
        req=req,
        stats=stats,
        run_notes=RunNotes(postings_fetched=0, postings_analysed=0),
        assumptions=notes,
        had_api_error=True,
    )
    assert "Data could not be retrieved" in brief.summary
    assert "No relevant" not in brief.summary


def test_inconsistent_salary_iqr_gt_median_hides_band_and_marks_low(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("scout.brief.invoke_structured", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("template")))
    # 10 postings: median ~600k, p25 ~400k, p75 ~2,200k -> IQR=1,800k > median=600k
    salaries = [350_000, 400_000, 400_000, 500_000, 600_000, 600_000, 1_500_000, 2_200_000, 3_000_000, 3_600_000]
    postings = [_posting(str(i), smin=s, smax=s, currency="INR") for i, s in enumerate(salaries)]
    exts = [PostingExtraction(posting_id=str(i), is_relevant=True) for i in range(10)]
    stats, notes = compute_market_stats(
        raw_postings=postings,
        relevant_postings=postings,
        extractions=exts,
        total_count=10,
        target_currency="INR",
        now=NOW,
    )
    assert stats.salary_disclosed_count == 10
    assert stats.salary_band is None
    assert "too inconsistent to quote" in stats.salary_band_reason
    assert "10 postings" in stats.salary_band_reason
    assert stats.confidence_by_dimension["compensation"] == "Low"

    req = HiringRequest(raw_request="Nurse, Pune", role="Nurse", location="Pune", country_code="in", currency="INR")
    brief, _ = build_market_brief(
        req=req,
        stats=stats,
        run_notes=RunNotes(postings_fetched=10, postings_analysed=10),
        assumptions=notes,
    )
    assert brief.recommendations.salary_band is None
    assert "too inconsistent to quote" in brief.summary
    md = render_brief_markdown(brief, stats=stats)
    assert "too inconsistent to quote" in md
    assert "600,000" not in md


def test_placeholder_employers_excluded_from_counts() -> None:
    postings = [
        _posting("1", company="Hospital staff"),
        _posting("2", company="Confidential"),
        _posting("3", company="Unknown"),
        _posting("4", company="Apollo Group"),
        _posting("5", company="2coms"),  # recruiter kept (do not guess recruiters)
    ]
    exts = [PostingExtraction(posting_id=p.id, is_relevant=True) for p in postings]
    stats, _ = compute_market_stats(
        raw_postings=postings,
        relevant_postings=postings,
        extractions=exts,
        total_count=5,
        target_currency="INR",
        now=NOW,
    )
    assert stats.distinct_employers == 2
    assert {e.name for e in stats.top_employers} == {"Apollo Group", "2coms"}


def test_brief_prompt_provides_preformatted_strings(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_prompts: list[str] = []

    def fake_invoke(schema: type, prompt: Any, **kwargs: Any) -> _BriefNarrative:
        seen_prompts.append(str(prompt))
        return _BriefNarrative(
            summary="Summary with 100.0%.",
            demand_insight="6 postings.",
            compensation_insight="Median 110,000 USD.",
            skills_insight="SQL (100.0%).",
            suggested_job_title="Data Analyst",
            outlook_reason="Contained.",
        )

    monkeypatch.setattr("scout.brief.invoke_structured", fake_invoke)
    postings = [_posting(str(i), smin=100_000, smax=120_000) for i in range(6)]
    exts = [PostingExtraction(posting_id=str(i), is_relevant=True, skills=["SQL"]) for i in range(6)]
    stats, notes = compute_market_stats(
        raw_postings=postings,
        relevant_postings=postings,
        extractions=exts,
        total_count=6,
        target_currency="USD",
        now=NOW,
    )
    req = HiringRequest(raw_request="Data Analyst, Austin", role="Data Analyst", location="Austin", country_code="us")
    build_market_brief(req=req, stats=stats, run_notes=RunNotes(postings_fetched=6, postings_analysed=6), assumptions=notes)
    assert any("Pre-Formatted Strings" in p and "110,000 USD" in p and "SQL (100.0%)" in p for p in seen_prompts)

