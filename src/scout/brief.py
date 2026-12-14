"""Brief synthesis (LLM narrative with number-grounding check + template fallback) and Markdown renderer."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from scout.llm import invoke_structured
from scout.schemas import (
    HiringRequest,
    Insight,
    MarketBrief,
    MarketStats,
    Outlook,
    Recommendations,
    RunNotes,
)


class _BriefNarrative(BaseModel):
    """LLM-authored qualitative prose grounded strictly in computed MarketStats."""

    summary: str = Field(description="2-3 sentence executive summary for a customer success manager.")
    demand_insight: str = Field(description="1-2 sentence demand insight.")
    compensation_insight: str = Field(description="1-2 sentence compensation insight.")
    skills_insight: str = Field(description="1-2 sentence skills insight.")
    suggested_job_title: str = Field(description="Recommended job title to use in the job posting.")
    outlook_reason: str = Field(description="One-line reason supporting the Python-computed outlook label.")


def _allowed_numbers_from_stats(stats: MarketStats) -> set[float]:
    """Collect every numeric value present in MarketStats (plus 7/14/30 day window labels)."""
    allowed: set[float] = {7.0, 14.0, 30.0}
    raw_nums: list[float] = [
        float(stats.total_fetched),
        float(stats.relevant_count),
        float(stats.recency_last_7_days),
        float(stats.recency_last_14_days),
        float(stats.recency_last_30_days),
        float(stats.distinct_employers),
        float(stats.salary_disclosed_count),
    ]
    if stats.estimated_relevant_market is not None:
        raw_nums.append(float(stats.estimated_relevant_market))

    for pct in (
        stats.relevant_share,
        stats.recency_share_7d,
        stats.recency_share_14d,
        stats.recency_share_30d,
        stats.salary_disclosed_share,
    ):
        raw_nums.extend([pct, round(pct * 100.0, 1), round(pct * 100.0, 0), float(int(round(pct * 100.0)))])

    for emp in stats.top_employers:
        raw_nums.append(float(emp.count))

    for sk in stats.top_skills:
        raw_nums.extend([float(sk.count), sk.share, round(sk.share * 100.0, 1), round(sk.share * 100.0, 0)])

    if stats.salary_band is not None:
        sb = stats.salary_band
        for val in (sb.min_disclosed, sb.p25, sb.median, sb.p75, sb.max_disclosed):
            if val is not None:
                raw_nums.extend([val, float(round(val)), round(val / 1000.0, 1), float(round(val / 1000.0))])
        raw_nums.extend([sb.disclosed_share, round(sb.disclosed_share * 100.0, 1), round(sb.disclosed_share * 100.0, 0)])

    for n in raw_nums:
        allowed.add(round(n, 2))
    return allowed


def find_invented_numbers(text: str, stats: MarketStats) -> list[str]:
    """Return any numeric tokens in LLM text that do not trace back to MarketStats."""
    allowed = _allowed_numbers_from_stats(stats)
    tokens = re.findall(r"(?<![A-Za-z0-9_])\d+(?:,\d{3})*(?:\.\d+)?(?![A-Za-z0-9_])", text)
    invented: list[str] = []
    for tok in tokens:
        val = float(tok.replace(",", ""))
        if round(val, 2) not in allowed:
            invented.append(tok)
    return invented


_COUNTRY_NAMES: dict[str, str] = {
    "in": "India",
    "us": "United States",
    "gb": "United Kingdom",
    "ca": "Canada",
    "au": "Australia",
    "de": "Germany",
    "fr": "France",
    "sg": "Singapore",
}


def format_display_location(req: HiringRequest, broaden_count: int = 0) -> str:
    """Format location, naming the widened area when search was broadened."""
    if broaden_count >= 2:
        country_name = _COUNTRY_NAMES.get(req.country_code.lower(), req.country_code.upper())
        return f"{req.location} (broadened to {country_name})"
    if broaden_count == 1:
        return f"{req.location} (broadened search)"
    return req.location


def format_widened_summary_phrase(req: HiringRequest, broaden_count: int = 0) -> str:
    """Format broadened summary wording, e.g. 'widened from Mysore to all of India'."""
    country_name = _COUNTRY_NAMES.get(req.country_code.lower(), req.country_code.upper())
    city_part = re.sub(rf",\s*(?:{re.escape(country_name)}|USA|UK)\s*$", "", req.location.strip(), flags=re.IGNORECASE).strip()
    if broaden_count >= 2:
        return f"widened from {city_part} to all of {country_name}"
    if broaden_count == 1:
        return f"widened search around {city_part}"
    return req.location


def _template_narrative(
    req: HiringRequest,
    stats: MarketStats,
    outlook: Outlook,
    broaden_count: int = 0,
    had_api_error: bool = False,
) -> _BriefNarrative:
    """Deterministic fallback narrative when LLM fails or invents numbers."""
    display_loc = format_display_location(req, broaden_count)
    loc_phrase = format_widened_summary_phrase(req, broaden_count)
    if stats.relevant_count == 0:
        if had_api_error:
            return _BriefNarrative(
                summary=(
                    f"Data could not be retrieved for {req.role} in {display_loc} due to job API error(s) or rate limits. "
                    "No market brief metrics can be reported until data retrieval succeeds."
                ),
                demand_insight="Data could not be retrieved (API error / rate limit); 0 postings available.",
                compensation_insight="Data could not be retrieved; no salary data available.",
                skills_insight="Data could not be retrieved; no skill frequency data available.",
                suggested_job_title=req.role,
                outlook_reason=outlook.reason,
            )
        return _BriefNarrative(
            summary=(
                f"No relevant {req.role} postings were found ({loc_phrase}) across {stats.total_fetched} "
                "fetched listings. Evidence is insufficient for salary or skill benchmarks; consider broadening the role or location."
            ),
            demand_insight=f"Found {stats.relevant_count} relevant postings out of {stats.total_fetched} fetched.",
            compensation_insight=stats.salary_band_reason or "No disclosed salary data available.",
            skills_insight="No skill frequency data available because zero relevant postings were found.",
            suggested_job_title=req.role,
            outlook_reason=outlook.reason,
        )

    mkt_str = (
        f"an estimated ~{stats.estimated_relevant_market} relevant open roles"
        if stats.estimated_relevant_market is not None
        else f"{stats.relevant_count} relevant postings"
    )
    if stats.salary_band is not None:
        comp_str = (
            f"Disclosed annual pay ({stats.salary_disclosed_count} postings, {stats.salary_disclosed_share:.0%} of relevant) "
            f"has a median of {stats.salary_band.median:,.0f} {stats.salary_band.currency} "
            f"(middle 50%: {stats.salary_band.p25:,.0f}–{stats.salary_band.p75:,.0f})."
        )
    else:
        comp_str = stats.salary_band_reason or "Insufficient disclosed salary data."

    top_skill_names = ", ".join(f"{s.skill} ({s.share:.1%})" for s in stats.top_skills[:5]) or "none extracted"
    sal_conf = stats.confidence_by_dimension.get("compensation", "Low")
    sal_caveat = (
        f" (low confidence: only {stats.salary_disclosed_count} disclosed salaries)"
        if sal_conf == "Low"
        else ""
    )
    loc_clause = f"({loc_phrase})" if broaden_count > 0 else f"in {req.location}"
    return _BriefNarrative(
        summary=(
            f"The {req.role} market {loc_clause} shows {mkt_str} across {stats.distinct_employers} distinct employers. "
            f"{comp_str}{sal_caveat} Overall hiring outlook is {outlook.rating}."
        ),
        demand_insight=(
            f"{stats.relevant_count} of {stats.total_fetched} fetched postings ({stats.relevant_share:.1%}) are relevant, "
            f"with {stats.recency_last_14_days} ({stats.recency_share_14d:.1%}) posted in the last 14 days."
        ),
        compensation_insight=f"{comp_str}{sal_caveat}",
        skills_insight=f"Most requested skills in snippets: {top_skill_names}.",
        suggested_job_title=req.role,
        outlook_reason=outlook.reason,
    )


def _formatted_stats_for_prompt(stats: MarketStats) -> dict[str, Any]:
    """Build exact pre-formatted strings from MarketStats for the LLM to copy verbatim."""
    sb_fmt = None
    if stats.salary_band is not None:
        sb = stats.salary_band
        sb_fmt = {
            "currency": sb.currency,
            "period": sb.period,
            "min": f"{sb.min_disclosed:,.0f} {sb.currency}" if sb.min_disclosed is not None else None,
            "p25": f"{sb.p25:,.0f} {sb.currency}" if sb.p25 is not None else None,
            "median": f"{sb.median:,.0f} {sb.currency}" if sb.median is not None else None,
            "p75": f"{sb.p75:,.0f} {sb.currency}" if sb.p75 is not None else None,
            "max": f"{sb.max_disclosed:,.0f} {sb.currency}" if sb.max_disclosed is not None else None,
        }
    return {
        "total_fetched": f"{stats.total_fetched:,}",
        "relevant_count": f"{stats.relevant_count:,}",
        "relevant_share": f"{stats.relevant_share:.1%}",
        "estimated_relevant_market": (
            f"~{stats.estimated_relevant_market:,}" if stats.estimated_relevant_market is not None else "N/A"
        ),
        "recency_7d": f"{stats.recency_last_7_days:,} ({stats.recency_share_7d:.1%})",
        "recency_14d": f"{stats.recency_last_14_days:,} ({stats.recency_share_14d:.1%})",
        "recency_30d": f"{stats.recency_last_30_days:,} ({stats.recency_share_30d:.1%})",
        "distinct_employers": f"{stats.distinct_employers:,}",
        "top_employers": [f"{e.name} ({e.count})" for e in stats.top_employers],
        "salary_disclosed": f"{stats.salary_disclosed_count:,} ({stats.salary_disclosed_share:.1%})",
        "salary_band": sb_fmt,
        "salary_band_reason": stats.salary_band_reason,
        "top_5_skills": [f"{s.skill} ({s.share:.1%})" for s in stats.top_skills[:5]],
    }


def build_market_brief(
    *,
    req: HiringRequest,
    stats: MarketStats,
    run_notes: RunNotes,
    assumptions: list[str],
    broaden_count: int = 0,
    had_api_error: bool = False,
) -> tuple[MarketBrief, list[str]]:
    """Generate a grounded MarketBrief using LLM prose (with number-check + template fallback)."""
    outlook = stats.outlook or Outlook(rating="Favourable", reason="Insufficient data.")
    extra_assumptions = list(assumptions)
    narrative: _BriefNarrative | None = None
    display_loc = format_display_location(req, broaden_count)
    widened_phrase = format_widened_summary_phrase(req, broaden_count)

    if stats.relevant_count > 0:
        base_prompt = (
            "Write concise, client-ready prose for a Talent Market Brief based ONLY on these computed stats.\n"
            "CRITICAL NUMBER RULE: Do NOT invent, round differently, truncate, or compute new numbers. "
            "Copy exact 1-decimal percentages (e.g., 66.1%, NOT 66.15%; 1.4%, NOT 1.3%) and exact integers/medians from Computed Stats.\n"
            "FORMATTING RULES:\n"
            "- Format ALL percentages with ONE decimal place (e.g., 19.8%, 7.0%), never raw decimals like 0.1976.\n"
            "- Format ALL currency amounts with thousands separators and NO '.0' decimals (e.g., 1,525,000 INR or $169,050).\n"
            "- In skills_insight, name ONLY the top 5 skills with their 1-decimal percentage shares.\n"
            "- If compensation confidence is Low, include a clear caveat in summary with the disclosed count.\n"
            + (f"- Search was broadened; include the exact phrase '{widened_phrase}' in summary.\n" if broaden_count > 0 else "")
            + f"Target Location Label: {display_loc}\n"
            f"Pre-Formatted Strings (copy verbatim): {_formatted_stats_for_prompt(stats)}\n"
            f"Request: {req.model_dump_json()}\n"
            f"Computed Stats: {stats.model_dump_json()}\n"
            f"Computed Outlook: {outlook.model_dump_json()}"
        )
        try:
            candidate = invoke_structured(_BriefNarrative, base_prompt)
            combined_text = " ".join(
                [
                    candidate.summary,
                    candidate.demand_insight,
                    candidate.compensation_insight,
                    candidate.skills_insight,
                    candidate.outlook_reason,
                ]
            )
            invented = find_invented_numbers(combined_text, stats)
            if invented:
                retry_prompt = (
                    f"{base_prompt}\n\n"
                    f"CORRECTION: Your previous draft contained numbers not present in Computed Stats: {invented}. "
                    "Remove or replace them with exact numbers from Computed Stats."
                )
                candidate = invoke_structured(_BriefNarrative, retry_prompt)
                combined_text = " ".join(
                    [
                        candidate.summary,
                        candidate.demand_insight,
                        candidate.compensation_insight,
                        candidate.skills_insight,
                        candidate.outlook_reason,
                    ]
                )
                invented_retry = find_invented_numbers(combined_text, stats)
                if invented_retry:
                    extra_assumptions.append(
                        f"LLM brief draft invented ungrounded numbers ({invented_retry}); used deterministic template."
                    )
                    candidate = _template_narrative(req, stats, outlook, broaden_count, had_api_error)
            narrative = candidate
        except Exception as exc:
            extra_assumptions.append(
                f"LLM brief generation failed ({type(exc).__name__}); used deterministic template."
            )
            narrative = _template_narrative(req, stats, outlook, broaden_count, had_api_error)
    else:
        narrative = _template_narrative(req, stats, outlook, broaden_count, had_api_error)

    # Python sets every number, confidence, posting_count, posting_ids, salary_band, and outlook label
    top_skill = stats.top_skills[0] if stats.top_skills else None
    skill_posting_count = top_skill.count if top_skill else 0
    skill_posting_ids = list(top_skill.posting_ids) if top_skill else []
    sal_conf = stats.confidence_by_dimension.get("compensation", "Low")

    summary_text = narrative.summary
    if sal_conf == "Low" and "low confidence" not in summary_text.lower() and "disclosed" not in summary_text.lower():
        summary_text = f"{summary_text.rstrip()} (Low compensation confidence: only {stats.salary_disclosed_count} disclosed non-predicted salaries.)"

    insights = [
        Insight(
            dimension="demand",
            finding=narrative.demand_insight,
            confidence=stats.confidence_by_dimension.get("demand", "Low"),
            posting_count=stats.relevant_count,
            posting_ids=stats.relevant_posting_ids,
        ),
        Insight(
            dimension="compensation",
            finding=narrative.compensation_insight,
            confidence=sal_conf,
            posting_count=stats.salary_disclosed_count,
            posting_ids=stats.salary_posting_ids,
        ),
        Insight(
            dimension="skills",
            finding=narrative.skills_insight,
            confidence=stats.confidence_by_dimension.get("skills", "Low"),
            posting_count=skill_posting_count,
            posting_ids=skill_posting_ids,
        ),
    ]

    recommendations = Recommendations(
        job_title=narrative.suggested_job_title or req.role,
        salary_band=stats.salary_band,
        salary_band_note=stats.salary_band_reason,
        top_skills=[s.skill for s in stats.top_skills[:7]],
    )

    if stats.relevant_count < 10:
        final_outlook = Outlook(rating=outlook.rating, reason=outlook.reason)
    else:
        final_outlook = Outlook(rating=outlook.rating, reason=narrative.outlook_reason)

    run_notes_updated = run_notes.model_copy(update={"assumptions": extra_assumptions})
    brief = MarketBrief(
        request=req,
        summary=summary_text,
        insights=insights,
        recommendations=recommendations,
        outlook=final_outlook,
        run_notes=run_notes_updated,
    )
    return brief, extra_assumptions


def render_brief_markdown(brief: MarketBrief, stats: MarketStats | None = None, broaden_count: int = 0) -> str:
    """Render a MarketBrief (and optional MarketStats) into client-ready Markdown."""
    req = brief.request
    effective_broaden = broaden_count or len(brief.run_notes.broaden_steps)
    display_loc = format_display_location(req, effective_broaden)
    lines: list[str] = [
        f"# Talent Market Brief: {req.role} — {display_loc}",
        "",
        f"**Target Currency:** {req.currency}"
        + (f" | **Seniority:** {req.seniority}" if req.seniority else "")
        + (f" | **Work Mode:** {req.work_mode}" if req.work_mode else ""),
        "",
        "## Executive Summary",
        brief.summary,
        "",
        f"## Hiring Outlook: **{brief.outlook.rating}**",
        brief.outlook.reason,
        "",
        "## Market Insights",
    ]

    for ins in brief.insights:
        lines.append(
            f"- **{ins.dimension.title()}** (`Confidence: {ins.confidence}` | `n={ins.posting_count}`): {ins.finding}"
        )

    if stats is not None:
        lines.extend(
            [
                "",
                "## Key Metrics (Computed in Python)",
                f"- **Relevant Postings:** {stats.relevant_count} / {stats.total_fetched} fetched ({stats.relevant_share:.1%})",
                f"- **Estimated Relevant Market:** {f'~{stats.estimated_relevant_market:,}' if stats.estimated_relevant_market is not None else 'N/A'}"
                + (f" ({stats.market_estimate_note})" if stats.market_estimate_note else ""),
                f"- **Recency (7d / 14d / 30d):** {stats.recency_last_7_days} ({stats.recency_share_7d:.1%}) / {stats.recency_last_14_days} ({stats.recency_share_14d:.1%}) / {stats.recency_last_30_days} ({stats.recency_share_30d:.1%})",
                f"- **Distinct Employers:** {stats.distinct_employers}"
                + (
                    " (Top: " + ", ".join(f"{e.name} ({e.count})" for e in stats.top_employers) + ")"
                    if stats.top_employers
                    else ""
                ),
            ]
        )

    rec = brief.recommendations
    comp_ins = next((i for i in brief.insights if i.dimension == "compensation"), None)
    comp_conf = comp_ins.confidence if comp_ins else "Low"
    lines.extend(["", "## Recommendations", f"- **Recommended Job Title:** {rec.job_title}"])
    if rec.salary_band is not None:
        sb = rec.salary_band
        caveat = f" — *Low confidence: only {sb.disclosed_count} disclosed salaries*" if comp_conf == "Low" else ""
        lines.append(
            f"- **Salary Band ({sb.currency}, {sb.period}):** Median {sb.median:,.0f} | Middle 50% {sb.p25:,.0f}–{sb.p75:,.0f} "
            f"(Disclosed in {sb.disclosed_count} postings, {sb.disclosed_share:.1%}){caveat}"
        )
    else:
        lines.append(
            f"- **Salary Band:** Not available (Low confidence: {rec.salary_band_note or 'insufficient disclosed pay data'})"
        )

    lines.append(
        "- **Top Skills for Job Description:** "
        + (", ".join(rec.top_skills) if rec.top_skills else "None extracted")
    )

    rn = brief.run_notes
    lines.extend(
        [
            "",
            "## Run Notes",
            f"- **Postings Fetched / Analysed:** {rn.postings_fetched} / {rn.postings_analysed}",
            f"- **Clarification Questions Asked:** {rn.questions_asked if rn.questions_asked else 'None'}",
            f"- **Clarification Answers:** {rn.answers_given if rn.answers_given else 'None'}",
            f"- **Broaden Steps:** {len(rn.broaden_steps)}",
        ]
    )
    if rn.assumptions:
        lines.append("- **Assumptions & Limitations:**")
        for a in rn.assumptions:
            lines.append(f"  - {a}")
    if rn.errors:
        lines.append("- **Errors:**")
        for e in rn.errors:
            lines.append(f"  - {e}")

    lines.extend(
        [
            "",
            "---",
            "*Data source: [Adzuna Jobs API](https://www.adzuna.com/) (description snippets only; ML-predicted salaries excluded from disclosed pay).*",
        ]
    )
    return "\n".join(lines) + "\n"
