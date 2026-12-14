"""Pure-Python deterministic analytics, confidence scoring, and hiring outlook."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Literal, Optional

from scout.config import (
    CONSISTENCY_RULES,
    DEFAULT_SALARY_BOUNDS_ANNUAL,
    FX_RATES_TO_USD,
    HIGH_CONFIDENCE_MIN_N,
    MEDIUM_CONFIDENCE_MIN_N,
    OUTLOOK_THRESHOLDS,
    SALARY_BOUNDS_ANNUAL,
)
from scout.schemas import (
    EmployerCount,
    MarketStats,
    Outlook,
    Posting,
    PostingExtraction,
    SalaryBand,
    SkillCount,
)

# Canonical skill alias map (casefolded keys -> canonical display name)
SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "ai": "AI",
    "artificial intelligence": "AI",
    "sql": "SQL",
    "mysql": "MySQL",
    "mssql": "SQL Server",
    "sql server": "SQL Server",
    "ms sql": "SQL Server",
    "python": "Python",
    "py": "Python",
    "r": "R",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "reactjs": "React",
    "react.js": "React",
    "react": "React",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "node": "Node.js",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "tableau": "Tableau",
    "ms excel": "Excel",
    "excel": "Excel",
    "microsoft excel": "Excel",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "azure": "Azure",
    "microsoft azure": "Azure",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "docker": "Docker",
    "spark": "Apache Spark",
    "apache spark": "Apache Spark",
    "pyspark": "PySpark",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "scikit-learn": "scikit-learn",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "git": "Git",
    "etl": "ETL",
    "looker": "Looker",
    "snowflake": "Snowflake",
    "bigquery": "BigQuery",
    "databricks": "Databricks",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "java": "Java",
    "c++": "C++",
    "c#": "C#",
    "go": "Go",
    "golang": "Go",
    "terraform": "Terraform",
    "dax": "DAX",
    "power query": "Power Query",
    "dbt": "dbt",
    "airflow": "Apache Airflow",
    "apache airflow": "Apache Airflow",
    "kafka": "Apache Kafka",
    "apache kafka": "Apache Kafka",
    "linux": "Linux",
    "rust": "Rust",
}

EXCLUDED_SKILL_TERMS: frozenset[str] = frozenset(
    {
        "analytics",
        "data analytics",
        "data analysis",
        "business analysis",
        "business intelligence",
        "bi",
        "reporting",
        "automation",
        "fintech",
        "saas",
        "cloud computing",
        "full-stack development",
        "networking",
        "data science",
        "problem solving",
        "communication",
        "teamwork",
    }
)


_LEGAL_SUFFIX_RE = re.compile(
    r"(?:,?\s+(?:inc\.?|incorporated|corp\.?|corporation|llc|l\.l\.c\.?|ltd\.?|limited|"
    r"pvt\.?\s*ltd\.?|private\s+limited|plc|gmbh|s\.a\.|co\.?|company|lp|llp|holdings))+$",
    re.IGNORECASE,
)

EMPLOYER_ALIASES: dict[str, str] = {
    "oracle": "Oracle",
    "oracle america": "Oracle",
    "amazon": "Amazon",
    "amazon web services": "Amazon",
    "amazon.com services": "Amazon",
    "microsoft": "Microsoft",
    "google": "Google",
    "meta": "Meta",
    "facebook": "Meta",
    "ibm": "IBM",
    "accenture": "Accenture",
    "deloitte": "Deloitte",
    "tcs": "Tata Consultancy Services",
    "tata consultancy services": "Tata Consultancy Services",
    "infosys": "Infosys",
    "wipro": "Wipro",
}


PLACEHOLDER_EMPLOYERS: frozenset[str] = frozenset(
    {
        "unknown",
        "confidential",
        "hospital staff",
        "undisclosed",
        "not disclosed",
        "not specified",
        "n/a",
        "na",
        "none",
        "anonymous",
        "hiring company",
        "private employer",
        "client",
    }
)


def normalize_employer_name(name: str) -> str:
    """Strip legal suffixes and merge known employer variants, excluding placeholders."""
    cleaned = re.sub(r"\s+", " ", (name or "").strip())
    if not cleaned or cleaned.casefold() in PLACEHOLDER_EMPLOYERS:
        return ""
    stripped = _LEGAL_SUFFIX_RE.sub("", cleaned).strip(" ,.-")
    if not stripped:
        stripped = cleaned
    if stripped.casefold() in PLACEHOLDER_EMPLOYERS:
        return ""
    key = stripped.casefold()
    return EMPLOYER_ALIASES.get(key, stripped)


def canonicalize_skill(raw_skill: str, target_role: str = "") -> str:
    """Normalize a skill string using casefold + alias map, excluding role/vague/industry terms."""
    cleaned = re.sub(r"\s+", " ", (raw_skill or "").strip())
    if not cleaned:
        return ""
    key = cleaned.casefold()
    if key in EXCLUDED_SKILL_TERMS:
        return ""
    if target_role and key == re.sub(r"\s+", " ", target_role.strip()).casefold():
        return ""
    if key in SKILL_ALIASES:
        return SKILL_ALIASES[key]
    return cleaned


def _percentile(sorted_vals: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0 <= pct <= 1) on a non-empty sorted list."""
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = pct * (len(sorted_vals) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _parse_created_dt(created: str) -> Optional[datetime]:
    if not created:
        return None
    try:
        iso = created.strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def _convert_currency(amount: float, from_curr: str, to_curr: str) -> tuple[Optional[float], Optional[str]]:
    """Convert amount using configured FX_RATES_TO_USD. Returns (converted, note)."""
    fc = from_curr.upper()
    tc = to_curr.upper()
    if fc == tc:
        return amount, None
    if fc not in FX_RATES_TO_USD or tc not in FX_RATES_TO_USD:
        return None, f"No configured FX rate for {fc}->{tc}"
    rate_from, date_from = FX_RATES_TO_USD[fc]
    rate_to, date_to = FX_RATES_TO_USD[tc]
    usd_val = amount * rate_from
    converted = usd_val / rate_to
    note = f"Converted {fc}->{tc} using configured FX rates ({fc}={rate_from} USD, {tc}={rate_to} USD, as of {date_from})."
    return converted, note


def _normalize_salary_annual(
    posting: Posting,
    target_currency: str,
) -> tuple[Optional[float], Optional[str], Optional[str]]:
    """Return (annual_midpoint_in_target_currency, fx_note, exclusion_reason)."""
    if posting.salary_is_predicted:
        return None, None, "predicted"

    smin = posting.salary_min
    smax = posting.salary_max
    if smin is None and smax is None:
        return None, None, None

    if smin is not None and smax is not None:
        if smin <= 0 or smax <= 0 or smin > smax:
            return None, None, f"Posting {posting.id}: invalid salary bounds ({smin}, {smax})."
        midpoint = (smin + smax) / 2.0
    else:
        val = smin if smin is not None else smax
        assert val is not None
        if val <= 0:
            return None, None, f"Posting {posting.id}: non-positive salary ({val})."
        midpoint = val

    src_curr = (posting.currency or target_currency).upper()
    low_b, high_b = SALARY_BOUNDS_ANNUAL.get(src_curr, DEFAULT_SALARY_BOUNDS_ANNUAL)
    text = f"{posting.title} {posting.description}".lower()

    annual: Optional[float] = None
    if low_b <= midpoint <= high_b:
        annual = midpoint
    elif midpoint < low_b:
        hourly_cand = midpoint * 2080.0
        monthly_cand = midpoint * 12.0
        has_hour_cue = any(cue in text for cue in ("per hour", "/hr", "/hour", "hourly"))
        has_month_cue = any(cue in text for cue in ("per month", "/mo", "/month", "monthly", "p.m"))

        if has_hour_cue and low_b <= hourly_cand <= high_b:
            annual = hourly_cand
        elif has_month_cue and low_b <= monthly_cand <= high_b:
            annual = monthly_cand
        elif midpoint <= 500.0 and low_b <= hourly_cand <= high_b:
            annual = hourly_cand
        elif low_b <= monthly_cand <= high_b:
            annual = monthly_cand
        else:
            return None, None, f"Posting {posting.id}: ambiguous/implausible low salary {midpoint:.2f} {src_curr}."
    else:
        return None, None, f"Posting {posting.id}: implausible high salary {midpoint:.2f} {src_curr}."

    converted, fx_note = _convert_currency(annual, src_curr, target_currency)
    if converted is None:
        return None, None, f"Posting {posting.id}: {fx_note}."
    return round(converted, 2), fx_note, None


def score_confidence(n: int, is_consistent: bool, *, cap: Optional[Literal["High", "Medium", "Low"]] = None) -> Literal["High", "Medium", "Low"]:
    """Apply configured confidence thresholds with optional ceiling cap."""
    if n < MEDIUM_CONFIDENCE_MIN_N:
        level: Literal["High", "Medium", "Low"] = "Low"
    elif n >= HIGH_CONFIDENCE_MIN_N and is_consistent:
        level = "High"
    else:
        level = "Medium"

    order = {"Low": 0, "Medium": 1, "High": 2}
    if cap is not None and order[level] > order[cap]:
        return cap
    return level


def compute_outlook(
    *,
    estimated_market: Optional[int],
    recency_share_14d: float,
    distinct_employers: int,
    relevant_count: int,
    broaden_count: int = 0,
    had_api_error: bool = False,
) -> Outlook:
    """Determine Hiring Outlook deterministically from market size, recency, and employer breadth."""
    if relevant_count < MEDIUM_CONFIDENCE_MIN_N:
        cause = " due to job API error(s)" if had_api_error else ""
        return Outlook(
            rating="Hard to fill",
            reason=(
                f"Provisional: evidence is insufficient ({relevant_count} relevant postings{cause}); "
                "market difficulty cannot be reliably confirmed."
            ),
        )

    hard_mkt = OUTLOOK_THRESHOLDS["hard_min_estimated_market"]
    hard_14d = OUTLOOK_THRESHOLDS["hard_min_14d_share"]
    comp_mkt = OUTLOOK_THRESHOLDS["competitive_min_estimated_market"]
    comp_emp = OUTLOOK_THRESHOLDS["competitive_min_employers"]

    if estimated_market is not None and estimated_market >= hard_mkt and recency_share_14d >= hard_14d:
        rating: Literal["Favourable", "Competitive", "Hard to fill"] = "Hard to fill"
        reason = (
            f"Large estimated active market (~{estimated_market} relevant roles) with "
            f"{recency_share_14d:.0%} posted in the last 14 days indicates sustained competition for talent."
        )
    elif (estimated_market is not None and estimated_market >= comp_mkt) or distinct_employers >= comp_emp:
        rating = "Competitive"
        mkt_part = f"~{estimated_market} estimated relevant roles" if estimated_market is not None else f"{relevant_count} relevant postings"
        reason = (
            f"Moderate-to-active demand ({mkt_part} across {distinct_employers} distinct employers) "
            "creates a competitive hiring environment."
        )
    else:
        mkt_part = f"~{estimated_market} estimated relevant roles" if estimated_market is not None else f"{relevant_count} relevant postings"
        if broaden_count > 0:
            rating = "Competitive"
            reason = (
                f"Local postings were too few and the search was widened ({broaden_count}x) "
                f"({mkt_part}, {distinct_employers} distinct employers)."
            )
        else:
            rating = "Favourable"
            reason = f"Contained employer demand ({mkt_part}, {distinct_employers} distinct employers) suggests a favourable market."

    return Outlook(rating=rating, reason=reason)


def compute_market_stats(
    *,
    raw_postings: list[Posting],
    relevant_postings: list[Posting],
    extractions: list[PostingExtraction],
    total_count: Optional[int],
    target_currency: str,
    primary_total_count: Optional[int] = None,
    primary_posting_ids: Optional[list[str]] = None,
    primary_title: str = "",
    broaden_count: int = 0,
    target_role: str = "",
    had_api_error: bool = False,
    now: Optional[datetime] = None,
) -> tuple[MarketStats, list[str]]:
    """Compute all demand, compensation, skill, confidence, and outlook metrics in pure Python."""
    ref_now = now or datetime.now(timezone.utc)
    notes: list[str] = []

    total_fetched = len(raw_postings)
    relevant_count = len(relevant_postings)
    relevant_share = round(relevant_count / total_fetched, 4) if total_fetched else 0.0
    relevant_ids = [p.id for p in relevant_postings]
    relevant_id_set = set(relevant_ids)

    # Market estimate strictly from primary title's total_count x that same query's relevant share
    p_total = primary_total_count if primary_total_count is not None else total_count
    p_ids = list(primary_posting_ids) if primary_posting_ids is not None else []
    if not p_ids and primary_total_count is None and total_count is not None and total_fetched > 0:
        # Backwards-compatible fallback when caller didn't pass primary_posting_ids
        p_ids = [p.id for p in raw_postings]

    estimated_market: Optional[int] = None
    market_estimate_note = ""
    if p_total is not None and p_total > 0 and len(p_ids) > 0:
        p_rel = sum(1 for pid in p_ids if pid in relevant_id_set)
        p_share = p_rel / len(p_ids)
        est = round(p_total * p_share)
        if est > 0 and est >= relevant_count:
            estimated_market = est
            broaden_suffix = f"; search was broadened ({broaden_count}x)" if broaden_count > 0 else ""
            title_lbl = f"'{primary_title}' " if primary_title else ""
            market_estimate_note = (
                f"Estimated relevant market (~{est:,}) = primary title {title_lbl}total_count ({p_total:,}) "
                f"x primary query relevant share ({p_share:.1%}){broaden_suffix}."
            )
        elif est > 0:
            market_estimate_note = (
                f"N/A (primary query estimate ~{est:,} is below broadened relevant_count={relevant_count})."
            )
        else:
            market_estimate_note = "N/A (0% of primary title query results were relevant)."
    else:
        broaden_suffix = f"; search was broadened ({broaden_count}x)" if broaden_count > 0 else ""
        market_estimate_note = f"N/A (primary title query returned 0 results{broaden_suffix})."
    notes.append(market_estimate_note)

    # Recency & employers
    r7 = r14 = r30 = 0
    employer_counts: Counter[str] = Counter()
    for p in relevant_postings:
        dt = _parse_created_dt(p.created)
        if dt is not None:
            age_days = (ref_now - dt).total_seconds() / 86400.0
            if age_days <= 7.0:
                r7 += 1
            if age_days <= 14.0:
                r14 += 1
            if age_days <= 30.0:
                r30 += 1
        comp = normalize_employer_name(p.company)
        if comp:
            employer_counts[comp] += 1

    share_7d = round(r7 / relevant_count, 4) if relevant_count else 0.0
    share_14d = round(r14 / relevant_count, 4) if relevant_count else 0.0
    share_30d = round(r30 / relevant_count, 4) if relevant_count else 0.0
    distinct_employers = len(employer_counts)
    top_employers = [EmployerCount(name=name, count=cnt) for name, cnt in employer_counts.most_common(5)]

    # Skills (counted once per relevant posting, alias-merged)
    ext_by_id = {e.posting_id: e for e in extractions}
    skill_postings: dict[str, set[str]] = defaultdict(set)
    for p in relevant_postings:
        ext = ext_by_id.get(p.id)
        if not ext:
            continue
        seen_for_posting: set[str] = set()
        for raw_skill in ext.skills:
            canon = canonicalize_skill(raw_skill, target_role=target_role)
            if canon and canon not in seen_for_posting:
                seen_for_posting.add(canon)
                skill_postings[canon].add(p.id)

    sorted_skills = sorted(skill_postings.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    top_skills = [
        SkillCount(
            skill=skill,
            count=len(pids),
            share=round(len(pids) / relevant_count, 4) if relevant_count else 0.0,
            posting_ids=sorted(pids),
        )
        for skill, pids in sorted_skills[:15]
    ]

    # Salary (relevant only, predicted excluded, annual normalized)
    annual_salaries: list[float] = []
    salary_posting_ids: list[str] = []
    fx_notes_seen: set[str] = set()
    excluded_reasons: list[str] = []

    for p in relevant_postings:
        val, fx_note, excl = _normalize_salary_annual(p, target_currency)
        if fx_note and fx_note not in fx_notes_seen:
            fx_notes_seen.add(fx_note)
            notes.append(fx_note)
        if excl and excl != "predicted":
            excluded_reasons.append(excl)
        if val is not None:
            annual_salaries.append(val)
            salary_posting_ids.append(p.id)

    if excluded_reasons:
        notes.append(f"Excluded {len(excluded_reasons)} ambiguous/implausible salary value(s): {excluded_reasons[:5]}")

    disclosed_count = len(annual_salaries)
    disclosed_share = round(disclosed_count / relevant_count, 4) if relevant_count else 0.0
    min_disclosed_req = int(CONSISTENCY_RULES["compensation"]["min_disclosed_for_band"])

    salary_band: Optional[SalaryBand] = None
    salary_band_reason = ""
    comp_consistent = False

    if disclosed_count < min_disclosed_req:
        salary_band_reason = (
            f"Fewer than {min_disclosed_req} disclosed non-predicted salaries "
            f"({disclosed_count} found across {relevant_count} relevant postings); salary band omitted."
        )
    else:
        sorted_sal = sorted(annual_salaries)
        p25 = round(_percentile(sorted_sal, 0.25), 2)
        med = round(_percentile(sorted_sal, 0.50), 2)
        p75 = round(_percentile(sorted_sal, 0.75), 2)
        iqr_ratio = (p75 - p25) / med if med > 0 else 999.0
        max_band_ratio = CONSISTENCY_RULES["compensation"]["max_iqr_to_median_for_band"]
        if iqr_ratio > max_band_ratio:
            salary_band = None
            salary_band_reason = (
                f"Disclosed pay across {disclosed_count} postings is too inconsistent to quote (IQR exceeds median)."
            )
            comp_consistent = False
        else:
            salary_band = SalaryBand(
                currency=target_currency.upper(),
                period="annual",
                min_disclosed=round(sorted_sal[0], 2),
                p25=p25,
                median=med,
                p75=p75,
                max_disclosed=round(sorted_sal[-1], 2),
                disclosed_count=disclosed_count,
                disclosed_share=disclosed_share,
            )
            comp_consistent = iqr_ratio <= CONSISTENCY_RULES["compensation"]["max_iqr_to_median_ratio"]

    demand_consistent = relevant_share >= CONSISTENCY_RULES["demand"]["min_relevant_share"]
    top_skill_count = top_skills[0].count if top_skills else 0
    skills_consistent = bool(top_skills) and top_skills[0].share >= CONSISTENCY_RULES["skills"]["min_top_skill_share"]

    comp_confidence: Literal["High", "Medium", "Low"] = (
        "Low" if salary_band is None else score_confidence(disclosed_count, comp_consistent)
    )
    confidence_by_dimension: dict[str, Literal["High", "Medium", "Low"]] = {
        "demand": score_confidence(relevant_count, demand_consistent),
        "compensation": comp_confidence,
        "skills": score_confidence(top_skill_count, skills_consistent, cap="Medium"),
    }

    outlook = compute_outlook(
        estimated_market=estimated_market,
        recency_share_14d=share_14d,
        distinct_employers=distinct_employers,
        relevant_count=relevant_count,
        broaden_count=broaden_count,
        had_api_error=had_api_error,
    )
    notes.append("Adzuna provides no candidate-supply data; outlook reflects employer demand and posting velocity only.")
    notes.append("Skill extraction is based on Adzuna description snippets (not full job descriptions); skill confidence is capped at Medium.")

    stats = MarketStats(
        total_fetched=total_fetched,
        relevant_count=relevant_count,
        relevant_share=relevant_share,
        estimated_relevant_market=estimated_market,
        market_estimate_note=market_estimate_note,
        recency_last_7_days=r7,
        recency_share_7d=share_7d,
        recency_last_14_days=r14,
        recency_share_14d=share_14d,
        recency_last_30_days=r30,
        recency_share_30d=share_30d,
        distinct_employers=distinct_employers,
        top_employers=top_employers,
        salary_band=salary_band,
        salary_band_reason=salary_band_reason,
        salary_disclosed_count=disclosed_count,
        salary_disclosed_share=disclosed_share,
        salary_posting_ids=salary_posting_ids,
        relevant_posting_ids=relevant_ids,
        top_skills=top_skills,
        confidence_by_dimension=confidence_by_dimension,
        outlook=outlook,
    )
    return stats, notes
