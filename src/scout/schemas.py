"""Pydantic schemas for structured inputs, intermediate artifacts, and the final brief."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field, model_validator


class HiringRequest(BaseModel):
    """Normalized hiring request parsed from user intake."""

    raw_request: str
    role: str
    location: str
    country_code: str = Field(default="us", description="Adzuna 2-letter country code, e.g. 'in', 'us'")
    seniority: Optional[str] = None
    work_mode: Optional[Literal["remote", "hybrid", "onsite"]] = None
    currency: str = Field(default="USD", description="3-letter ISO currency code")


class ClarityCheck(BaseModel):
    """Result of checking whether the hiring request needs human clarification."""

    is_ambiguous: bool
    reason: str = ""
    questions: list[str] = Field(default_factory=list, max_length=3)

    @model_validator(mode="after")
    def _validate_questions(self) -> "ClarityCheck":
        if self.is_ambiguous and not (1 <= len(self.questions) <= 3):
            raise ValueError("Ambiguous requests must include between 1 and 3 targeted questions.")
        if not self.is_ambiguous and len(self.questions) > 0:
            raise ValueError("Clear requests must not include clarification questions.")
        return self


class SearchPlan(BaseModel):
    """Search parameters used to query the Adzuna Jobs API."""

    title_variants: list[str] = Field(min_length=1)
    location: str
    country_code: str
    max_days_old: int = Field(default=30, ge=1, le=365)
    target_postings: int = Field(default=100, ge=1, le=300)
    what_exclude: list[str] = Field(default_factory=list)
    rationale: str = ""


class Posting(BaseModel):
    """Normalized job posting returned from Adzuna."""

    id: str
    title: str
    company: str = "Unknown"
    location: str = ""
    created: str = ""
    description: str = ""
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    salary_is_predicted: bool = False
    currency: Optional[str] = None
    redirect_url: Optional[str] = None
    category: Optional[str] = None


class PostingExtraction(BaseModel):
    """Per-posting LLM extraction for relevance and normalized skill mentions."""

    posting_id: str
    is_relevant: bool
    relevance_reason: str = ""
    skills: list[str] = Field(default_factory=list)


class BatchExtractionResult(BaseModel):
    """Structured wrapper for extracting a batch of postings in one LLM call."""

    extractions: list[PostingExtraction]


class Insight(BaseModel):
    """Single evidence-backed market insight with confidence and posting trace."""

    dimension: Literal["demand", "compensation", "skills"]
    finding: str
    confidence: Literal["High", "Medium", "Low"]
    posting_count: int = Field(ge=0)
    posting_ids: list[str] = Field(default_factory=list)


class SalaryBand(BaseModel):
    """Normalized compensation statistics computed in Python."""

    currency: str
    period: Literal["annual", "monthly", "hourly"] = "annual"
    min_disclosed: Optional[float] = None
    p25: Optional[float] = None
    median: Optional[float] = None
    p75: Optional[float] = None
    max_disclosed: Optional[float] = None
    disclosed_count: int = Field(default=0, ge=0)
    disclosed_share: float = Field(default=0.0, ge=0.0, le=1.0)


class EmployerCount(BaseModel):
    """Employer posting count."""

    name: str
    count: int = Field(ge=0)


class SkillCount(BaseModel):
    """Normalized skill mention count (counted once per posting)."""

    skill: str
    count: int = Field(ge=0)
    share: float = Field(default=0.0, ge=0.0, le=1.0)
    posting_ids: list[str] = Field(default_factory=list)


class MarketStats(BaseModel):
    """Deterministic market metrics computed in Python from relevant postings."""

    total_fetched: int = Field(default=0, ge=0)
    relevant_count: int = Field(default=0, ge=0)
    relevant_share: float = Field(default=0.0, ge=0.0, le=1.0)
    estimated_relevant_market: Optional[int] = Field(default=None, ge=0)
    market_estimate_note: str = ""
    recency_last_7_days: int = Field(default=0, ge=0)
    recency_share_7d: float = Field(default=0.0, ge=0.0, le=1.0)
    recency_last_14_days: int = Field(default=0, ge=0)
    recency_share_14d: float = Field(default=0.0, ge=0.0, le=1.0)
    recency_last_30_days: int = Field(default=0, ge=0)
    recency_share_30d: float = Field(default=0.0, ge=0.0, le=1.0)
    distinct_employers: int = Field(default=0, ge=0)
    top_employers: list[EmployerCount] = Field(default_factory=list)
    salary_band: Optional[SalaryBand] = None
    salary_band_reason: str = ""
    salary_disclosed_count: int = Field(default=0, ge=0)
    salary_disclosed_share: float = Field(default=0.0, ge=0.0, le=1.0)
    salary_posting_ids: list[str] = Field(default_factory=list)
    relevant_posting_ids: list[str] = Field(default_factory=list)
    top_skills: list[SkillCount] = Field(default_factory=list)
    confidence_by_dimension: dict[str, Literal["High", "Medium", "Low"]] = Field(default_factory=dict)
    outlook: Optional[Outlook] = None


class Recommendations(BaseModel):
    """Actionable recommendations for the client hiring team."""

    job_title: str
    salary_band: Optional[SalaryBand] = None
    salary_band_note: str = ""
    top_skills: list[str] = Field(default_factory=list)


class Outlook(BaseModel):
    """Overall hiring market outlook."""

    rating: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str


class RunNotes(BaseModel):
    """Audit trail of clarification, postings analysed, and assumptions."""

    questions_asked: list[str] = Field(default_factory=list)
    answers_given: dict[str, str] = Field(default_factory=dict)
    postings_fetched: int = Field(default=0, ge=0)
    postings_analysed: int = Field(default=0, ge=0)
    broaden_steps: list[dict[str, object]] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Final structured Talent Market Brief."""

    request: HiringRequest
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    outlook: Outlook
    run_notes: RunNotes
