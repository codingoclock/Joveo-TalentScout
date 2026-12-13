"""Typed LangGraph state definition for the Talent Market Scout Agent."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Optional
from typing_extensions import TypedDict

from scout.schemas import (
    ClarityCheck,
    HiringRequest,
    MarketBrief,
    MarketStats,
    Posting,
    PostingExtraction,
    SearchPlan,
)


class ScoutState(TypedDict):
    """Full graph state passed and updated across LangGraph nodes."""

    # Intake & clarification
    raw_request: str
    enable_plan_approval: bool
    hiring_request: Optional[HiringRequest]
    clarity_check: Optional[ClarityCheck]
    clarify_rounds: int
    clarification_questions: list[str]
    clarification_answers: dict[str, str]

    # Search planning & gathering
    search_plan: Optional[SearchPlan]
    broaden_count: int
    search_log: list[dict[str, Any]]
    total_count: Optional[int]
    primary_total_count: Optional[int]
    primary_posting_ids: list[str]
    raw_postings: list[Posting]

    # Analysis (batch_extractions uses operator.add for parallel Send map-reduce)
    batch_extractions: Annotated[list[PostingExtraction], operator.add]
    relevant_postings: list[Posting]
    metrics: Optional[MarketStats]

    # Brief & audit trail
    brief: Optional[MarketBrief]
    brief_markdown: str
    assumptions: list[str]
    errors: Annotated[list[str], operator.add]
