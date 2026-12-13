"""LangGraph StateGraph wiring for Talent Market Scout."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from scout.nodes import (
    ask_user,
    assess_clarity,
    broaden,
    compute_stats,
    evaluate_coverage,
    extract_batch,
    fetch,
    generate_brief,
    intake,
    plan_search,
    route_after_clarity,
    route_after_extract,
    route_after_fetch,
)
from scout.state import ScoutState


def build_graph(checkpointer: Any = None):
    """Build and compile the Talent Market Scout StateGraph."""
    builder = StateGraph(ScoutState)

    builder.add_node("intake", intake)
    builder.add_node("assess_clarity", assess_clarity)
    builder.add_node("ask_user", ask_user)
    builder.add_node("plan_search", plan_search)
    builder.add_node("fetch", fetch)
    builder.add_node("extract_batch", extract_batch)
    builder.add_node("evaluate_coverage", evaluate_coverage)
    builder.add_node("broaden", broaden)
    builder.add_node("compute_stats", compute_stats)
    builder.add_node("generate_brief", generate_brief)

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "assess_clarity")
    builder.add_conditional_edges(
        "assess_clarity",
        route_after_clarity,
        {"ask_user": "ask_user", "plan_search": "plan_search"},
    )
    builder.add_edge("ask_user", "assess_clarity")
    builder.add_edge("plan_search", "fetch")
    builder.add_conditional_edges(
        "fetch",
        route_after_fetch,
        ["extract_batch", "evaluate_coverage"],
    )
    builder.add_edge("extract_batch", "evaluate_coverage")
    builder.add_conditional_edges(
        "evaluate_coverage",
        route_after_extract,
        {"broaden": "broaden", "compute_stats": "compute_stats"},
    )
    builder.add_edge("broaden", "fetch")
    builder.add_edge("compute_stats", "generate_brief")
    builder.add_edge("generate_brief", END)

    allowed_modules = [
        ("scout.schemas", name)
        for name in (
            "HiringRequest",
            "ClarityCheck",
            "SearchPlan",
            "Posting",
            "PostingExtraction",
            "BatchExtractionResult",
            "Insight",
            "SalaryBand",
            "EmployerCount",
            "SkillCount",
            "MarketStats",
            "Recommendations",
            "Outlook",
            "RunNotes",
            "MarketBrief",
        )
    ]
    default_checkpointer = MemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=allowed_modules))
    return builder.compile(checkpointer=checkpointer or default_checkpointer)
