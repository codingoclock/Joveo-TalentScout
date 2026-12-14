"""Graph integration tests with mocked LLM and Adzuna API."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage
from langgraph.types import Command

from scout.graph import build_graph
from scout.schemas import (
    BatchExtractionResult,
    ClarityCheck,
    HiringRequest,
    Posting,
    PostingExtraction,
    SearchPlan,
)
from scout.nodes import _TitleExpansion


def _make_posting(pid: str, title: str = "Data Analyst") -> Posting:
    return Posting(
        id=pid,
        title=f"{title} {pid}",
        company=f"Company {pid}",
        location="Bangalore",
        created="2026-12-01T00:00:00Z",
        description="SQL Python Tableau",
    )


def test_clear_request_skips_pause(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_invoke_structured(schema: type, prompt: Any, **kwargs: Any) -> Any:
        if schema is HiringRequest:
            return HiringRequest(
                raw_request="Data Analyst, Bangalore",
                role="Data Analyst",
                location="Bangalore",
                country_code="in",
                currency="INR",
            )
        if schema is ClarityCheck:
            return ClarityCheck(is_ambiguous=False, reason="Clear role and city.", questions=[])
        if schema is SearchPlan:
            return SearchPlan(title_variants=["Data Analyst"], location="Bangalore", country_code="in")
        if schema is BatchExtractionResult:
            return BatchExtractionResult(
                extractions=[
                    PostingExtraction(posting_id=str(i), is_relevant=True, skills=["SQL"])
                    for i in range(35)
                ]
            )
        raise AssertionError(f"Unexpected schema: {schema}")

    postings = [_make_posting(str(i)) for i in range(35)]

    class FakeModel:
        def bind_tools(self, tools: list) -> "FakeModel":
            return self

        def invoke(self, messages: Any) -> AIMessage:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {"title": "Data Analyst", "country": "in", "where": "Bangalore", "page": 1},
                        "id": "tc_1",
                        "type": "tool_call",
                    }
                ],
            )

    monkeypatch.setattr("scout.nodes.invoke_structured", fake_invoke_structured)
    monkeypatch.setattr("scout.brief.invoke_structured", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("mocked")))
    monkeypatch.setattr("scout.nodes.get_chat_model", lambda *a, **kw: FakeModel())
    monkeypatch.setattr(
        "scout.tools.adzuna.fetch_adzuna_page",
        lambda **kw: {"postings": postings, "total_count": 35, "error": None},
    )

    graph = build_graph()
    result = graph.invoke({"raw_request": "Data Analyst, Bangalore"}, config={"configurable": {"thread_id": "t-clear"}})
    assert "__interrupt__" not in result
    assert result["clarify_rounds"] == 0
    assert len(result["relevant_postings"]) == 35
    assert result["broaden_count"] == 0


def test_ambiguous_request_pauses_and_resumes_same_thread(monkeypatch: pytest.MonkeyPatch) -> None:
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
                raw_request="Engineer, Texas",
                role="Engineer",
                location="Texas",
                country_code="us",
                currency="USD",
            )
        if schema is ClarityCheck:
            clarity_calls += 1
            if clarity_calls == 1:
                return ClarityCheck(
                    is_ambiguous=True,
                    reason="Generic role and state-level location.",
                    questions=["Which engineering discipline?", "Which city in Texas?"],
                )
            return ClarityCheck(is_ambiguous=False, reason="Clarified.", questions=[])
        if schema is SearchPlan:
            return SearchPlan(title_variants=["Software Engineer"], location="Austin, TX", country_code="us")
        if schema is BatchExtractionResult:
            return BatchExtractionResult(
                extractions=[
                    PostingExtraction(posting_id=str(i), is_relevant=True, skills=["Python"])
                    for i in range(35)
                ]
            )
        raise AssertionError(f"Unexpected schema: {schema}")

    postings = [_make_posting(str(i), "Software Engineer") for i in range(35)]

    class FakeModel:
        def bind_tools(self, tools: list) -> "FakeModel":
            return self

        def invoke(self, messages: Any) -> AIMessage:
            return AIMessage(content="")  # triggers direct fallback cleanly

    monkeypatch.setattr("scout.nodes.invoke_structured", fake_invoke_structured)
    monkeypatch.setattr("scout.brief.invoke_structured", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("mocked")))
    monkeypatch.setattr("scout.nodes.get_chat_model", lambda *a, **kw: FakeModel())
    monkeypatch.setattr(
        "scout.tools.adzuna.fetch_adzuna_page",
        lambda **kw: {"postings": postings, "total_count": 35, "error": None},
    )

    graph = build_graph()
    cfg = {"configurable": {"thread_id": "t-ambig"}}
    paused = graph.invoke({"raw_request": "Engineer, Texas"}, config=cfg)
    assert "__interrupt__" in paused
    assert len(paused["__interrupt__"][0].value["questions"]) == 2

    resumed = graph.invoke(
        Command(resume={"Which engineering discipline?": "Software", "Which city in Texas?": "Austin"}),
        config=cfg,
    )
    assert "__interrupt__" not in resumed
    assert resumed["clarify_rounds"] == 1
    assert resumed["hiring_request"].role == "Software Engineer"
    assert len(resumed["relevant_postings"]) == 35


def test_vague_answer_hits_max_clarify_rounds_and_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_invoke_structured(schema: type, prompt: Any, **kwargs: Any) -> Any:
        if schema is HiringRequest:
            return HiringRequest(raw_request="Engineer", role="Engineer", location="", country_code="us", currency="USD")
        if schema is ClarityCheck:
            return ClarityCheck(is_ambiguous=True, reason="Still vague", questions=["Which discipline?"])
        if schema is SearchPlan:
            return SearchPlan(title_variants=["Software Engineer"], location="United States", country_code="us")
        if schema is BatchExtractionResult:
            return BatchExtractionResult(
                extractions=[PostingExtraction(posting_id=str(i), is_relevant=True) for i in range(35)]
            )
        raise AssertionError(f"Unexpected schema: {schema}")

    postings = [_make_posting(str(i), "Software Engineer") for i in range(35)]
    monkeypatch.setattr("scout.nodes.invoke_structured", fake_invoke_structured)
    monkeypatch.setattr("scout.brief.invoke_structured", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("mocked")))
    monkeypatch.setattr("scout.nodes.get_chat_model", lambda *a, **kw: MagicMock(side_effect=RuntimeError("skip")))
    monkeypatch.setattr(
        "scout.tools.adzuna.fetch_adzuna_page",
        lambda **kw: {"postings": postings, "total_count": 35, "error": None},
    )

    graph = build_graph()
    cfg = {"configurable": {"thread_id": "t-vague"}}
    r1 = graph.invoke({"raw_request": "Engineer"}, config=cfg)
    assert "__interrupt__" in r1
    r2 = graph.invoke(Command(resume={"Which discipline?": "anything"}), config=cfg)
    assert "__interrupt__" in r2
    r3 = graph.invoke(Command(resume={"Which discipline?": "not sure"}), config=cfg)
    assert "__interrupt__" not in r3
    assert r3["clarify_rounds"] == 2
    assert r3["hiring_request"].role == "Software Engineer"
    assert any("MAX_CLARIFY_ROUNDS" in a for a in r3["assumptions"])


def test_broaden_stops_at_exactly_two(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_invoke_structured(schema: type, prompt: Any, **kwargs: Any) -> Any:
        if schema is HiringRequest:
            return HiringRequest(raw_request="Niche Role, Smalltown", role="Niche Role", location="Smalltown", country_code="us")
        if schema is ClarityCheck:
            return ClarityCheck(is_ambiguous=False, reason="Clear", questions=[])
        if schema is SearchPlan:
            return SearchPlan(title_variants=["Niche Role"], location="Smalltown", country_code="us")
        if schema is _TitleExpansion:
            return _TitleExpansion(variants=["Niche Role", "Specialist"])
        if schema is BatchExtractionResult:
            return BatchExtractionResult(extractions=[])
        raise AssertionError(f"Unexpected schema: {schema}")

    fetch_counter = 0

    def fake_fetch(**kw: Any) -> dict:
        nonlocal fetch_counter
        fetch_counter += 1
        return {"postings": [_make_posting(f"p-{fetch_counter}")], "total_count": 1, "error": None}

    monkeypatch.setattr("scout.nodes.invoke_structured", fake_invoke_structured)
    monkeypatch.setattr("scout.brief.invoke_structured", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("mocked")))
    monkeypatch.setattr("scout.nodes.get_chat_model", lambda *a, **kw: MagicMock())
    monkeypatch.setattr("scout.tools.adzuna.fetch_adzuna_page", fake_fetch)

    graph = build_graph()
    res = graph.invoke({"raw_request": "Niche Role, Smalltown"}, config={"configurable": {"thread_id": "t-broaden"}})
    assert res["broaden_count"] == 2
    assert len(res["search_log"]) >= 3
    assert res["metrics"].relevant_count == 0


def test_250_postings_batch_no_duplicates_and_reject_unknown_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    postings_250 = [_make_posting(f"id-{i}") for i in range(250)]

    def fake_invoke_structured(schema: type, prompt: Any, **kwargs: Any) -> Any:
        if schema is HiringRequest:
            return HiringRequest(raw_request="Data Analyst, Bangalore", role="Data Analyst", location="Bangalore", country_code="in")
        if schema is ClarityCheck:
            return ClarityCheck(is_ambiguous=False, reason="Clear", questions=[])
        if schema is SearchPlan:
            return SearchPlan(title_variants=["Data Analyst"], location="Bangalore", country_code="in")
        if schema is BatchExtractionResult:
            # Parse ids present in prompt and also inject an unknown id
            import re

            ids = re.findall(r"- id=(id-\d+)", prompt)
            exts = [PostingExtraction(posting_id=pid, is_relevant=True, skills=["SQL"]) for pid in ids]
            exts.append(PostingExtraction(posting_id="unknown-hallucinated-id", is_relevant=True, skills=["Fake"]))
            return BatchExtractionResult(extractions=exts)
        raise AssertionError(f"Unexpected schema: {schema}")

    def fake_fetch(**kw: Any) -> dict:
        page = kw.get("page", 1)
        start = (page - 1) * 50
        chunk = postings_250[start : start + 50]
        return {"postings": chunk, "total_count": 250, "error": None}

    class FakeModel:
        def bind_tools(self, tools: list) -> "FakeModel":
            return self

        def invoke(self, messages: Any) -> AIMessage:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {"title": "Data Analyst", "country": "in", "where": "Bangalore", "page": p},
                        "id": f"tc_{p}",
                        "type": "tool_call",
                    }
                    for p in range(1, 6)
                ],
            )

    monkeypatch.setattr("scout.nodes.invoke_structured", fake_invoke_structured)
    monkeypatch.setattr("scout.brief.invoke_structured", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("mocked")))
    monkeypatch.setattr("scout.nodes.get_chat_model", lambda *a, **kw: FakeModel())
    monkeypatch.setattr("scout.tools.adzuna.fetch_adzuna_page", fake_fetch)

    graph = build_graph()
    res = graph.invoke(
        {"raw_request": "Data Analyst, Bangalore"},
        config={"configurable": {"thread_id": "t-250"}, "max_concurrency": 4},
    )
    extracted_ids = [e.posting_id for e in res["batch_extractions"]]
    assert "unknown-hallucinated-id" not in extracted_ids
    assert len(extracted_ids) == 250
    assert len(set(extracted_ids)) == 250
    assert res["metrics"].relevant_count == 250


def test_api_failure_does_not_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_invoke_structured(schema: type, prompt: Any, **kwargs: Any) -> Any:
        if schema is HiringRequest:
            return HiringRequest(raw_request="Data Analyst, Bangalore", role="Data Analyst", location="Bangalore", country_code="in")
        if schema is ClarityCheck:
            return ClarityCheck(is_ambiguous=False, reason="Clear", questions=[])
        if schema is SearchPlan:
            return SearchPlan(title_variants=["Data Analyst"], location="Bangalore", country_code="in")
        if schema is _TitleExpansion:
            return _TitleExpansion(variants=["Data Analyst"])
        raise AssertionError(f"Unexpected schema: {schema}")

    monkeypatch.setattr("scout.nodes.invoke_structured", fake_invoke_structured)
    monkeypatch.setattr("scout.brief.invoke_structured", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("mocked")))
    monkeypatch.setattr("scout.nodes.get_chat_model", lambda *a, **kw: MagicMock(side_effect=RuntimeError("LLM down")))
    monkeypatch.setattr(
        "scout.tools.adzuna.fetch_adzuna_page",
        lambda **kw: {"postings": [], "total_count": None, "error": "Adzuna API HTTP 500"},
    )

    graph = build_graph()
    res = graph.invoke({"raw_request": "Data Analyst, Bangalore"}, config={"configurable": {"thread_id": "t-fail"}})
    assert res["broaden_count"] == 2
    assert res["metrics"].relevant_count == 0
    assert any("Zero relevant postings" in a for a in res["assumptions"])
    assert res["brief"].outlook.rating == "Hard to fill"
    assert res["brief"].outlook.reason.startswith("Provisional:")


def test_every_title_variant_searched_and_python_paginates(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_invoke_structured(schema: type, prompt: Any, **kwargs: Any) -> Any:
        if schema is HiringRequest:
            return HiringRequest(raw_request="Data Analyst, Bangalore", role="Data Analyst", location="Bangalore", country_code="in")
        if schema is ClarityCheck:
            return ClarityCheck(is_ambiguous=False, reason="Clear", questions=[])
        if schema is SearchPlan:
            return SearchPlan(
                title_variants=["Data Analyst", "BI Analyst"],
                location="Bangalore",
                country_code="in",
                target_postings=120,
            )
        if schema is BatchExtractionResult:
            import re

            ids = re.findall(r"- id=(p-\S+)", prompt)
            return BatchExtractionResult(
                extractions=[PostingExtraction(posting_id=pid, is_relevant=True, skills=["SQL"]) for pid in ids]
            )
        raise AssertionError(f"Unexpected schema: {schema}")

    class FakeModel:
        def bind_tools(self, tools: list) -> "FakeModel":
            return self

        def invoke(self, messages: Any) -> AIMessage:
            # LLM only calls page 1 for "Data Analyst", skipping "BI Analyst" and page 2+
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {"title": "Data Analyst", "country": "in", "where": "Bangalore", "page": 1},
                        "id": "tc_1",
                        "type": "tool_call",
                    }
                ],
            )

    def fake_fetch(**kw: Any) -> dict:
        title = kw["title"]
        page = kw["page"]
        if title == "Data Analyst" and page <= 2:
            batch = [_make_posting(f"p-da-{page}-{i}") for i in range(50)]
            return {"postings": batch, "total_count": 100, "error": None}
        if title == "BI Analyst" and page == 1:
            batch = [_make_posting(f"p-bi-1-{i}") for i in range(30)]
            return {"postings": batch, "total_count": 30, "error": None}
        return {"postings": [], "total_count": 0, "error": None}

    monkeypatch.setattr("scout.nodes.invoke_structured", fake_invoke_structured)
    monkeypatch.setattr("scout.brief.invoke_structured", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("mocked")))
    monkeypatch.setattr("scout.nodes.get_chat_model", lambda *a, **kw: FakeModel())
    monkeypatch.setattr("scout.tools.adzuna.fetch_adzuna_page", fake_fetch)

    graph = build_graph()
    res = graph.invoke({"raw_request": "Data Analyst, Bangalore"}, config={"configurable": {"thread_id": "t-variants"}})
    modes = [e.get("mode") for e in res["search_log"]]
    searched_titles = {e["args"]["title"] for e in res["search_log"] if "args" in e}
    assert "Data Analyst" in searched_titles
    assert "BI Analyst" in searched_titles
    assert "python_variant_completion" in modes
    assert "python_pagination" in modes
    assert len(res["raw_postings"]) >= 120


def test_optional_plan_approval_interrupt_and_edit(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_invoke_structured(schema: type, prompt: Any, **kwargs: Any) -> Any:
        if schema is HiringRequest:
            return HiringRequest(raw_request="Data Analyst, Bangalore", role="Data Analyst", location="Bangalore", country_code="in", currency="INR")
        if schema is ClarityCheck:
            return ClarityCheck(is_ambiguous=False, reason="Clear", questions=[])
        if schema is SearchPlan:
            return SearchPlan(title_variants=["Data Analyst"], location="Bangalore", country_code="in")
        if schema is BatchExtractionResult:
            return BatchExtractionResult(extractions=[PostingExtraction(posting_id="1", is_relevant=True, skills=["SQL"])])
        raise AssertionError(f"Unexpected schema: {schema}")

    monkeypatch.setattr("scout.nodes.invoke_structured", fake_invoke_structured)
    monkeypatch.setattr("scout.brief.invoke_structured", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("mocked")))
    monkeypatch.setattr("scout.nodes.get_chat_model", lambda *a, **kw: MagicMock(side_effect=RuntimeError("direct")))
    monkeypatch.setattr(
        "scout.tools.adzuna.fetch_adzuna_page",
        lambda **kw: {"postings": [_make_posting("1")], "total_count": 1, "error": None},
    )

    graph = build_graph()
    cfg = {"configurable": {"thread_id": "t-plan-edit"}}
    paused = graph.invoke(
        {"raw_request": "Data Analyst, Bangalore", "enable_plan_approval": True},
        config=cfg,
    )
    assert "__interrupt__" in paused
    assert paused["__interrupt__"][0].value["type"] == "plan_approval"

    resumed = graph.invoke(
        Command(resume={"title_variants": ["Senior Data Analyst"], "location": "Bengaluru", "max_days_old": 45}),
        config=cfg,
    )
    assert "__interrupt__" not in resumed
    assert resumed["search_plan"].title_variants == ["Senior Data Analyst"]
    assert resumed["search_log"][0]["args"]["where"] == "Bengaluru"


def test_persistent_sqlite_store_remembers_currency(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from scout.graph import create_persistent_store

    db_file = str(tmp_path / "prefs.db")
    store1 = create_persistent_store(db_file)

    def fake_invoke_structured(schema: type, prompt: Any, **kwargs: Any) -> Any:
        if schema is HiringRequest:
            return HiringRequest(raw_request="Data Analyst", role="Data Analyst", location="Remote", country_code="xx", currency="")
        if schema is ClarityCheck:
            return ClarityCheck(is_ambiguous=False, reason="Clear", questions=[])
        if schema is SearchPlan:
            return SearchPlan(title_variants=["Data Analyst"], location="Remote", country_code="us")
        if schema is BatchExtractionResult:
            return BatchExtractionResult(extractions=[])
        raise AssertionError(f"Unexpected schema: {schema}")

    monkeypatch.setattr("scout.nodes.invoke_structured", fake_invoke_structured)
    monkeypatch.setattr("scout.brief.invoke_structured", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("mocked")))
    monkeypatch.setattr("scout.nodes.get_chat_model", lambda *a, **kw: MagicMock(side_effect=RuntimeError("direct")))
    monkeypatch.setattr("scout.tools.adzuna.fetch_adzuna_page", lambda **kw: {"postings": [], "total_count": 0, "error": None})

    store1.put(("preferences", "u1"), "currency", {"currency": "EUR"})
    store2 = create_persistent_store(db_file)
    graph = build_graph(store=store2)
    res = graph.invoke({"raw_request": "Data Analyst"}, config={"configurable": {"thread_id": "t-store", "user_id": "u1"}})
    assert res["hiring_request"].currency == "EUR"


def test_optional_details_affect_search_and_extraction(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_prompts: list[str] = []

    def fake_invoke_structured(schema: type, prompt: Any, **kwargs: Any) -> Any:
        captured_prompts.append(str(prompt))
        if schema is HiringRequest:
            return HiringRequest(
                raw_request="Senior Data Analyst, Bangalore, remote, GBP",
                role="Data Analyst",
                location="Bangalore",
                country_code="in",
                seniority="Senior",
                work_mode="remote",
                currency="GBP",
            )
        if schema is ClarityCheck:
            return ClarityCheck(is_ambiguous=False, reason="Clear", questions=[])
        if schema is SearchPlan:
            return SearchPlan(title_variants=["Senior Data Analyst remote"], location="Bangalore", country_code="in")
        if schema is BatchExtractionResult:
            return BatchExtractionResult(extractions=[PostingExtraction(posting_id="1", is_relevant=True, skills=["SQL"])])
        raise AssertionError(f"Unexpected schema: {schema}")

    monkeypatch.setattr("scout.nodes.invoke_structured", fake_invoke_structured)
    monkeypatch.setattr("scout.brief.invoke_structured", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("mocked")))
    monkeypatch.setattr("scout.nodes.get_chat_model", lambda *a, **kw: MagicMock(side_effect=RuntimeError("direct")))
    monkeypatch.setattr(
        "scout.tools.adzuna.fetch_adzuna_page",
        lambda **kw: {
            "postings": [Posting(id="1", title="Senior Data Analyst", company="Acme", salary_min=1_200_000, salary_max=1_200_000, currency="INR")],
            "total_count": 1,
            "error": None,
        },
    )

    graph = build_graph()
    res = graph.invoke(
        {"raw_request": "Senior Data Analyst, Bangalore, remote, GBP"},
        config={"configurable": {"thread_id": "t-opt"}},
    )
    assert any("seniority='Senior'" in p and "work_mode='remote'" in p for p in captured_prompts)
    assert any("country_code='in'" in p and "explicitly states the actual work is abroad" in p for p in captured_prompts)
    assert res["brief"].request.currency == "GBP"
    assert any("Converted INR->GBP" in a for a in res["assumptions"])


def test_broaden_overrides_stale_llm_where_and_max_days_old(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_invoke_structured(schema: type, prompt: Any, **kwargs: Any) -> Any:
        if schema is HiringRequest:
            return HiringRequest(raw_request="Rust, Mysore", role="Rust", location="Mysore", country_code="in", currency="INR")
        if schema is ClarityCheck:
            return ClarityCheck(is_ambiguous=False, reason="Clear", questions=[])
        if schema is SearchPlan:
            return SearchPlan(title_variants=["Rust"], location="Mysore", country_code="in", max_days_old=30)
        if schema is _TitleExpansion:
            return _TitleExpansion(variants=["Rust"])
        if schema is BatchExtractionResult:
            return BatchExtractionResult(extractions=[])
        raise AssertionError(f"Unexpected schema: {schema}")

    seen_api_calls: list[dict[str, Any]] = []

    class StaleCityModel:
        def bind_tools(self, tools: list) -> "StaleCityModel":
            return self

        def invoke(self, messages: Any) -> AIMessage:
            # Always returns stale where="Mysore" and max_days_old=30 even after broadening!
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {"title": "Rust", "country": "in", "where": "Mysore", "max_days_old": 30, "page": 1},
                        "id": "tc_stale",
                        "type": "tool_call",
                    }
                ],
            )

    def fake_fetch(**kw: Any) -> dict:
        seen_api_calls.append(dict(kw))
        return {"postings": [], "total_count": 0, "error": None}

    monkeypatch.setattr("scout.nodes.invoke_structured", fake_invoke_structured)
    monkeypatch.setattr("scout.brief.invoke_structured", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("mocked")))
    monkeypatch.setattr("scout.nodes.get_chat_model", lambda *a, **kw: StaleCityModel())
    monkeypatch.setattr("scout.tools.adzuna.fetch_adzuna_page", fake_fetch)

    graph = build_graph()
    res = graph.invoke({"raw_request": "Rust, Mysore"}, config={"configurable": {"thread_id": "t-stale-where"}})

    step1_logs = [e for e in res["search_log"] if e.get("broaden_step") == 1 and "args" in e]
    step2_logs = [e for e in res["search_log"] if e.get("broaden_step") == 2 and "args" in e]
    assert step1_logs and all(e["args"]["max_days_old"] == 60 for e in step1_logs)
    assert step2_logs and all(e["args"]["where"] == "" and e["args"]["max_days_old"] == 60 for e in step2_logs)
    # Verify actual API calls received overridden values too (not stale Mysore)
    assert any(c["where"] == "" and c["max_days_old"] == 60 for c in seen_api_calls)


def test_specialism_required_for_rust_but_general_roles_unchanged() -> None:
    from scout.nodes import extract_batch

    p_rust = Posting(id="1", title="Embedded Engineer", company="A", description="Build firmware in Rust and C.")
    p_no_rust = Posting(id="2", title="Embedded Software Engineer", company="B", description="Build firmware in C and Python.")

    # Mock invoke_structured to return both as relevant; specialism guard must reject p_no_rust for Rust role
    import scout.nodes as nodes_mod

    orig = nodes_mod.invoke_structured
    nodes_mod.invoke_structured = lambda schema, prompt, **kw: BatchExtractionResult(
        extractions=[
            PostingExtraction(posting_id="1", is_relevant=True, skills=["Rust", "C"]),
            PostingExtraction(posting_id="2", is_relevant=True, skills=["C", "Python"]),
        ]
    )
    try:
        out_rust = extract_batch({"batch": [p_rust, p_no_rust], "role": "Rust Embedded Engineer", "location": "India", "country_code": "in"})
        by_id = {e.posting_id: e for e in out_rust["batch_extractions"]}
        assert by_id["1"].is_relevant is True
        assert by_id["2"].is_relevant is False

        # General role ("Nurse" / "Data Analyst") must NOT trigger specialism filtering
        out_gen = extract_batch({"batch": [p_rust, p_no_rust], "role": "Data Analyst", "location": "Bangalore", "country_code": "in"})
        assert all(e.is_relevant for e in out_gen["batch_extractions"])
    finally:
        nodes_mod.invoke_structured = orig
