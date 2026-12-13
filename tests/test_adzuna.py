"""Mocked unit tests for Adzuna Jobs API client, rate limiter, dedup, and @tool."""

from __future__ import annotations

import httpx
import pytest

from scout.tools.adzuna import (
    RateLimiter,
    clear_adzuna_cache,
    dedupe_postings,
    fetch_adzuna_page,
    search_jobs,
)


@pytest.fixture(autouse=True)
def _reset_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_adzuna_cache()
    monkeypatch.setenv("ADZUNA_APP_ID", "test_id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test_key")


def _make_response(status: int, json_body: dict | None = None) -> httpx.Response:
    req = httpx.Request("GET", "https://api.adzuna.com/v1/api/jobs/in/search/1")
    return httpx.Response(status_code=status, json=json_body or {}, request=req)


def test_429_retries_then_succeeds() -> None:
    calls = 0
    sleeps: list[float] = []

    def fake_get(url: str, params: dict, timeout: float) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls < 3:
            return _make_response(429)
        return _make_response(200, {"count": 1, "results": [{"id": "1", "title": "Data Analyst"}]})

    res = fetch_adzuna_page(
        "Data Analyst",
        "in",
        "Bangalore",
        http_get=fake_get,
        rate_limiter=RateLimiter(25, 250),
        sleeper=sleeps.append,
    )
    assert calls == 3
    assert len(sleeps) == 2
    assert res["error"] is None
    assert len(res["postings"]) == 1


def test_timeout_retries_and_exhausts() -> None:
    calls = 0
    sleeps: list[float] = []

    def fake_get(url: str, params: dict, timeout: float) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("timed out")

    res = fetch_adzuna_page(
        "Data Analyst",
        "in",
        http_get=fake_get,
        rate_limiter=RateLimiter(25, 250),
        sleeper=sleeps.append,
    )
    assert calls == 4  # initial + 3 retries
    assert len(sleeps) == 3
    assert res["postings"] == []
    assert "ReadTimeout" in res["error"]


def test_500_retries_and_exhausts() -> None:
    calls = 0
    sleeps: list[float] = []

    def fake_get(url: str, params: dict, timeout: float) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _make_response(503)

    res = fetch_adzuna_page(
        "Data Analyst",
        "us",
        http_get=fake_get,
        rate_limiter=RateLimiter(25, 250),
        sleeper=sleeps.append,
    )
    assert calls == 4
    assert len(sleeps) == 3
    assert "503" in res["error"]


def test_401_no_retry() -> None:
    calls = 0
    sleeps: list[float] = []

    def fake_get(url: str, params: dict, timeout: float) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _make_response(401)

    res = fetch_adzuna_page(
        "Data Analyst",
        "us",
        http_get=fake_get,
        rate_limiter=RateLimiter(25, 250),
        sleeper=sleeps.append,
    )
    assert calls == 1
    assert sleeps == []
    assert "401" in res["error"]


def test_empty_result_and_unsupported_country() -> None:
    def fake_get(url: str, params: dict, timeout: float) -> httpx.Response:
        return _make_response(200, {"count": 0, "results": []})

    res_empty = fetch_adzuna_page(
        "Underwater Basket Weaver",
        "in",
        http_get=fake_get,
        rate_limiter=RateLimiter(25, 250),
    )
    assert res_empty["error"] is None
    assert res_empty["total_count"] == 0
    assert res_empty["postings"] == []

    res_bad_country = fetch_adzuna_page("Data Analyst", "xx")
    assert res_bad_country["error"] is not None
    assert "Unsupported" in res_bad_country["error"]


def test_missing_fields_and_string_salary_is_predicted() -> None:
    def fake_get(url: str, params: dict, timeout: float) -> httpx.Response:
        return _make_response(
            200,
            {
                "count": 2,
                "results": [
                    {"id": 101, "title": "Analyst", "salary_is_predicted": "1", "salary_min": "500000"},
                    {"id": "102", "company": None, "location": None, "salary_is_predicted": "0"},
                ],
            },
        )

    res = fetch_adzuna_page("Analyst", "in", http_get=fake_get, rate_limiter=RateLimiter(25, 250))
    assert len(res["postings"]) == 2
    p1, p2 = res["postings"]
    assert p1.id == "101"
    assert p1.salary_is_predicted is True
    assert p1.salary_min == 500000.0
    assert p1.company == "Unknown"
    assert p2.title == "Untitled"
    assert p2.salary_is_predicted is False


def test_duplicates_removed_by_id_and_normalized_signature() -> None:
    def fake_get(url: str, params: dict, timeout: float) -> httpx.Response:
        return _make_response(
            200,
            {
                "count": 3,
                "results": [
                    {"id": "1", "title": "Data Analyst", "company": {"display_name": "Acme"}, "location": {"display_name": "Bangalore"}},
                    {"id": "1", "title": "Data Analyst", "company": {"display_name": "Acme"}, "location": {"display_name": "Bangalore"}},
                    {"id": "2", "title": "  data   analyst ", "company": {"display_name": "ACME"}, "location": {"display_name": "bangalore"}},
                ],
            },
        )

    res = fetch_adzuna_page("Data Analyst", "in", http_get=fake_get, rate_limiter=RateLimiter(25, 250))
    assert len(res["postings"]) == 1
    assert len(dedupe_postings(res["postings"])) == 1


def test_search_jobs_tool_returns_content_and_artifact(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_fetch(**kwargs: object) -> dict:
        return {"postings": [], "total_count": 0, "error": None}

    monkeypatch.setattr("scout.tools.adzuna.fetch_adzuna_page", lambda **kw: fake_fetch(**kw))
    msg = search_jobs.invoke(
        {
            "name": "search_jobs",
            "args": {"title": "Data Analyst", "country": "in", "where": "Bangalore"},
            "id": "call_1",
            "type": "tool_call",
        }
    )
    assert "Found 0 postings" in msg.content
    assert msg.artifact["total_count"] == 0


def test_failed_responses_are_not_cached() -> None:
    calls = 0

    def fake_get(url: str, params: dict, timeout: float) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return _make_response(401)
        return _make_response(200, {"count": 1, "results": [{"id": "99", "title": "Nurse"}]})

    res1 = fetch_adzuna_page("Nurse", "in", "Pune", http_get=fake_get, rate_limiter=RateLimiter(25, 250))
    assert res1["error"] is not None
    res2 = fetch_adzuna_page("Nurse", "in", "Pune", http_get=fake_get, rate_limiter=RateLimiter(25, 250))
    assert res2["error"] is None
    assert len(res2["postings"]) == 1
    assert calls == 2
