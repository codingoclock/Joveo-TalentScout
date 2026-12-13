"""Adzuna Jobs API client, rate limiter, cache, deduplication, and LangChain @tool."""

from __future__ import annotations

import random
import re
import threading
import time
from collections import deque
from typing import Any, Callable

import httpx
from langchain_core.tools import tool

from scout.config import get_settings
from scout.schemas import Posting

SUPPORTED_COUNTRIES: frozenset[str] = frozenset(
    {"au", "at", "be", "br", "ca", "ch", "de", "es", "fr", "gb", "in", "it", "mx", "nl", "nz", "pl", "sg", "us", "za"}
)

LOCATION_ALIASES: dict[str, str] = {
    "bangalore": "Bengaluru",
    "bengaluru": "Bangalore",
    "mysore": "Mysuru",
    "mysuru": "Mysore",
    "bombay": "Mumbai",
    "mumbai": "Bombay",
    "madras": "Chennai",
    "calcutta": "Kolkata",
    "trivandrum": "Thiruvananthapuram",
    "cochin": "Kochi",
    "gurgaon": "Gurugram",
    "gurugram": "Gurgaon",
    "pondicherry": "Puducherry",
}

_DEDUPE_CITY_NORM: dict[str, str] = {
    "bengaluru": "bangalore",
    "mysuru": "mysore",
    "bombay": "mumbai",
    "madras": "chennai",
    "calcutta": "kolkata",
    "gurugram": "gurgaon",
}

COUNTRY_CURRENCY_MAP: dict[str, str] = {
    "au": "AUD",
    "at": "EUR",
    "be": "EUR",
    "br": "BRL",
    "ca": "CAD",
    "ch": "CHF",
    "de": "EUR",
    "es": "EUR",
    "fr": "EUR",
    "gb": "GBP",
    "in": "INR",
    "it": "EUR",
    "mx": "MXN",
    "nl": "EUR",
    "nz": "NZD",
    "pl": "PLN",
    "sg": "SGD",
    "us": "USD",
    "za": "ZAR",
}

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
RESULTS_PER_PAGE = 50
REQUEST_TIMEOUT_SECONDS = 15.0
MAX_RETRIES = 3


class RateLimiter:
    """Thread-safe sliding-window rate limiter (per-minute and per-day)."""

    def __init__(
        self,
        per_minute: int = 25,
        per_day: int = 250,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.per_minute = per_minute
        self.per_day = per_day
        self._clock = clock
        self._sleeper = sleeper
        self._minute_hits: deque[float] = deque()
        self._day_hits: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        """Block until a request slot is available or raise if daily limit is reached."""
        while True:
            wait_for = 0.0
            with self._lock:
                now = self._clock()
                while self._minute_hits and now - self._minute_hits[0] >= 60.0:
                    self._minute_hits.popleft()
                while self._day_hits and now - self._day_hits[0] >= 86400.0:
                    self._day_hits.popleft()

                if len(self._day_hits) >= self.per_day:
                    raise RuntimeError(f"Adzuna daily rate limit ({self.per_day}/day) reached.")

                if len(self._minute_hits) < self.per_minute:
                    self._minute_hits.append(now)
                    self._day_hits.append(now)
                    return

                wait_for = max(0.05, 60.0 - (now - self._minute_hits[0]))

            self._sleeper(wait_for)


_rate_limiter = RateLimiter()
_response_cache: dict[tuple[str, str, str, int, int], dict[str, Any]] = {}
_cache_lock = threading.Lock()


def clear_adzuna_cache() -> None:
    """Clear the in-memory Adzuna response cache (useful for tests)."""
    with _cache_lock:
        _response_cache.clear()


def _parse_bool_flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes"}


def _safe_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def parse_adzuna_posting(raw: dict[str, Any], country: str) -> Posting:
    """Convert a raw Adzuna job dict into a normalized Posting, tolerating missing fields."""
    company_obj = raw.get("company")
    company_name = (
        company_obj.get("display_name") if isinstance(company_obj, dict) else None
    ) or "Unknown"

    loc_obj = raw.get("location")
    loc_name = (loc_obj.get("display_name") if isinstance(loc_obj, dict) else None) or ""

    cat_obj = raw.get("category")
    cat_name = cat_obj.get("label") if isinstance(cat_obj, dict) else None

    raw_id = raw.get("id")
    posting_id = str(raw_id) if raw_id is not None else ""

    return Posting(
        id=posting_id,
        title=str(raw.get("title") or "").strip() or "Untitled",
        company=str(company_name).strip() or "Unknown",
        location=str(loc_name).strip(),
        created=str(raw.get("created") or ""),
        description=str(raw.get("description") or ""),
        salary_min=_safe_float(raw.get("salary_min")),
        salary_max=_safe_float(raw.get("salary_max")),
        salary_is_predicted=_parse_bool_flag(raw.get("salary_is_predicted")),
        currency=COUNTRY_CURRENCY_MAP.get(country.lower()),
        redirect_url=raw.get("redirect_url"),
        category=cat_name,
    )


def _normalize_location_for_dedupe(loc: str) -> str:
    norm = _normalize_text(loc)
    for alias, canon in _DEDUPE_CITY_NORM.items():
        norm = re.sub(rf"\b{re.escape(alias)}\b", canon, norm)
    return norm


def dedupe_postings(postings: list[Posting]) -> list[Posting]:
    """Deduplicate postings by id, then by normalized (title, company, location)."""
    seen_ids: set[str] = set()
    seen_sigs: set[tuple[str, str, str]] = set()
    unique: list[Posting] = []

    for p in postings:
        pid = p.id.strip()
        if pid and pid in seen_ids:
            continue
        sig = (_normalize_text(p.title), _normalize_text(p.company), _normalize_location_for_dedupe(p.location))
        if sig in seen_sigs:
            continue
        if pid:
            seen_ids.add(pid)
        seen_sigs.add(sig)
        unique.append(p)

    return unique


def fetch_adzuna_page(
    title: str,
    country: str,
    where: str = "",
    max_days_old: int = 30,
    page: int = 1,
    *,
    http_get: Callable[..., httpx.Response] | None = None,
    rate_limiter: RateLimiter | None = None,
    sleeper: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Fetch a single page from Adzuna with caching, rate limiting, and backoff."""
    country_norm = country.strip().lower()
    if country_norm not in SUPPORTED_COUNTRIES:
        return {
            "postings": [],
            "total_count": None,
            "error": f"Unsupported Adzuna country code: '{country}'. Supported: {sorted(SUPPORTED_COUNTRIES)}",
        }

    if page < 1:
        page = 1

    cache_key = (_normalize_text(title), country_norm, _normalize_text(where), int(max_days_old), int(page))
    with _cache_lock:
        if cache_key in _response_cache:
            return _response_cache[cache_key]

    settings = get_settings()
    if not settings.adzuna_app_id or not settings.adzuna_app_key:
        return {
            "postings": [],
            "total_count": None,
            "error": "ADZUNA_APP_ID or ADZUNA_APP_KEY is not configured.",
        }

    url = f"{ADZUNA_BASE_URL}/{country_norm}/search/{page}"
    params: dict[str, Any] = {
        "app_id": settings.adzuna_app_id,
        "app_key": settings.adzuna_app_key,
        "what": title,
        "results_per_page": RESULTS_PER_PAGE,
        "max_days_old": max_days_old,
        "sort_by": "relevance",
    }
    if where.strip():
        params["where"] = where.strip()

    limiter = rate_limiter or _rate_limiter
    getter = http_get or httpx.get

    last_error = ""
    for attempt in range(MAX_RETRIES + 1):
        try:
            limiter.acquire()
            resp = getter(url, params=params, timeout=REQUEST_TIMEOUT_SECONDS)
            status = resp.status_code

            if status == 200:
                payload = resp.json()
                raw_results = payload.get("results") or []
                postings = [parse_adzuna_posting(r, country_norm) for r in raw_results if isinstance(r, dict)]
                postings = dedupe_postings(postings)
                result = {
                    "postings": postings,
                    "total_count": payload.get("count"),
                    "error": None,
                }
                with _cache_lock:
                    _response_cache[cache_key] = result
                return result

            if status in (400, 401, 403, 404):
                return {
                    "postings": [],
                    "total_count": None,
                    "error": f"Adzuna API client error HTTP {status} (not retried).",
                }

            if status == 429 or 500 <= status < 600:
                last_error = f"Adzuna API HTTP {status}"
            else:
                return {
                    "postings": [],
                    "total_count": None,
                    "error": f"Adzuna API unexpected HTTP {status}.",
                }
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_error = f"Adzuna network/timeout error: {type(exc).__name__}"
        except Exception as exc:
            return {
                "postings": [],
                "total_count": None,
                "error": f"Adzuna request error: {type(exc).__name__}: {exc}",
            }

        if attempt < MAX_RETRIES:
            backoff = (2 ** attempt) + random.uniform(0.0, 0.5)
            sleeper(backoff)

    return {
        "postings": [],
        "total_count": None,
        "error": f"Adzuna API failed after {MAX_RETRIES} retries: {last_error}",
    }


@tool(response_format="content_and_artifact")
def search_jobs(
    title: str,
    country: str,
    where: str = "",
    max_days_old: int = 30,
    page: int = 1,
) -> tuple[str, dict[str, Any]]:
    """Search active job postings on Adzuna for a role and location.

    Args:
        title: Job title or keywords (e.g. 'Data Analyst').
        country: 2-letter Adzuna country code (e.g. 'in', 'us', 'gb').
        where: City, state, or region (e.g. 'Bangalore', 'Austin, TX').
        max_days_old: Only include postings from the last N days.
        page: 1-based results page number (50 results per page).
    """
    result = fetch_adzuna_page(
        title=title,
        country=country,
        where=where,
        max_days_old=max_days_old,
        page=page,
    )
    if result["error"]:
        summary = f"Adzuna search error for '{title}' in '{where}' ({country}, page {page}): {result['error']}"
        return summary, result

    postings: list[Posting] = result["postings"]
    total = result["total_count"]
    sample_titles = [f"{p.title} ({p.company})" for p in postings[:5]]
    summary = (
        f"Found {len(postings)} postings on page {page} (total_count={total}) "
        f"for '{title}' in '{where or country}'. Sample: {sample_titles}"
    )
    return summary, result
