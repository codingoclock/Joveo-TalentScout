"""Level 1 smoke test: one real Adzuna search + one real Gemini structured-output call."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import httpx
from scout.config import DEFAULT_FALLBACK_MODEL, get_settings
from scout.llm import get_chat_model, invoke_structured
from scout.schemas import ClarityCheck


def run_adzuna_smoke() -> None:
    settings = get_settings()
    if not settings.adzuna_app_id or not settings.adzuna_app_key:
        raise RuntimeError("ADZUNA_APP_ID or ADZUNA_APP_KEY is missing.")

    url = "https://api.adzuna.com/v1/api/jobs/in/search/1"
    params = {
        "app_id": settings.adzuna_app_id,
        "app_key": settings.adzuna_app_key,
        "what": "data analyst",
        "where": "Bangalore",
        "results_per_page": 10,
    }
    resp = httpx.get(url, params=params, timeout=15.0)
    resp.raise_for_status()
    data = resp.json()

    results = data.get("results", [])
    print("=== ADZUNA SMOKE TEST (in / 'data analyst' / Bangalore) ===")
    print("Total count:", data.get("count"))
    print("Results returned:", len(results))
    if results:
        first = results[0]
        print("First result keys:", sorted(first.keys()))
        print("First description length:", len(first.get("description") or ""))
        predicted_vals = [r.get("salary_is_predicted") for r in results]
        print("salary_is_predicted values:", predicted_vals)


def run_gemini_smoke() -> None:
    settings = get_settings()
    print("\n=== GEMINI STRUCTURED OUTPUT SMOKE TEST ===")
    print("Primary model:", settings.gemini_model)
    prompt = (
        "Assess if this hiring request is ambiguous: 'Data Analyst in Bangalore, India'. "
        "Return is_ambiguous=false and empty questions if role and location are clear."
    )
    primary_res = invoke_structured(
        ClarityCheck,
        prompt,
        primary_model=get_chat_model(settings.gemini_model),
        fallback_model=get_chat_model(DEFAULT_FALLBACK_MODEL),
    )
    print("Primary parsed ClarityCheck:", primary_res.model_dump())

    fallback_name = DEFAULT_FALLBACK_MODEL
    print("Fallback model:", fallback_name)
    fallback_res = invoke_structured(
        ClarityCheck,
        prompt,
        primary_model=get_chat_model(fallback_name),
        fallback_model=get_chat_model(fallback_name),
    )
    print("Fallback parsed ClarityCheck:", fallback_res.model_dump())


if __name__ == "__main__":
    run_adzuna_smoke()
    run_gemini_smoke()
