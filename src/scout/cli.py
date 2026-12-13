"""CLI runner for Talent Market Scout handling interrupt() and Command(resume=...)."""

from __future__ import annotations

import argparse
import uuid
from typing import Any

from langgraph.types import Command

from scout.graph import build_graph


def run_cli(raw_request: str) -> dict[str, Any]:
    """Run the Talent Market Scout graph interactively on the CLI."""
    graph = build_graph()
    thread_id = str(uuid.uuid4())
    config: dict[str, Any] = {
        "configurable": {"thread_id": thread_id},
        "max_concurrency": 4,
    }

    print(f"=== Talent Market Scout (thread_id={thread_id}) ===")
    print(f"Request: {raw_request}\n")

    current_input: Any = {"raw_request": raw_request}
    while True:
        result = graph.invoke(current_input, config=config)
        interrupts = result.get("__interrupt__")
        if not interrupts:
            break

        payload = interrupts[0].value
        questions = payload.get("questions", [])
        round_num = payload.get("round", 1)
        print(f"--- Clarification Needed (Round {round_num}) ---")
        answers: dict[str, str] = {}
        for idx, q in enumerate(questions, start=1):
            print(f"Q{idx}: {q}")
            answers[q] = input("Your answer: ").strip()
        print()
        current_input = Command(resume=answers)

    print("=== Run Summary ===")
    print("Clarification questions asked:", result.get("clarification_questions", []))
    print("Clarification answers:", result.get("clarification_answers", {}))
    print("Search log:")
    for entry in result.get("search_log", []):
        print(" ", entry)
    print("Total count (Adzuna):", result.get("total_count"))
    print("Fetched (deduped):", len(result.get("raw_postings", [])))
    print("Relevant:", len(result.get("relevant_postings", [])))
    print("Broaden steps:", result.get("broaden_count", 0))
    print("Metrics:", result.get("metrics"))
    if result.get("assumptions"):
        print("Assumptions:")
        for a in result["assumptions"]:
            print(" -", a)
    if result.get("errors"):
        print("Errors:")
        for e in result["errors"]:
            print(" -", e)

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Talent Market Scout Agent.")
    parser.add_argument("request", nargs="?", help="Hiring request, e.g. 'Data Analyst, Bangalore'")
    args = parser.parse_args()
    raw_request = args.request or input("Enter hiring request: ").strip()
    run_cli(raw_request)


if __name__ == "__main__":
    main()
