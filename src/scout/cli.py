"""CLI runner for Talent Market Scout handling interrupt() and Command(resume=...)."""

from __future__ import annotations

import argparse
import uuid
from pathlib import Path
from typing import Any

from langgraph.types import Command

from scout.graph import build_graph


def save_run_artifacts(result: dict[str, Any], out_dir: str | Path) -> None:
    """Write brief.json, brief.md, and questions.md to out_dir."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    brief = result.get("brief")
    if brief is not None:
        (target / "brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    md = result.get("brief_markdown") or ""
    (target / "brief.md").write_text(md, encoding="utf-8")

    questions = result.get("clarification_questions", [])
    answers = result.get("clarification_answers", {})
    q_lines = ["# Clarification Log", ""]
    if not questions:
        q_lines.append("No clarification questions were asked (request was clear).")
    else:
        for idx, q in enumerate(questions, start=1):
            ans = answers.get(q, "")
            q_lines.append(f"{idx}. **Q:** {q}")
            q_lines.append(f"   **A:** {ans}")
    (target / "questions.md").write_text("\n".join(q_lines) + "\n", encoding="utf-8")

    import json

    relevant_ids = {p.id for p in result.get("relevant_postings", [])}
    postings_dump = [
        {
            "id": p.id,
            "title": p.title,
            "company": p.company,
            "location": p.location,
            "date": p.created,
            "salary_min": p.salary_min,
            "salary_max": p.salary_max,
            "salary_is_predicted": p.salary_is_predicted,
            "currency": p.currency,
            "url": p.redirect_url,
            "is_relevant": p.id in relevant_ids,
        }
        for p in result.get("raw_postings", [])
    ]
    (target / "postings.json").write_text(json.dumps(postings_dump, indent=2), encoding="utf-8")


def run_cli(raw_request: str, save_dir: str | None = None) -> dict[str, Any]:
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

    if result.get("brief_markdown"):
        print("\n=== Brief (Markdown) ===")
        print(result["brief_markdown"])
    if save_dir:
        save_run_artifacts(result, save_dir)
        print(f"Saved artifacts to {save_dir}")

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Talent Market Scout Agent.")
    parser.add_argument("request", nargs="?", help="Hiring request, e.g. 'Data Analyst, Bangalore'")
    parser.add_argument("--save-dir", help="Optional directory to save brief.json, brief.md, questions.md")
    args = parser.parse_args()
    raw_request = args.request or input("Enter hiring request: ").strip()
    run_cli(raw_request, save_dir=args.save_dir)


if __name__ == "__main__":
    main()
