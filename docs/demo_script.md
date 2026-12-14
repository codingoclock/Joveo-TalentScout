# 2–3 Minute Demo Script — Talent Market Scout Agent

## 0:00–0:30 | Problem & Architecture Overview
- Show `README.md` and `docs/graph.mmd`.
- Explain the goal: turn a hiring request into an evidence-backed Talent Market Brief (JSON + Markdown) for a customer success manager, where **every number is computed in Python** and **never invented by the LLM**.
- Highlight the LangGraph `StateGraph`: conditional clarification (`interrupt()` / `Command(resume=...)`), tool-bound Adzuna search (`@tool`), parallel `Send` batch extraction, and bounded broadening (`max 2`).

## 0:30–1:15 | Live Run 1: Clear Request (`Data Analyst, Bangalore`)
- Run in Streamlit (or CLI): `"Data Analyst, Bangalore"`.
- Point out:
  - `assess_clarity` skips the pause immediately (`0` questions).
  - `fetch` calls Adzuna via `@tool`, completes all title variants, and paginates up to ~188 postings.
  - Show the generated brief: Demand (`Medium`/`High`), Compensation (`Low` confidence caveated with exact disclosed count `n=6`, predicted salaries excluded), concrete Skills (`Power BI`, `SQL`, `Python`), and Adzuna attribution.

## 1:15–2:15 | Live Run 2: Ambiguous Request (`Engineer, Texas`)
- Run `"Engineer, Texas"`.
- Show the graph pausing via `interrupt()` with 2 targeted questions (discipline + city in Texas).
- Enter `"Software Engineering"` and `"Austin"`.
- Point out `Command(resume=...)` resuming on the **same `thread_id`**, fetching Austin Software Engineer postings, and producing a `"Hard to fill"` outlook with `949` estimated relevant roles and `17` disclosed salaries.

## 2:15–2:45 | Robustness & Code Highlights
- Briefly mention `samples/niche_rust_embedded_mysore/` (triggers both broaden steps, filters for `Rust` specialism, and reports `"widened from Mysore to all of India"`), `samples/nurse_pune/` (rejects overseas UK/NHS ads, hides inconsistent pay when `IQR > median`, excludes placeholder employers), and `pytest -v` (54 unit, graph, and Streamlit `AppTest` checks passing).
