# Talent Market Scout Agent — Architecture & Design Write-Up

## 1. Architecture and State Design
Talent Market Scout is implemented as a typed `StateGraph` (`ScoutState` in `src/scout/state.py`) using LangGraph `1.3.3` and LangChain `1.6.0` with Google Gemini (`gemini-3.5-flash-lite` primary, `gemini-3.8-flash` fallback).

The pipeline separates **semantic reasoning** (LLM) from **quantitative computation** (pure Python):
- **Intake & Planning (`intake`, `assess_clarity`, `plan_search`)**: Uses Pydantic-enforced structured output (`HiringRequest`, `ClarityCheck`, `SearchPlan`) with automatic retry and fallback model handling (`invoke_structured`).
- **Tool-Bound Gathering (`fetch`)**: Binds the Adzuna `search_jobs` `@tool` (`response_format="content_and_artifact"`) to Gemini. The model chooses initial tool calls; Python then guarantees every planned title variant is queried, resolves city aliases (`Bangalore`/`Bengaluru`, `Mysore`/`Mysuru`), and paginates up to `TARGET_POSTINGS=250` (`MAX_POSTINGS=300`) while respecting rate limits (`25/min`, `250/day`) and response caching.
- **Parallel Map-Reduce Extraction (`Send` -> `extract_batch` -> `evaluate_coverage`)**: Unextracted postings are chunked into batches of `50` and fanned out via `Send`. Results merge into `batch_extractions` via an `operator.add` reducer, rejecting hallucinated IDs and preventing duplicate extraction across broaden loops.
- **Deterministic Analytics & Grounded Brief (`compute_stats`, `generate_brief`)**: `analytics.py` computes all counts, primary-query market estimates (`N/A` if 0), recency shares, normalized employer counts (`Oracle` = `Oracle Corporation`), annual-normalized salary percentiles (excluding `salary_is_predicted`), concrete skill frequencies (alias-merged, counted once per posting), confidence levels, and hiring outlook. `brief.py` constrains the LLM to qualitative prose with client formatting (1-decimal percentages, comma-separated currency, top 5 skills) and rejects any invented numbers not present in `MarketStats`, falling back to a deterministic template if validation fails.

## 2. Human-in-the-Loop and Resume
Ambiguity resolution is isolated in `assess_clarity` -> `ask_user` -> `assess_clarity`:
- `interrupt()` lives in `ask_user` with **no LLM calls before it**, because LangGraph re-executes the interrupted node from the top upon `Command(resume=...)`.
- Checkpointing uses `MemorySaver` (with `JsonPlusSerializer(allowed_msgpack_modules=...)` for typed Pydantic state) keyed by `thread_id`, allowing both the CLI and Streamlit UI to pause, collect 1–3 answers, and resume seamlessly across reruns.
- Clarification is capped at `MAX_CLARIFY_ROUNDS=2`, after which sensible defaults are applied and recorded in `assumptions`. An optional `approve_plan` interrupt (off by default) allows reviewing or editing `SearchPlan` before `fetch`.

## 3. Honest Failure Modes
- **Adzuna snippet truncation**: 500-character descriptions frequently contain company boilerplate, causing concrete skills (SQL, Python, Excel) further down in the JD to be missed. Skill confidence is therefore capped at `Medium`.
- **Low salary disclosure**: In markets like India (`Data Analyst, Bangalore`), fewer than 10% of postings disclose non-predicted salaries, yielding `Low` compensation confidence or an omitted band (`< 5` disclosed).
- **No candidate-supply signal**: Outlook reflects employer demand and posting velocity only, not applicant competition.
- **API quota & transient errors**: Rate limits (`429`) or `5xx`/timeouts are retried with exponential backoff; persistent failures degrade gracefully to a `"Provisional:"` brief rather than crashing.

## 4. What's Next
- **Persistent SQLite/Postgres Checkpointer & Store** in production deployments for multi-user session durability.
- **Full JD enrichment** via employer ATS APIs (Greenhouse/Lever) where permitted, to eliminate snippet-only skill undercounting.
- **Evaluation suite** with golden-dataset regression checks on skill extraction precision/recall and salary normalization edge cases.
