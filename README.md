# Talent Market Scout Agent

A human-in-the-loop AI agent built with **LangGraph** and **LangChain** (Google Gemini) that turns a hiring request into a concise, evidence-backed **Talent Market Brief** (JSON + Markdown) for a customer success manager.

Data source: [Adzuna Jobs API](https://www.adzuna.com/).

---

## What It Does
1. **Structured Intake & Clarification (HITL)**: Parses role, location, seniority, work mode, and currency into typed state (`ScoutState`). If the role or location is ambiguous (e.g., `"Engineer, Texas"`), the graph pauses via `interrupt()` with 1–3 targeted questions and resumes on the same `thread_id` via `Command(resume=...)`. Clear requests (e.g., `"Data Analyst, Bangalore"`) skip clarification.
2. **Tool-Calling Search & Broadening**: Generates a `SearchPlan` and binds the Adzuna `search_jobs` `@tool` to Gemini. Python guarantees every planned title variant is searched, handles city aliases (`Bangalore`/`Bengaluru`, `Mysore`/`Mysuru`), paginates up to `TARGET_POSTINGS=250` (`MAX_POSTINGS=300`), deduplicates postings, and broadens up to `2` times if relevant postings fall below `MIN_RELEVANT=30`.
3. **Parallel Batch Extraction (`Send`)**: Evaluates posting relevance and extracts concrete technical skills in batches of `50` using LangGraph's `Send` API with bounded concurrency.
4. **Pure-Python Analytics & Grounded Brief**: Every numeric metric (demand, recency, top employers, annual-normalized salary median/P25/P75, skill counts/shares, confidence, and outlook) is computed deterministically in Python—never by the LLM. The LLM writes only qualitative prose, checked against computed stats to reject invented numbers.

---

## Graph Architecture
See [docs/graph.mmd](docs/graph.mmd) for the compiled LangGraph diagram:
`START -> intake -> assess_clarity -> [ask_user -> assess_clarity | plan_search] -> (optional approve_plan) -> fetch -> extract_batch (Send) -> evaluate_coverage -> [broaden -> fetch | compute_stats] -> generate_brief -> END`

### Design Justification (`Send` & Relevance-Before-Coverage)
- **Why `extract_batch` (`Send`) runs before `evaluate_coverage` / `broaden`**: Raw Adzuna keyword searches often return off-target titles (e.g., Data Engineers or Senior Managers for a Data Analyst query). Evaluating relevance in parallel `50`-posting `Send` batches *before* checking `MIN_RELEVANT=30` ensures broadening is triggered by **true relevant count**, not noisy raw counts, while `route_after_fetch` skips already-extracted IDs so broaden loops never duplicate work.
- **Model vs. Python in `fetch`**: Gemini is bound to `search_jobs` (`@tool`) and chooses initial query arguments/pages; Python then runs any `SearchPlan` title variants the model skipped (`python_variant_completion`), checks city aliases, and paginates (`python_pagination`) up to `TARGET_POSTINGS=250` within rate limits.

---

## Setup From a Clean Clone

**Python Version:** Tested locally on Python 3.14.6 and Python 3.13. For **Streamlit Community Cloud**, select **Python 3.12** or **Python 3.13** in Advanced Settings (wheels for all pinned packages in `requirements.txt` are available).

```bash
git clone <your-repo-url>
cd Joveo
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Fill in `.env` with your credentials:
- `ADZUNA_APP_ID`
- `ADZUNA_APP_KEY`
- `GOOGLE_API_KEY`
- `GEMINI_MODEL` (default: `gemini-3.5-flash-lite`)
- `GEMINI_FALLBACK_MODEL` (default: `gemini-3.8-flash`)

---

## How to Run

### CLI
```bash
PYTHONPATH=src python -m scout.cli "Data Analyst, Bangalore"
# Or save brief.json, brief.md, questions.md, postings.json:
PYTHONPATH=src python -m scout.cli "Engineer, Texas" --save-dir samples/ambiguous_engineer_texas
```

### Web UI (Streamlit)
```bash
PYTHONPATH=src streamlit run app.py
```

### Tests
```bash
pytest -v
```

---

## Confidence & Outlook Rules

### Confidence Thresholds (per dimension)
- **High**: `n >= 30` AND consistent evidence
- **Medium**: `10 <= n <= 29`, OR `n >= 30` with mixed evidence
- **Low**: `n < 10`

Consistency definitions (configured in `src/scout/config.py`):
- **Demand** (`n = relevant_count`): `relevant_share >= 0.50`
- **Compensation** (`n = disclosed non-predicted salaries`): `(p75 - p25) / median <= 0.35` for `High` confidence; if `IQR / median > 1.0` (`IQR > median`), disclosed pay is too inconsistent to quote—the salary band and median are omitted and compensation confidence is set to `Low`; fewer than `5` disclosed salaries also omits the salary band
- **Skills** (`n = postings mentioning the top skill`): top skill appears in `>= 40%` of relevant postings; **capped at `Medium`** because Adzuna provides 500-character description snippets rather than full job descriptions

### Hiring Outlook
- **Hard to fill**: `relevant_count < 10` (marked `"Provisional: evidence is insufficient..."`), OR `estimated_relevant_market >= 750` AND `14-day recency share >= 50%`
- **Competitive**: `estimated_relevant_market >= 150` OR `distinct_employers >= 20`, OR any broadened search (`broaden_count > 0`) that would otherwise be `Favourable` (reason states local postings were too few and the search was widened)
- **Favourable**: Otherwise (only when unbroadened and `relevant_count >= 10`)

---

## Known Limitations
- **Description snippets only**: Adzuna returns ~500-character excerpts (`description`), not full job descriptions, which undercounts skills listed later in postings (especially when company boilerplate appears first).
- **Predicted salaries excluded**: Adzuna's `salary_is_predicted="1"` estimates are excluded from disclosed pay statistics and disclosure share.
- **No candidate-supply data**: Adzuna provides employer demand and posting velocity only; outlook does not measure applicant supply.
- **Free-tier rate limits**: Adzuna free tier enforces rate limits (25 req/min, 250 req/day configured locally).
- **Specialism & employer filtering**: When a role names a specific technology/specialism (e.g., `Rust`), postings must mention it in title/snippet; placeholder employers (`Hospital staff`, `Confidential`, `Unknown`) are excluded from employer counts, while third-party recruiters are kept rather than guessed.
- **Ephemeral Cloud storage**: On Streamlit Community Cloud, local SQLite storage (`.scout_store.db` used by `SqliteStore` for per-visitor currency preferences) is ephemeral across container restarts/redeploys. Each visitor session is isolated via a per-session `user_id` namespace.

---

*Powered by [Adzuna Jobs API](https://www.adzuna.com/).*
