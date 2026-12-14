# Talent Market Scout Agent: Design Write-Up

Prakhar Singh · Python, LangGraph 1.3.3, LangChain 1.6.0, Gemini, Adzuna API


## 1. Architecture and state

```
intake -> assess_clarity --ambiguous--> ask_user --> assess_clarity
                |clear
                v
plan_search -> (approve_plan) -> fetch -> extract_batch (Send, 50 per batch)
                                   ^              |
                                   |              v
                                broaden <--few-- evaluate_coverage
                                (max 2)           | enough, or retries used
                                                  v
                                 compute_stats -> generate_brief -> END
```


**Why this shape:** the two required decisions are conditional edges, so routing is visible in the graph. Relevance is judged *before* the “enough postings?” check, because raw search hits are not all relevant. The model picks the first `search_jobs` tool calls; Python then sets each call’s location and date range from the plan, ensures every title variant is searched and paginates up to 250 (cap 300), with rate limiting, backoff and caching.


**Typed state (ScoutState):** the request and clarity check; questions, answers and round count; search plan, search log and broaden count; raw and relevant postings; batch extractions (an `operator.add` reducer merges parallel batches); statistics, brief, assumptions and errors. Keeping each separate makes every number traceable to posting IDs.


**LLM versus code:** Gemini handles ambiguity, planning, relevance, skill extraction and prose, using Pydantic structured output with retry and a fallback model. Python computes every number, confidence tag and outlook. Draft prose containing an unsupported number is replaced by a template.


**Confidence:** High = 30+ postings and consistent evidence (salary IQR/median ≤ 0.35, skill in ≥ 40% of postings, or ≥ 50% of fetched postings relevant); Medium = 10–29, or 30+ but mixed; Low = under 10. Skills are capped at Medium.

**Outlook:** Hard to fill if estimated market ≥ 750 and ≥ 50% posted within 14 days; else Competitive if market ≥ 150 or employers ≥ 20; else Favourable. A broadened search is never Favourable. Under 10 relevant postings gives a provisional Hard to fill. These cutoffs are judgement calls, not calibrated against hiring outcomes.


## 2. Human-in-the-loop


The graph pauses only when the role or location is ambiguous (“Engineer, Texas”), asking 1–3 questions. `interrupt()` sits alone in `ask_user` with no LLM call before it, because LangGraph re-runs the interrupted node from the top on resume. `Command(resume=...)` continues on the same `thread_id` using a `MemorySaver` checkpointer, then clarity is reassessed. After two rounds the agent applies a default and records it. A second, optional pause (off by default) lets the user approve or edit the search plan. A SQLite Store remembers currency preference per user.


## 3. Failure modes

- **Broadened figures are national.** “Nurse, Pune” figures come from 106 India-wide postings, so they are not Pune figures.
- **Loose relevance when widened.** “Rust Embedded Engineer” counted 61 postings as relevant, but Rust was extracted from only 11 of their snippets, so demand for the specialism is probably overstated.
- **Implausible nursing pay is shown.** The nursing middle 50% runs from INR 400,000 to 2,205,000. Top postings quote INR 2.4–4.8 million a year for ward and staff nurses, probably bad source data that the bounds miss. Do not use this band.
- **Noisy source data.** Six UK NHS recruitment ads carried an Indian location. Ads that state the work is abroad are rejected; unstated cases can slip through. Recruiters and placeholders such as “Hospital staff” count as employers.
- **Snippets only.** Adzuna returns about 500 characters of each description, so skills are undercounted: only one nursing skill (CPR) appeared.
- **Thin pay data.** The Bangalore Data Analyst run had 5 disclosed salaries (under 6%). Predicted salaries are excluded.
- **Prose fallback.** A draft with an unsupported number is replaced by a template, as in a Texas run.
- **Limits of evidence.** There is no candidate-supply data, and checkpoints are in memory, so a paused run is lost on restart.

## 4. What’s next

- First, require the requested specialism in the relevance check, and screen pay outliers for overseas or mismatched roles.
- Add fuller job descriptions from sources whose terms permit it, to improve skill recall.
- Build a labelled evaluation set for relevance, skills and salary normalisation, and calibrate the thresholds with it.
- Replace the in-memory checkpointer and local SQLite Store with durable database storage.
