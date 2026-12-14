"""LangGraph node implementations for Talent Market Scout."""

from __future__ import annotations

import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_store
from langgraph.types import Send, interrupt
from pydantic import BaseModel, Field

from scout.analytics import compute_market_stats
from scout.brief import build_market_brief, render_brief_markdown
from scout.config import (
    BATCH_SIZE,
    MAX_BROADEN,
    MAX_CLARIFY_ROUNDS,
    MAX_POSTINGS,
    MIN_RELEVANT,
    TARGET_POSTINGS,
)
from scout.llm import get_chat_model, invoke_structured
from scout.schemas import (
    BatchExtractionResult,
    ClarityCheck,
    HiringRequest,
    MarketBrief,
    MarketStats,
    Posting,
    PostingExtraction,
    RunNotes,
    SearchPlan,
)
from scout.state import ScoutState
from scout.tools.adzuna import COUNTRY_CURRENCY_MAP, LOCATION_ALIASES, dedupe_postings, search_jobs

MAX_TOOL_CALLS_PER_FETCH = 6

_SPECIALISM_TERMS: tuple[str, ...] = (
    "rust", "python", "java", "golang", "c++", "c#", ".net", "typescript", "javascript",
    "react", "angular", "vue", "node.js", "kubernetes", "docker", "terraform",
    "aws", "azure", "gcp", "sap", "salesforce", "servicenow", "workday",
    "databricks", "snowflake", "tableau", "power bi", "looker", "pyspark", "spark",
    "ios", "android", "flutter", "kotlin", "swift", "ruby", "php", "scala", "cobol",
)


def _extract_required_specialisms(role: str) -> list[str]:
    """Return specific technology/specialism keywords explicitly named in the target role."""
    role_lower = f" {role.lower()} "
    matched: list[str] = []
    for term in _SPECIALISM_TERMS:
        if term in {"c++", "c#", ".net", "node.js"}:
            if term in role.lower():
                matched.append(term)
        elif re.search(rf"\b{re.escape(term)}\b", role_lower):
            matched.append(term)
    return matched


class _TitleExpansion(BaseModel):
    variants: list[str] = Field(min_length=1, max_length=4)


def _infer_defaults(req: HiringRequest) -> tuple[HiringRequest, list[str]]:
    """Apply sensible defaults when a request remains vague after max clarification rounds."""
    notes: list[str] = []
    role = req.role.strip()
    location = req.location.strip()
    updated = req.model_copy()

    if role.lower() in {"engineer", "developer", "analyst", "manager", "consultant"}:
        default_map = {
            "engineer": "Software Engineer",
            "developer": "Software Developer",
            "analyst": "Data Analyst",
            "manager": "Project Manager",
            "consultant": "Management Consultant",
        }
        updated.role = default_map[role.lower()]
        notes.append(f"Role '{role}' remained broad after clarification; defaulted to '{updated.role}'.")

    if not location or location.lower() in {"remote", "anywhere", "us", "usa", "india"}:
        if updated.country_code.lower() == "in":
            updated.location = "India"
        else:
            updated.location = location or "United States"
        notes.append(f"Location '{location or 'unspecified'}' defaulted to '{updated.location}' ({updated.country_code}).")

    return updated, notes


def intake(
    state: ScoutState,
    config: RunnableConfig,
) -> dict[str, Any]:
    """Parse raw hiring request into a typed HiringRequest and apply/save currency preference."""
    raw = state["raw_request"]
    user_id = (config.get("configurable") or {}).get("user_id", "default")
    try:
        store = get_store()
    except RuntimeError:
        store = None
    stored_currency: str | None = None
    if store is not None:
        item = store.get(("preferences", user_id), "currency")
        if item and isinstance(item.value, dict):
            stored_currency = item.value.get("currency")

    prompt = (
        "Parse the following hiring request into structured fields.\n"
        "Infer Adzuna 2-letter country_code (e.g., 'in' for Bangalore/India, 'us' for Texas/US, 'gb' for London/UK) "
        "and 3-letter currency (INR, USD, GBP, EUR, etc.) when obvious.\n"
        f"Request: {raw}"
    )
    req = invoke_structured(HiringRequest, prompt)

    explicit_currency_tokens = ("usd", "inr", "gbp", "eur", "cad", "aud", "sgd", "$", "₹", "£", "€")
    has_explicit_currency = any(tok in raw.lower() for tok in explicit_currency_tokens)
    if not has_explicit_currency and stored_currency and req.country_code.lower() not in COUNTRY_CURRENCY_MAP:
        req.currency = stored_currency
    elif req.country_code.lower() in COUNTRY_CURRENCY_MAP and not req.currency:
        req.currency = COUNTRY_CURRENCY_MAP[req.country_code.lower()]

    if store is not None and req.currency:
        store.put(("preferences", user_id), "currency", {"currency": req.currency})

    return {
        "hiring_request": req,
        "enable_plan_approval": bool(state.get("enable_plan_approval", False)),
        "clarify_rounds": state.get("clarify_rounds", 0),
        "clarification_questions": state.get("clarification_questions", []),
        "clarification_answers": state.get("clarification_answers", {}),
        "broaden_count": state.get("broaden_count", 0),
        "search_log": state.get("search_log", []),
        "primary_posting_ids": state.get("primary_posting_ids", []),
        "raw_postings": state.get("raw_postings", []),
        "relevant_postings": state.get("relevant_postings", []),
        "assumptions": state.get("assumptions", []),
    }


def assess_clarity(state: ScoutState) -> dict[str, Any]:
    """Check if role or location is ambiguous; refine request from any user answers."""
    req = state["hiring_request"]
    assert req is not None
    rounds = state.get("clarify_rounds", 0)
    answers = state.get("clarification_answers", {})
    assumptions = list(state.get("assumptions", []))

    if answers:
        refine_prompt = (
            "Update the HiringRequest using the user's clarification answers. "
            "Preserve parent state/country context when a city is given (e.g., if original request had 'Texas' and answer is 'Austin', set location='Austin, Texas'). "
            "If an answer is vague (e.g., 'anything', 'not sure', 'any'), keep or pick a sensible default.\n"
            f"Original request: {state['raw_request']}\n"
            f"Current request: {req.model_dump_json()}\n"
            f"Clarification answers: {answers}"
        )
        req = invoke_structured(HiringRequest, refine_prompt)

    if rounds >= MAX_CLARIFY_ROUNDS:
        req, default_notes = _infer_defaults(req)
        assumptions.extend(default_notes)
        assumptions.append(f"Reached MAX_CLARIFY_ROUNDS ({MAX_CLARIFY_ROUNDS}); proceeding with current parameters.")
        return {
            "hiring_request": req,
            "clarity_check": ClarityCheck(
                is_ambiguous=False,
                reason="Max clarification rounds reached; proceeding with defaults.",
                questions=[],
            ),
            "assumptions": assumptions,
        }

    clarity_prompt = (
        "Decide whether this hiring request is ambiguous on ROLE or LOCATION.\n"
        "Rules:\n"
        "- ONLY flag is_ambiguous=True if the job role is completely generic across unrelated professions "
        "(e.g., 'Engineer' without software/civil/mechanical, 'Manager' without domain, 'Consultant' without field) "
        "OR the location is missing or a whole state/country without a city (e.g., 'Texas' without a city).\n"
        "- Do NOT flag 'Nurse', 'Data Analyst', 'Software Engineer', etc. as ambiguous; general clinical/functional roles like 'Nurse' are clear.\n"
        "- NEVER ask for a narrower neighborhood, area, hospital, or employer when a city (e.g., 'Pune', 'Bangalore', 'Austin') is already given.\n"
        "- Do NOT flag missing seniority, work_mode (remote/onsite), or specific skills as ambiguous.\n"
        "- Example clear: 'Data Analyst, Bangalore' -> is_ambiguous=False, questions=[].\n"
        "- Example clear: 'Nurse, Pune' -> is_ambiguous=False, questions=[].\n"
        "- Example ambiguous: 'Engineer, Texas' -> is_ambiguous=True, 1-3 targeted questions.\n"
        "- If clarification answers already resolved the ambiguity or user said 'any/anything', set is_ambiguous=False.\n"
        f"Original request: {state['raw_request']}\n"
        f"Parsed request: {req.model_dump_json()}\n"
        f"Clarification answers so far: {answers}"
    )
    check = invoke_structured(ClarityCheck, clarity_prompt)
    return {
        "hiring_request": req,
        "clarity_check": check,
        "assumptions": assumptions,
    }


def route_after_clarity(state: ScoutState) -> str:
    """Conditional edge: pause to ask_user if ambiguous, else proceed to plan_search."""
    check = state.get("clarity_check")
    if check and check.is_ambiguous and state.get("clarify_rounds", 0) < MAX_CLARIFY_ROUNDS:
        return "ask_user"
    return "plan_search"


def ask_user(state: ScoutState) -> dict[str, Any]:
    """Pause graph via interrupt() with no prior LLM calls so resume re-runs cleanly."""
    check = state.get("clarity_check")
    questions = check.questions if check else []
    round_num = state.get("clarify_rounds", 0) + 1

    answer_payload = interrupt({"questions": questions, "round": round_num})

    existing_answers = dict(state.get("clarification_answers", {}))
    if isinstance(answer_payload, dict):
        for k, v in answer_payload.items():
            existing_answers[str(k)] = str(v)
    elif isinstance(answer_payload, list):
        for idx, q in enumerate(questions):
            val = answer_payload[idx] if idx < len(answer_payload) else ""
            existing_answers[q] = str(val)
    else:
        key = questions[0] if len(questions) == 1 else f"round_{round_num}_response"
        existing_answers[key] = str(answer_payload)

    asked = list(state.get("clarification_questions", []))
    asked.extend(questions)

    return {
        "clarify_rounds": round_num,
        "clarification_questions": asked,
        "clarification_answers": existing_answers,
    }


def plan_search(state: ScoutState) -> dict[str, Any]:
    """Produce a structured SearchPlan from the clarified HiringRequest."""
    req = state["hiring_request"]
    assert req is not None
    extra_guidance = []
    if req.seniority:
        extra_guidance.append(f"Incorporate seniority '{req.seniority}' into title_variants where natural.")
    if req.work_mode:
        extra_guidance.append(f"Account for work_mode='{req.work_mode}' (e.g. include '{req.work_mode}' in title_variants if remote).")
    prompt = (
        "Create an Adzuna job search plan for this hiring request.\n"
        f"Include 1-3 concise title_variants, location='{req.location}', country_code='{req.country_code}', "
        f"max_days_old=30, target_postings={TARGET_POSTINGS}.\n"
        + ("\n".join(extra_guidance) + "\n" if extra_guidance else "")
        + f"HiringRequest: {req.model_dump_json()}"
    )
    plan = invoke_structured(SearchPlan, prompt)
    return {"search_plan": plan}


def route_after_plan(state: ScoutState) -> str:
    """Optional plan-approval interrupt (OFF by default)."""
    if state.get("enable_plan_approval", False):
        return "approve_plan"
    return "fetch"


def approve_plan(state: ScoutState) -> dict[str, Any]:
    """Optional HITL pause to approve or edit SearchPlan before fetching."""
    plan = state["search_plan"]
    assert plan is not None
    edited = interrupt({"type": "plan_approval", "plan": plan.model_dump()})
    if isinstance(edited, dict):
        updated = plan.model_copy(
            update={
                k: v
                for k, v in edited.items()
                if k in {"title_variants", "location", "max_days_old", "target_postings"} and v
            }
        )
        return {"search_plan": updated}
    return {}


def fetch(state: ScoutState) -> dict[str, Any]:
    """Bind search_jobs @tool to Gemini to fetch postings, with direct fallback if needed."""
    plan = state["search_plan"]
    assert plan is not None
    existing_postings = list(state.get("raw_postings", []))
    search_log = list(state.get("search_log", []))
    assumptions = list(state.get("assumptions", []))
    total_count = state.get("total_count")
    primary_total_count = state.get("primary_total_count")
    primary_posting_ids = list(state.get("primary_posting_ids", []))
    primary_title_key = plan.title_variants[0].strip().lower()
    broaden_count = state.get("broaden_count", 0)

    if len(existing_postings) >= MAX_POSTINGS:
        return {"raw_postings": existing_postings[:MAX_POSTINGS]}

    new_postings: list[Posting] = []
    tool_calls_made = 0
    searched_variants: set[str] = set()
    variant_max_page: dict[str, int] = {}
    variant_exhausted: set[str] = set()
    goal_cap = min(plan.target_postings, MAX_POSTINGS)

    def _run_search(args: dict[str, Any], mode: str, call_id: str) -> tuple[list[Posting], int | None, str | None]:
        nonlocal total_count, primary_total_count
        effective_args = dict(args)
        if mode != "python_location_alias":
            effective_args["where"] = plan.location
            effective_args["max_days_old"] = plan.max_days_old
            effective_args["country"] = plan.country_code
        tool_msg: ToolMessage = search_jobs.invoke(
            {"name": "search_jobs", "args": effective_args, "id": call_id, "type": "tool_call"}
        )
        artifact = tool_msg.artifact or {}
        fetched = artifact.get("postings") or []
        tcount = artifact.get("total_count")
        err = artifact.get("error")
        if tcount is not None and total_count is None:
            total_count = tcount
        title_key = str(effective_args.get("title") or "").strip().lower()
        if title_key == primary_title_key and broaden_count == 0:
            if tcount is not None and primary_total_count is None:
                primary_total_count = tcount
            for p in fetched:
                if p.id not in primary_posting_ids:
                    primary_posting_ids.append(p.id)
        new_postings.extend(fetched)
        search_log.append(
            {
                "broaden_step": broaden_count,
                "mode": mode,
                "args": effective_args,
                "returned": len(fetched),
                "total_count": tcount,
                "error": err,
            }
        )
        page_num = int(effective_args.get("page") or 1)
        if title_key:
            searched_variants.add(title_key)
            variant_max_page[title_key] = max(variant_max_page.get(title_key, 0), page_num)
            if len(fetched) == 0 or (tcount is not None and page_num * 50 >= int(tcount)) or err:
                variant_exhausted.add(title_key)
        return fetched, tcount, err

    try:
        model = get_chat_model().bind_tools([search_jobs])
        messages: list[Any] = [
            SystemMessage(
                content=(
                    "You are a job-market data gatherer. Use the search_jobs tool to fetch job postings "
                    f"for the search plan. Make up to {MAX_TOOL_CALLS_PER_FETCH} search_jobs calls across "
                    "title variants and pages (page 1, 2, ...) to gather enough postings."
                )
            ),
            HumanMessage(
                content=(
                    f"SearchPlan: {plan.model_dump_json()}\n"
                    f"Already fetched: {len(existing_postings)} postings. Target: {goal_cap}."
                )
            ),
        ]

        for _ in range(2):
            ai_msg = model.invoke(messages)
            messages.append(ai_msg)
            calls = getattr(ai_msg, "tool_calls", None) or []
            if not calls:
                break

            for tc in calls:
                if tool_calls_made >= MAX_TOOL_CALLS_PER_FETCH:
                    break
                if tc.get("name") != "search_jobs":
                    continue
                tool_calls_made += 1
                args = dict(tc.get("args") or {})
                fetched, _, err = _run_search(args, "llm_tool_call", str(tc.get("id") or f"llm_{tool_calls_made}"))
                messages.append(
                    ToolMessage(
                        content=f"Returned {len(fetched)} postings (error={err}).",
                        tool_call_id=str(tc.get("id") or f"llm_{tool_calls_made}"),
                    )
                )
                if len(existing_postings) + len(new_postings) >= MAX_POSTINGS:
                    break

            if len(existing_postings) + len(new_postings) >= MAX_POSTINGS or tool_calls_made >= MAX_TOOL_CALLS_PER_FETCH:
                break
    except Exception as exc:
        assumptions.append(f"LLM tool-calling fetch failed ({type(exc).__name__}); executed search plan directly.")

    if tool_calls_made == 0:
        if not any("executed search plan directly" in a for a in assumptions):
            assumptions.append("Model made no usable search_jobs tool call; executed search plan directly.")

    # 1. Ensure every title variant in SearchPlan is searched at least once
    for idx, variant in enumerate(plan.title_variants):
        if len(existing_postings) + len(new_postings) >= MAX_POSTINGS:
            break
        vkey = variant.strip().lower()
        if vkey in searched_variants:
            continue
        args = {
            "title": variant,
            "country": plan.country_code,
            "where": plan.location,
            "max_days_old": plan.max_days_old,
            "page": 1,
        }
        fetched, _, err = _run_search(args, "python_variant_completion", f"var_{idx}")
        if len(fetched) == 0 and not err:
            alias = LOCATION_ALIASES.get(plan.location.strip().lower())
            if alias:
                alias_args = {**args, "where": alias}
                _run_search(alias_args, "python_location_alias", f"var_{idx}_alias")

    # Also check location alias if primary variant returned 0 on page 1
    if len(new_postings) == 0 and plan.location.strip().lower() in LOCATION_ALIASES:
        alias = LOCATION_ALIASES[plan.location.strip().lower()]
        alias_args = {
            "title": plan.title_variants[0],
            "country": plan.country_code,
            "where": alias,
            "max_days_old": plan.max_days_old,
            "page": 1,
        }
        _run_search(alias_args, "python_location_alias", "loc_alias_0")

    # 2. Paginate in Python until TARGET_POSTINGS, MAX_POSTINGS, or no more results
    while len(dedupe_postings(existing_postings + new_postings)) < goal_cap:
        progressed = False
        for idx, variant in enumerate(plan.title_variants):
            vkey = variant.strip().lower()
            if vkey in variant_exhausted:
                continue
            if len(dedupe_postings(existing_postings + new_postings)) >= goal_cap:
                break
            next_page = variant_max_page.get(vkey, 0) + 1
            if next_page > 10:
                variant_exhausted.add(vkey)
                continue
            args = {
                "title": variant,
                "country": plan.country_code,
                "where": plan.location,
                "max_days_old": plan.max_days_old,
                "page": next_page,
            }
            fetched, _, err = _run_search(args, "python_pagination", f"pag_{idx}_p{next_page}")
            if err or len(fetched) == 0:
                variant_exhausted.add(vkey)
            else:
                progressed = True
        if not progressed:
            break

    merged = dedupe_postings(existing_postings + new_postings)[:MAX_POSTINGS]
    if not any("Adzuna sort_by=relevance" in a for a in assumptions):
        assumptions.append("Adzuna sort_by=relevance used (avoids date-sort recency bias); recency reflects active postings within max_days_old.")
    return {
        "raw_postings": merged,
        "total_count": total_count,
        "primary_total_count": primary_total_count,
        "primary_posting_ids": primary_posting_ids,
        "search_log": search_log,
        "assumptions": assumptions,
    }


def route_after_fetch(state: ScoutState) -> list[Send] | str:
    """Fan out unextracted postings into BATCH_SIZE parallel extract_batch calls via Send."""
    raw_postings = state.get("raw_postings", [])
    already_extracted = {e.posting_id for e in state.get("batch_extractions", [])}
    pending = [p for p in raw_postings if p.id not in already_extracted]

    if not pending:
        return "evaluate_coverage"

    req = state["hiring_request"]
    role = req.role if req else state["raw_request"]
    broaden_count = state.get("broaden_count", 0)
    plan = state.get("search_plan")
    location = (plan.location if plan and plan.location else req.country_code.upper()) if broaden_count >= 2 else (req.location if req else "")
    country_code = req.country_code if req else ""
    seniority = req.seniority if req else None
    work_mode = req.work_mode if req else None

    sends: list[Send] = []
    for i in range(0, len(pending), BATCH_SIZE):
        chunk = pending[i : i + BATCH_SIZE]
        sends.append(
            Send(
                "extract_batch",
                {
                    "batch": chunk,
                    "role": role,
                    "location": location,
                    "country_code": country_code,
                    "seniority": seniority,
                    "work_mode": work_mode,
                },
            )
        )
    return sends


def extract_batch(batch_state: dict[str, Any]) -> dict[str, Any]:
    """Extract relevance and normalized skills for a single batch of postings."""
    batch: list[Posting] = batch_state["batch"]
    role: str = batch_state["role"]
    location: str = batch_state["location"]
    country_code: str = batch_state.get("country_code", "")
    seniority: str | None = batch_state.get("seniority")
    work_mode: str | None = batch_state.get("work_mode")
    valid_ids = {p.id for p in batch}

    constraints = []
    if seniority:
        constraints.append(f"seniority='{seniority}' (exclude clearly mismatched seniority if stated)")
    if work_mode:
        constraints.append(f"work_mode='{work_mode}' (exclude clearly incompatible arrangement if stated)")
    constraint_line = (
        "Additional filters: " + "; ".join(constraints) + ".\n"
        if constraints
        else ""
    )

    items_text = "\n".join(
        f"- id={p.id} | title={p.title} | company={p.company} | loc={p.location} | snippet={p.description[:400]}"
        for p in batch
    )
    prompt = (
        f"Evaluate these job postings for target role '{role}' in '{location}' (country_code='{country_code}').\n"
        f"{constraint_line}"
        "For each posting:\n"
        "1. Set posting_id to the exact id provided.\n"
        "2. Set is_relevant=True if the job matches the target role (for 'Nurse', accept all common clinical nursing titles "
        "such as Staff Nurse, Registered Nurse, ICU Nurse, Ward Nurse, Nursing Officer, Clinical Nurse, ANM/GNM Nurse, "
        "Nurse Educator, Homecare Nurse, Nurse Coordinator, Executive Staff Nurse). "
        "If the target role names a specific technology or specialism (e.g., 'Rust' in 'Rust Embedded Engineer'), "
        "set is_relevant=True ONLY if the posting title or snippet explicitly supports that specialism.\n"
        f"   Reject on location ONLY when the posting text explicitly states the actual work is abroad (outside country_code='{country_code}', "
        "e.g., UK/NHS Scotland, Germany, US, or Gulf overseas recruitment ads). Do NOT reject postings in other cities within the same country.\n"
        "3. Extract ONLY concrete technical skills, tools, languages, frameworks, and platforms "
        "mentioned in title or snippet (e.g., SQL, Python, Excel, Power BI, DAX, Tableau, AWS, Java, C++, Docker, Kubernetes). "
        "Do NOT extract the job role name (e.g., 'Data Analytics' for Data Analyst), generic phrases ('Reporting', 'Automation'), "
        "or industry/domain labels ('FinTech', 'SaaS'). Count each skill once per posting; merge variants (Postgres -> PostgreSQL, AI / Artificial Intelligence -> AI).\n\n"
        f"Postings:\n{items_text}"
    )

    required_specs = _extract_required_specialisms(role)
    postings_by_id = {p.id: p for p in batch}
    try:
        res = invoke_structured(BatchExtractionResult, prompt)
        filtered: list[PostingExtraction] = []
        for ext in res.extractions:
            if ext.posting_id not in valid_ids:
                continue
            if ext.is_relevant and required_specs:
                p = postings_by_id[ext.posting_id]
                haystack = f"{p.title} {p.description} {' '.join(ext.skills)}".lower()
                if not any(spec in haystack for spec in required_specs):
                    ext = ext.model_copy(
                        update={
                            "is_relevant": False,
                            "relevance_reason": f"Missing required specialism ({', '.join(required_specs)}) in title/snippet.",
                        }
                    )
            filtered.append(ext)
        return {"batch_extractions": filtered}
    except Exception as exc:
        return {
            "batch_extractions": [],
            "errors": [f"Batch extraction failed for {len(batch)} postings: {type(exc).__name__}: {exc}"],
        }


def evaluate_coverage(state: ScoutState) -> dict[str, Any]:
    """Filter raw_postings to relevant_postings based on batch_extractions."""
    extractions_by_id: dict[str, PostingExtraction] = {}
    for ext in state.get("batch_extractions", []):
        if ext.posting_id not in extractions_by_id:
            extractions_by_id[ext.posting_id] = ext

    relevant = [
        p
        for p in state.get("raw_postings", [])
        if extractions_by_id.get(p.id) and extractions_by_id[p.id].is_relevant
    ]
    return {"relevant_postings": relevant}


def route_after_extract(state: ScoutState) -> str:
    """Broaden up to MAX_BROADEN times if relevant postings < MIN_RELEVANT, else compute_stats."""
    relevant_count = len(state.get("relevant_postings", []))
    broaden_count = state.get("broaden_count", 0)
    raw_count = len(state.get("raw_postings", []))

    if relevant_count < MIN_RELEVANT and broaden_count < MAX_BROADEN and raw_count < MAX_POSTINGS:
        return "broaden"
    return "compute_stats"


def broaden(state: ScoutState) -> dict[str, Any]:
    """Broaden search plan (step 1: title synonyms + 60 days; step 2: wider area + relax seniority)."""
    plan = state["search_plan"]
    req = state["hiring_request"]
    assert plan is not None and req is not None

    next_broaden = state.get("broaden_count", 0) + 1
    assumptions = list(state.get("assumptions", []))
    search_log = list(state.get("search_log", []))
    updated_plan = plan.model_copy()
    updated_req = req.model_copy()

    if next_broaden == 1:
        try:
            exp = invoke_structured(
                _TitleExpansion,
                f"Suggest 2-3 close job title synonyms for '{req.role}' (include the original).",
            )
            variants = list(dict.fromkeys([*updated_plan.title_variants, *exp.variants]))[:4]
        except Exception:
            variants = updated_plan.title_variants
        updated_plan.title_variants = variants
        updated_plan.max_days_old = 60
        msg = f"Broaden step 1: expanded title_variants={variants} and max_days_old=30->60."
        assumptions.append(msg)
        search_log.append({"broaden_step": 1, "action": msg})
    else:
        updated_plan.location = ""
        updated_req.seniority = None
        msg = (
            f"Broaden step 2: widened location from '{plan.location}' to country-wide "
            f"({plan.country_code}) and relaxed seniority filter."
        )
        assumptions.append(msg)
        search_log.append({"broaden_step": 2, "action": msg})

    return {
        "broaden_count": next_broaden,
        "search_plan": updated_plan,
        "hiring_request": updated_req,
        "assumptions": assumptions,
        "search_log": search_log,
    }


def compute_stats(state: ScoutState) -> dict[str, Any]:
    """Compute all demand, compensation, skill, confidence, and outlook stats in Python."""
    raw_postings = state.get("raw_postings", [])
    relevant_postings = state.get("relevant_postings", [])
    extractions = state.get("batch_extractions", [])
    req = state.get("hiring_request")
    target_currency = req.currency if req else "USD"
    assumptions = list(state.get("assumptions", []))

    had_api_error = any(bool(entry.get("error")) for entry in state.get("search_log", [])) or bool(state.get("errors"))
    stats, analytics_notes = compute_market_stats(
        raw_postings=raw_postings,
        relevant_postings=relevant_postings,
        extractions=extractions,
        total_count=state.get("total_count"),
        primary_total_count=state.get("primary_total_count"),
        primary_posting_ids=state.get("primary_posting_ids", []),
        primary_title=state["search_plan"].title_variants[0] if state.get("search_plan") else "",
        broaden_count=state.get("broaden_count", 0),
        target_currency=target_currency,
        target_role=req.role if req else "",
        had_api_error=had_api_error,
    )
    assumptions.extend(analytics_notes)

    if stats.relevant_count == 0:
        assumptions.append("Zero relevant postings found after search; brief reflects empty market evidence.")
    elif stats.relevant_count < MIN_RELEVANT:
        assumptions.append(
            f"Only {stats.relevant_count} relevant postings found (< MIN_RELEVANT={MIN_RELEVANT}) "
            f"after {state.get('broaden_count', 0)} broaden step(s); continuing with available data."
        )

    return {"metrics": stats, "assumptions": assumptions}


def generate_brief(state: ScoutState) -> dict[str, Any]:
    """Generate final MarketBrief (JSON) and Markdown from computed stats."""
    req = state["hiring_request"]
    stats = state["metrics"]
    assert req is not None and stats is not None

    broaden_logs = [entry for entry in state.get("search_log", []) if entry.get("action")]
    run_notes = RunNotes(
        questions_asked=list(state.get("clarification_questions", [])),
        answers_given=dict(state.get("clarification_answers", {})),
        postings_fetched=len(state.get("raw_postings", [])),
        postings_analysed=len(state.get("relevant_postings", [])),
        broaden_steps=broaden_logs,
        assumptions=list(state.get("assumptions", [])),
        errors=list(state.get("errors", [])),
    )

    broaden_count = state.get("broaden_count", 0)
    had_api_error = any(bool(entry.get("error")) for entry in state.get("search_log", [])) or bool(state.get("errors"))
    brief, updated_assumptions = build_market_brief(
        req=req,
        stats=stats,
        run_notes=run_notes,
        assumptions=list(state.get("assumptions", [])),
        broaden_count=broaden_count,
        had_api_error=had_api_error,
    )
    md = render_brief_markdown(brief, stats=stats, broaden_count=broaden_count)
    return {"brief": brief, "brief_markdown": md, "assumptions": updated_assumptions}
