"""Supervisor and Critic agents.

These are what make the workflow agentic rather than a fixed pipeline.

The Supervisor reads the business requirement and the data profile, then
decides *which* specialists to run and in *what order*. It is re-entered after
every specialist, so the plan can change mid-run.

The Critic reviews the assembled findings against the original requirement and
can send work back to the Supervisor, creating a genuine cycle in the graph.

Both degrade to deterministic behaviour when no LLM is available, so the app
still runs end to end without an API key.
"""

from src.llm_client import any_provider_available, call_llm_json

# The specialists the supervisor is allowed to dispatch.
SPECIALIST_REGISTRY = {
    "kpi_agent": {
        "purpose": "Detect and calculate business KPIs such as totals, averages, margins and ratios.",
        "needs": "numeric measure columns",
    },
    "insights_agent": {
        "purpose": "Compare performance across dimensions such as region, product or segment.",
        "needs": "at least one categorical dimension column",
    },
    "trend_agent": {
        "purpose": "Analyse how metrics move over time, including direction, peaks and sharp swings.",
        "needs": "a date column or a period column such as Month or Quarter",
    },
    "anomaly_agent": {
        "purpose": "Find outliers, concentration risk, negative margins and data quality problems.",
        "needs": "numeric measure columns",
    },
    "root_cause_agent": {
        "purpose": "Explain WHY metrics moved, by attributing change to specific groups and proposing causes with confidence levels.",
        "needs": "numeric columns plus a dimension column; a date column improves it",
    },
    "explorer_agent": {
        "purpose": "Answer a specific open-ended question by choosing and calling analytics tools directly. Use for narrow follow-up questions the fixed specialists do not cover.",
        "needs": "numeric and dimension columns",
    },
}

DEFAULT_PLAN = ["kpi_agent", "insights_agent", "trend_agent", "anomaly_agent"]

# Reasoning-heavy agents are skipped in the deterministic fallback plan because
# without a model they add little beyond what the other specialists produce.
LLM_ONLY_AGENTS = {"root_cause_agent", "explorer_agent"}

MAX_REVISIONS = 2

SUPERVISOR_SYSTEM = """
You are the supervisor of a business analysis team. You do not analyse data
yourself. You decide which specialist agents should work on a request.

Choose only specialists that are relevant to the user's question AND supported
by the columns actually present in the dataset. Do not dispatch a specialist
whose data requirement is not met.

Reply with JSON only, no prose and no code fences:
{"plan": ["agent_name", ...], "reasoning": "one or two sentences"}
"""

CRITIC_SYSTEM = """
You review a business analysis before it is shown to the user. You judge only
whether the user's question has been answered by the findings provided.

Be strict but realistic. If the findings genuinely address the question, mark
it satisfied. Only request more work when a specialist that was never run
could clearly close a real gap.

Reply with JSON only, no prose and no code fences:
{"satisfied": true or false,
 "gaps": ["short description", ...],
 "rerun": ["agent_name", ...],
 "assessment": "one or two sentences"}
"""


def _profile_digest(profile):
    """Small summary of the dataset for the supervisor to reason over."""
    return {
        "rows": profile.get("rows"),
        "numeric_columns": profile.get("numeric_columns", []),
        "dimension_columns": profile.get("possible_dimension_columns", []),
        "date_columns": profile.get("date_columns", []),
        "time_columns": profile.get("time_columns", []),
        "data_readiness_score": profile.get("data_readiness_score"),
    }


def fallback_plan(profile):
    """Deterministic plan used when no LLM is available.

    Still filters by what the data can actually support, so the fallback is
    not simply 'run everything'.
    """
    digest = _profile_digest(profile)
    plan = []

    if digest["numeric_columns"]:
        plan.append("kpi_agent")

    if digest["numeric_columns"] and digest["dimension_columns"]:
        plan.append("insights_agent")

    if digest["date_columns"] or digest["time_columns"]:
        plan.append("trend_agent")

    if digest["numeric_columns"]:
        plan.append("anomaly_agent")

    return plan or ["kpi_agent"]


def _sanitize_plan(raw_plan, profile):
    """Keep only known agents, drop duplicates, never return empty."""
    if not isinstance(raw_plan, list):
        return fallback_plan(profile)

    seen = []

    for name in raw_plan:
        if isinstance(name, str) and name in SPECIALIST_REGISTRY and name not in seen:
            seen.append(name)

    return seen or fallback_plan(profile)


def create_plan(requirement_result, profile, conversation_history=None,
                already_available=None):
    """Supervisor's first decision: who works on this request."""
    if not any_provider_available():
        return {
            "plan": fallback_plan(profile),
            "reasoning": "No LLM available. Plan derived from column types present in the dataset.",
            "planner": "deterministic",
            "errors": [],
        }

    catalog = {
        name: {"purpose": spec["purpose"], "requires": spec["needs"]}
        for name, spec in SPECIALIST_REGISTRY.items()
    }

    history_block = ""

    if conversation_history:
        recent = conversation_history[-6:]
        history_block = (
            "\nEarlier in this conversation:\n"
            + "\n".join(f"{t.get('role')}: {t.get('content')}" for t in recent)
            + "\n"
        )

    cached_block = ""

    if already_available:
        cached_block = (
            f"\nResults already computed in a previous turn and still valid: "
            f"{sorted(already_available)}. Only re-run one of these if the new "
            f"question genuinely needs different output.\n"
        )

    user_prompt = (
        f"User's business question:\n{requirement_result.get('original_requirement')}\n\n"
        f"Detected goal: {requirement_result.get('business_goal')}\n"
        f"Detected focus areas: {requirement_result.get('focus_areas')}\n"
        f"Implied question: {requirement_result.get('implied_question', 'not specified')}\n"
        f"{history_block}{cached_block}\n"
        f"Dataset profile:\n{_profile_digest(profile)}\n\n"
        f"Available specialists:\n{catalog}\n\n"
        "Which specialists should run, and in what order?"
    )

    parsed, label, errors = call_llm_json(SUPERVISOR_SYSTEM, user_prompt)

    if not parsed:
        return {
            "plan": fallback_plan(profile),
            "reasoning": "LLM planning failed. Fell back to a rule-based plan.",
            "planner": "deterministic (fallback)",
            "errors": errors,
        }

    return {
        "plan": _sanitize_plan(parsed.get("plan"), profile),
        "reasoning": parsed.get("reasoning", ""),
        "planner": label,
        "errors": errors,
    }


def next_specialist(plan, completed):
    """Next agent in the plan that has not run yet."""
    for name in plan:
        if name not in completed:
            return name

    return None


def _findings_digest(state):
    """What the critic is allowed to see. Compact, already computed."""
    kpi_result = state.get("kpi_result", {})

    return {
        "root_cause": state.get("root_cause_result", {}).get("summary"),
        "explorer_findings": state.get("explorer_result", {}).get("findings", [])[:5],
        "specialists_that_ran": state.get("completed_agents", []),
        "specialists_not_run": [
            a for a in SPECIALIST_REGISTRY if a not in state.get("completed_agents", [])
        ],
        "kpis": [
            {"name": k.get("kpi_name"), "value": k.get("value")}
            for k in kpi_result.get("kpis", [])
        ],
        "executive_summary": state.get("analysis_result", {}).get("summary", []),
        "dimension_insights": state.get("analysis_result", {}).get("dimension_insights", [])[:8],
        "trend_insights": state.get("trend_result", {}).get("trend_insights", [])[:8],
        "anomalies": (
            state.get("anomaly_result", {}).get("business_anomalies", [])[:5]
            + state.get("anomaly_result", {}).get("numeric_anomalies", [])[:5]
        ),
    }


def review_findings(state):
    """Critic's judgement. Can request another supervisor pass."""
    revisions = state.get("revision_count", 0)

    if revisions >= MAX_REVISIONS:
        return {
            "satisfied": True,
            "gaps": [],
            "rerun": [],
            "assessment": f"Revision limit of {MAX_REVISIONS} reached. Proceeding with current findings.",
            "reviewer": "limit",
            "errors": [],
        }

    if not any_provider_available():
        # Deterministic check: did every supported specialist actually run?
        expected = set(fallback_plan(state.get("profile", {})))
        completed = set(state.get("completed_agents", []))
        missing = sorted(expected - completed)

        return {
            "satisfied": not missing,
            "gaps": [f"{a} was supported by the data but did not run" for a in missing],
            "rerun": missing,
            "assessment": "No LLM available. Coverage checked against data-supported specialists.",
            "reviewer": "deterministic",
            "errors": [],
        }

    user_prompt = (
        f"User's business question:\n{state['requirement_result'].get('original_requirement')}\n\n"
        f"Findings produced so far:\n{_findings_digest(state)}\n\n"
        f"Specialist catalog:\n{ {k: v['purpose'] for k, v in SPECIALIST_REGISTRY.items()} }\n\n"
        "Has the question been answered? If not, which unrun specialists would close the gap?"
    )

    parsed, label, errors = call_llm_json(CRITIC_SYSTEM, user_prompt)

    if not parsed:
        return {
            "satisfied": True,
            "gaps": [],
            "rerun": [],
            "assessment": "Critic unavailable. Proceeding with current findings.",
            "reviewer": "deterministic (fallback)",
            "errors": errors,
        }

    completed = set(state.get("completed_agents", []))
    rerun = [
        a for a in parsed.get("rerun", [])
        if a in SPECIALIST_REGISTRY and a not in completed
    ]

    # A critic that asks for nothing runnable has effectively passed.
    satisfied = bool(parsed.get("satisfied")) or not rerun

    return {
        "satisfied": satisfied,
        "gaps": parsed.get("gaps", []),
        "rerun": rerun,
        "assessment": parsed.get("assessment", ""),
        "reviewer": label,
        "errors": errors,
    }
