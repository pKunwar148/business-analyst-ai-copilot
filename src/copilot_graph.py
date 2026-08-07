"""LangGraph orchestration: supervisor-led multi-agent workflow.

Structure:

    requirement -> profiling -> [gate]
                                  |-- unusable --> triage --> report
                                  |
                                  +-- usable ----> SUPERVISOR <--------+
                                                       |              |
                                          dispatches one specialist   |
                                                       |              |
                                        kpi / insights / trend /      |
                                              anomaly                 |
                                                       |              |
                                                  back to supervisor  |
                                                       |              |
                                          plan exhausted -> CRITIC ---+
                                                       |        (gaps found)
                                                  satisfied
                                                       |
                                                    REPORT

Three things here are genuinely agentic and none were present before:

  1. Dynamic routing. The supervisor chooses which specialists run, based on
     the question and the columns available. Two different questions over the
     same file produce different execution paths.
  2. Cycles. The supervisor is re-entered after every specialist, and the
     critic can send control back to it. The number of steps is not fixed.
  3. Self-correction. The critic evaluates output against the original
     question and can request more work, bounded by MAX_REVISIONS.

The deterministic core is deliberately preserved: specialists still compute
every number in pandas. The LLM decides *what to run*, never *what the answer
is*.
"""

from typing import Any, TypedDict

from langgraph.graph import StateGraph, START, END

from src.llm_requirement_agent import understand_requirement_with_llm
from src.data_profiling_agent import profile_data
from src.kpi_mapping_agent import map_kpis
from src.analysis_agent import generate_business_insights
from src.trend_agent import analyze_trends
from src.anomaly_agent import detect_anomalies
from src.recommendation_agent import generate_recommendations
from src.root_cause_agent import analyze_root_cause
from src.explorer_agent import explore
from src.supervisor_agent import create_plan, next_specialist, review_findings

MIN_READINESS_SCORE = 40


class CopilotState(TypedDict, total=False):
    # Inputs
    business_requirement: str
    raw_df: Any
    cleaned_df: Any
    llm_provider: str

    # Specialist output
    requirement_result: dict
    profile: dict
    kpi_result: dict
    analysis_result: dict
    trend_result: dict
    anomaly_result: dict
    recommendation_result: dict

    # Routing / triage
    data_usable: bool
    triage_result: dict

    # Conversation memory
    conversation_history: list
    carried_results: list

    # Supervisor bookkeeping
    plan: list
    completed_agents: list
    next_agent: str
    supervisor_log: list
    critique: dict
    revision_count: int

    root_cause_result: dict
    explorer_result: dict


EMPTY_RESULTS = {
    "kpi_result": {"total_kpis_detected": 0, "kpis": []},
    "analysis_result": {
        "summary": [],
        "dimension_insights": [],
        "risk_observations": [],
        "data_coverage_notes": [],
    },
    "trend_result": {
        "trend_available": False,
        "period_type": None,
        "trend_insights": [],
        "series": {},
        "note": "This specialist was not dispatched by the supervisor.",
    },
    "anomaly_result": {
        "total_anomalies_detected": 0,
        "numeric_anomalies": [],
        "business_anomalies": [],
        "data_quality_anomalies": [],
    },
    "root_cause_result": {
        "root_cause_available": False,
        "hypotheses": [],
        "data_gaps": [],
        "summary": "This specialist was not dispatched by the supervisor.",
        "evidence": {},
        "reasoner": None,
    },
    "explorer_result": {
        "explorer_available": False,
        "steps": [],
        "findings": [],
        "explorer": None,
    },
}


# ------------------------------------------------------------ setup nodes


def requirement_node(state: CopilotState):
    """Interpret the request, and seed any results carried from a prior turn.

    On a follow-up question the previous turn's findings are passed in, so the
    supervisor can plan only the additional work the new question needs.
    """
    carried = state.get("carried_results") or {}

    seeded = {k: dict(v) for k, v in EMPTY_RESULTS.items()}
    seeded.update({k: v for k, v in carried.items() if k in EMPTY_RESULTS})

    return {
        "requirement_result": understand_requirement_with_llm(
            state["business_requirement"], state.get("profile")
        ),
        **seeded,
    }


def profiling_node(state: CopilotState):
    profile, cleaned_df = profile_data(state["raw_df"])

    return {"profile": profile, "cleaned_df": cleaned_df}


def assess_data_quality(state: CopilotState) -> str:
    """Gate before the supervisor. Cheap, deterministic, no LLM needed."""
    profile = state["profile"]

    blocked = (
        profile["rows"] == 0
        or not profile["numeric_columns"]
        or profile["data_readiness_score"] < MIN_READINESS_SCORE
    )

    return "data_triage_agent" if blocked else "supervisor"


def data_triage_node(state: CopilotState):
    profile = state["profile"]
    reasons, suggestions = [], []

    if profile["rows"] == 0:
        reasons.append("The uploaded file contains no data rows.")
        suggestions.append("Check the file exported correctly and re-upload.")

    if not profile["numeric_columns"]:
        reasons.append("No numeric measure columns were detected.")
        suggestions.append(
            "Ensure amount columns are numeric or formatted as currency "
            "(for example 1234.56 or $1,234.56), not free text."
        )

    if profile["data_readiness_score"] < MIN_READINESS_SCORE:
        reasons.append(f"Data readiness score is {profile['data_readiness_score']}/100.")
        suggestions.append("Reduce missing values and duplicate rows before re-running.")

    return {
        "data_usable": False,
        "triage_result": {
            "reasons": reasons,
            "suggestions": suggestions,
            "columns_seen": profile.get("column_names", []),
        },
        "plan": [],
        "completed_agents": [],
        "supervisor_log": ["Data failed the readiness gate. No specialists dispatched."],
    }


# ------------------------------------------------------------- supervisor


def supervisor_node(state: CopilotState):
    """Plan on first entry, then dispatch the next unfinished specialist."""
    log = list(state.get("supervisor_log", []))
    plan = state.get("plan")

    if not plan:
        decision = create_plan(
            state["requirement_result"],
            state["profile"],
            conversation_history=state.get("conversation_history"),
            already_available=state.get("carried_results", {}).keys(),
        )
        plan = decision["plan"]

        log.append(
            f"Planned by {decision['planner']}: {' -> '.join(plan)}. "
            f"{decision['reasoning']}"
        )

    completed = state.get("completed_agents", [])
    upcoming = next_specialist(plan, completed)

    if upcoming:
        log.append(f"Dispatching {upcoming}.")
    else:
        log.append("Plan complete. Handing to critic.")

    return {
        "data_usable": True,
        "plan": plan,
        "next_agent": upcoming or "critic",
        "supervisor_log": log,
    }


def route_from_supervisor(state: CopilotState) -> str:
    return state["next_agent"]


# ------------------------------------------------------------ specialists


def _done(state, name, payload):
    """Mark a specialist finished and return control to the supervisor."""
    return {**payload, "completed_agents": state.get("completed_agents", []) + [name]}


def kpi_node(state: CopilotState):
    return _done(state, "kpi_agent", {
        "kpi_result": map_kpis(
            state["cleaned_df"], state["profile"], state["requirement_result"]
        )
    })


def insights_node(state: CopilotState):
    return _done(state, "insights_agent", {
        "analysis_result": generate_business_insights(
            state["cleaned_df"],
            state["profile"],
            state.get("kpi_result", {"kpis": []}),
            state["requirement_result"],
        )
    })


def trend_node(state: CopilotState):
    return _done(state, "trend_agent", {
        "trend_result": analyze_trends(
            state["cleaned_df"],
            state["profile"],
            state.get("kpi_result"),
            state["requirement_result"],
        )
    })


def root_cause_node(state: CopilotState):
    return _done(state, "root_cause_agent", {
        "root_cause_result": analyze_root_cause(
            state["cleaned_df"],
            state["profile"],
            state.get("kpi_result"),
            state.get("analysis_result"),
            state.get("trend_result"),
            state.get("anomaly_result"),
            state["requirement_result"],
        )
    })


def explorer_node(state: CopilotState):
    return _done(state, "explorer_agent", {
        "explorer_result": explore(
            state["cleaned_df"],
            state["profile"],
            state["requirement_result"],
            state["business_requirement"],
        )
    })


def anomaly_node(state: CopilotState):
    return _done(state, "anomaly_agent", {
        "anomaly_result": detect_anomalies(
            state["cleaned_df"],
            state["profile"],
            state.get("kpi_result"),
            state["requirement_result"],
        )
    })


# ----------------------------------------------------------------- critic


def critic_node(state: CopilotState):
    critique = review_findings(state)
    log = list(state.get("supervisor_log", []))
    revisions = state.get("revision_count", 0)

    if critique["satisfied"]:
        log.append(f"Critic ({critique['reviewer']}) accepted the analysis.")

        return {"critique": critique, "supervisor_log": log}

    log.append(
        f"Critic ({critique['reviewer']}) found gaps: {'; '.join(critique['gaps']) or 'unspecified'}. "
        f"Requesting {', '.join(critique['rerun'])}."
    )

    # Extend the plan rather than replacing it, so completed work is kept.
    return {
        "critique": critique,
        "plan": list(state.get("plan", [])) + critique["rerun"],
        "revision_count": revisions + 1,
        "supervisor_log": log,
    }


def route_from_critic(state: CopilotState) -> str:
    return "report_writer" if state["critique"]["satisfied"] else "supervisor"


# ----------------------------------------------------------------- report


def report_node(state: CopilotState):
    return {
        "recommendation_result": generate_recommendations(
            state["requirement_result"],
            state["profile"],
            state.get("kpi_result", {"kpis": []}),
            state.get("analysis_result", {}),
            state.get("anomaly_result", {}),
            trend_result=state.get("trend_result"),
            root_cause_result=state.get("root_cause_result"),
            explorer_result=state.get("explorer_result"),
            conversation_history=state.get("conversation_history"),
            triage_result=state.get("triage_result"),
            use_llm=True,
            provider=state.get("llm_provider", "auto"),
        )
    }


# ------------------------------------------------------------------ graph


SPECIALIST_NODES = {
    "kpi_agent": kpi_node,
    "insights_agent": insights_node,
    "trend_agent": trend_node,
    "anomaly_agent": anomaly_node,
    "root_cause_agent": root_cause_node,
    "explorer_agent": explorer_node,
}


def build_copilot_graph():
    workflow = StateGraph(CopilotState)

    workflow.add_node("requirement_agent", requirement_node)
    workflow.add_node("data_profiling_agent", profiling_node)
    workflow.add_node("data_triage_agent", data_triage_node)
    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("critic", critic_node)
    workflow.add_node("report_writer", report_node)

    for name, node in SPECIALIST_NODES.items():
        workflow.add_node(name, node)

    # Profiling first, so the requirement agent can see the real columns when
    # it interprets the request. Profiling only needs the DataFrame.
    workflow.add_edge(START, "data_profiling_agent")
    workflow.add_edge("data_profiling_agent", "requirement_agent")



    workflow.add_conditional_edges(
        "requirement_agent",
        assess_data_quality,
        {"supervisor": "supervisor", "data_triage_agent": "data_triage_agent"},
    )

    workflow.add_edge("data_triage_agent", "report_writer")

    # Supervisor dispatches to any specialist, or to the critic when done.
    workflow.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {**{name: name for name in SPECIALIST_NODES}, "critic": "critic"},
    )

    # Every specialist returns control to the supervisor. This is the loop.
    for name in SPECIALIST_NODES:
        workflow.add_edge(name, "supervisor")

    workflow.add_conditional_edges(
        "critic",
        route_from_critic,
        {"supervisor": "supervisor", "report_writer": "report_writer"},
    )

    workflow.add_edge("report_writer", END)

    return workflow.compile()


copilot_graph = build_copilot_graph()


RESULT_KEYS = [
    "kpi_result", "analysis_result", "trend_result",
    "anomaly_result", "root_cause_result", "explorer_result",
]


def carry_forward(previous_result):
    """Extract reusable findings from a prior turn for a follow-up question."""
    if not previous_result:
        return {}

    return {
        key: previous_result[key]
        for key in RESULT_KEYS
        if previous_result.get(key)
    }


def run_copilot(df, business_requirement, llm_provider="auto",
                conversation_history=None, previous_result=None):
    return copilot_graph.invoke(
        {
            "raw_df": df,
            "business_requirement": business_requirement,
            "llm_provider": llm_provider,
            "conversation_history": conversation_history or [],
            "carried_results": carry_forward(previous_result),
            "completed_agents": [],
            "supervisor_log": [],
            "revision_count": 0,
        },
        # Cycles need a ceiling. Enough for a full plan plus two revisions.
        {"recursion_limit": 50},
    )
