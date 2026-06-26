from typing import Any, TypedDict

from langgraph.graph import StateGraph, START, END

from src.requirement_agent import understand_requirement
from src.data_profiling_agent import profile_data
from src.kpi_mapping_agent import map_kpis
from src.analysis_agent import generate_business_insights
from src.anomaly_agent import detect_anomalies
from src.recommendation_agent import generate_recommendations


class CopilotState(TypedDict, total=False):
    business_requirement: str
    raw_df: Any
    cleaned_df: Any

    requirement_result: dict
    profile: dict
    kpi_result: dict
    analysis_result: dict
    anomaly_result: dict
    recommendation_result: dict


def requirement_node(state: CopilotState):
    requirement_result = understand_requirement(
        state["business_requirement"]
    )

    return {
        "requirement_result": requirement_result
    }


def profiling_node(state: CopilotState):
    profile, cleaned_df = profile_data(
        state["raw_df"]
    )

    return {
        "profile": profile,
        "cleaned_df": cleaned_df
    }


def kpi_mapping_node(state: CopilotState):
    kpi_result = map_kpis(
        state["cleaned_df"],
        state["profile"],
        state["requirement_result"]
    )

    return {
        "kpi_result": kpi_result
    }


def analysis_node(state: CopilotState):
    analysis_result = generate_business_insights(
        state["cleaned_df"],
        state["profile"],
        state["kpi_result"],
        state["requirement_result"]
    )

    return {
        "analysis_result": analysis_result
    }


def anomaly_node(state: CopilotState):
    anomaly_result = detect_anomalies(
        state["cleaned_df"],
        state["profile"],
        state["kpi_result"],
        state["requirement_result"]
    )

    return {
        "anomaly_result": anomaly_result
    }


def recommendation_node(state: CopilotState):
    recommendation_result = generate_recommendations(
        state["requirement_result"],
        state["profile"],
        state["kpi_result"],
        state["analysis_result"],
        state["anomaly_result"],
        use_llm=True
    )

    return {
        "recommendation_result": recommendation_result
    }


def build_copilot_graph():
    workflow = StateGraph(CopilotState)

    workflow.add_node("requirement_agent", requirement_node)
    workflow.add_node("data_profiling_agent", profiling_node)
    workflow.add_node("kpi_mapping_agent", kpi_mapping_node)
    workflow.add_node("business_insights_agent", analysis_node)
    workflow.add_node("anomaly_agent", anomaly_node)
    workflow.add_node("recommendation_agent", recommendation_node)

    workflow.add_edge(START, "requirement_agent")
    workflow.add_edge("requirement_agent", "data_profiling_agent")
    workflow.add_edge("data_profiling_agent", "kpi_mapping_agent")
    workflow.add_edge("kpi_mapping_agent", "business_insights_agent")
    workflow.add_edge("business_insights_agent", "anomaly_agent")
    workflow.add_edge("anomaly_agent", "recommendation_agent")
    workflow.add_edge("recommendation_agent", END)

    return workflow.compile()


copilot_graph = build_copilot_graph()


def run_copilot(df, business_requirement):
    result = copilot_graph.invoke({
        "raw_df": df,
        "business_requirement": business_requirement
    })

    return result