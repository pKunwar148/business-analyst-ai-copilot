"""Recommendation Agent.

The only component that calls an LLM. Every number it sees was already
computed by pandas; the model explains and prioritises, it never calculates.

Provider handling is decoupled so the agent does not depend on any single
vendor. Order of attempts:
    1. Gemini      (GOOGLE_API_KEY)   - via LangChain
    2. GitHub Models (GITHUB_TOKEN)   - via the OpenAI SDK, OpenAI-compatible
    3. Rule-based fallback            - always available, no network
"""

import json

from src.kpi_mapping_agent import format_kpi_value
from src.llm_client import call_llm

SYSTEM_PROMPT = """
You are a senior business analyst converting analytical results into clear
business recommendations.

Rules:
- Do not invent numbers. Use only figures present in the provided context.
- Be practical and business-focused.
- Mention data quality issues when they affect trust in the results.
- Keep the answer structured and concise.
"""

OUTPUT_SPEC = """
Generate the answer in clean markdown using this exact structure:

## Executive Interpretation
Write 3 to 4 concise sentences.

## Business Recommendations
Give exactly 5 numbered recommendations. Each needs:
- A bold recommendation title
- One short explanation
- One action the business should take

## Priority Actions
Give exactly 3 priority actions as a numbered list.

## Stakeholder Questions
Give exactly 2 stakeholder questions as a numbered list.

Formatting rules:
- Do not open with "Here are the recommendations."
- Do not repeat the same point twice.
- Do not invent numbers.
- Keep the output presentation-ready.
"""


# Provider handling now lives in src/llm_client.py so the supervisor and
# critic can share it. This agent just calls it.


# ------------------------------------------------------------------ context


def build_context_for_llm(
    requirement_result,
    profile,
    kpi_result,
    analysis_result,
    anomaly_result,
    trend_result=None,
    root_cause_result=None,
    explorer_result=None,
    conversation_history=None,
    triage_result=None,
):
    """Flatten prior agent output into one JSON-serialisable dict.

    The DataFrame is never sent. Only computed results are.
    """
    simplified_kpis = [
        {
            "kpi_name": kpi.get("kpi_name"),
            "value": kpi.get("value"),
            "formatted_value": format_kpi_value(kpi),
            "calculation": kpi.get("calculation"),
            "type": kpi.get("type"),
            "description": kpi.get("description"),
            "matches_requirement": kpi.get("requirement_match"),
        }
        for kpi in kpi_result.get("kpis", [])
    ]

    context = {
        "business_requirement": requirement_result.get("original_requirement"),
        "business_goal": requirement_result.get("business_goal"),
        "domain": requirement_result.get("domain"),
        "focus_areas": requirement_result.get("focus_areas"),
        "kpi_intent": requirement_result.get("suggested_kpi_intent"),
        "dataset_summary": {
            "rows": profile.get("rows"),
            "columns": profile.get("columns"),
            "duplicate_rows": profile.get("duplicate_rows"),
            "missing_values_total": profile.get("missing_values_total"),
            "data_readiness_score": profile.get("data_readiness_score"),
            "numeric_columns": profile.get("numeric_columns"),
            "dimension_columns": profile.get("possible_dimension_columns"),
            "date_columns": profile.get("date_columns"),
        },
        "kpis": simplified_kpis,
        "executive_summary": analysis_result.get("summary", []),
        "dimension_insights": analysis_result.get("dimension_insights", []),
        "risk_observations": analysis_result.get("risk_observations", []),
        "data_coverage_notes": analysis_result.get("data_coverage_notes", []),
        "anomalies": anomaly_result,
    }

    if root_cause_result and root_cause_result.get("root_cause_available"):
        context["root_cause_analysis"] = {
            "summary": root_cause_result.get("summary"),
            "hypotheses": root_cause_result.get("hypotheses", []),
            "data_gaps": root_cause_result.get("data_gaps", []),
        }

    if explorer_result and explorer_result.get("findings"):
        context["explorer_findings"] = explorer_result["findings"]

    if conversation_history:
        context["conversation_so_far"] = [
            {"role": t.get("role"), "content": t.get("content")}
            for t in conversation_history[-6:]
        ]

    if trend_result:
        context["trend_analysis"] = {
            "available": trend_result.get("trend_available"),
            "period_type": trend_result.get("period_type"),
            "insights": trend_result.get("trend_insights", []),
        }

    if triage_result:
        context["data_not_analysis_ready"] = triage_result

    return context


# --------------------------------------------------------------- rule-based


def generate_rule_based_recommendations(
    profile, kpi_result, analysis_result, anomaly_result, trend_result=None
):
    recommendations = []

    if profile.get("missing_values_total", 0) > 0:
        recommendations.append(
            "Review and handle missing values before using this dataset for "
            "final reporting."
        )

    if profile.get("duplicate_rows", 0) > 0:
        recommendations.append(
            "Validate or remove duplicate rows because they may inflate sales, "
            "cost, profit, and quantity totals."
        )

    for kpi in kpi_result.get("kpis", []):
        name = kpi.get("kpi_name", "")
        value = kpi.get("value")

        if value is None:
            continue

        if name == "Profit Margin" and value < 15:
            recommendations.append(
                "Profit margin appears low. Review pricing, discounting, "
                "product mix, and cost structure."
            )

        if name == "Discount to Sales Ratio" and value > 20:
            recommendations.append(
                "Discount-to-sales ratio appears high. Review discount "
                "approval rules and margin impact."
            )

    if trend_result and trend_result.get("trend_available"):
        recommendations.append(
            "Use the trend findings to separate one-off movements from "
            "sustained direction before setting targets."
        )

    if anomaly_result.get("business_anomalies"):
        recommendations.append(
            "Investigate business anomalies because they may indicate "
            "concentration risk, discount leakage, or underperforming segments."
        )

    if anomaly_result.get("numeric_anomalies"):
        recommendations.append(
            "Review numeric outliers before final analysis because extreme "
            "values may distort KPI totals and averages."
        )

    if analysis_result.get("dimension_insights"):
        recommendations.append(
            "Use the top and bottom performing dimensions to prioritize "
            "deeper root-cause analysis."
        )

    if not recommendations:
        recommendations.append(
            "The dataset appears suitable for initial analysis. Continue with "
            "trend, segment, and root-cause analysis."
        )

    return recommendations


# ------------------------------------------------------------------ the LLM


def generate_llm_recommendations(context, provider="auto"):
    """Try each provider in turn. Returns (output, provider_label, errors)."""
    user_prompt = (
        "Here is the business analysis context in JSON format:\n\n"
        f"{json.dumps(context, indent=2, default=str)}\n\n{OUTPUT_SPEC}"
    )

    return call_llm(SYSTEM_PROMPT, user_prompt, temperature=0.2, provider=provider)


def generate_recommendations(
    requirement_result,
    profile,
    kpi_result,
    analysis_result,
    anomaly_result,
    trend_result=None,
    root_cause_result=None,
    explorer_result=None,
    conversation_history=None,
    triage_result=None,
    use_llm=True,
    provider="auto",
):
    rule_based = generate_rule_based_recommendations(
        profile, kpi_result, analysis_result, anomaly_result, trend_result
    )

    if not use_llm:
        return {
            "source": "Rule-based Recommendation Agent",
            "provider": None,
            "recommendations": rule_based,
            "llm_output": None,
            "llm_errors": [],
        }

    context = build_context_for_llm(
        requirement_result,
        profile,
        kpi_result,
        analysis_result,
        anomaly_result,
        trend_result,
        root_cause_result,
        explorer_result,
        conversation_history,
        triage_result,
    )

    llm_output, provider_label, errors = generate_llm_recommendations(context, provider)

    if llm_output:
        return {
            "source": f"LLM Recommendation Agent ({provider_label})",
            "provider": provider_label,
            "recommendations": rule_based,
            "llm_output": llm_output,
            "llm_errors": errors,
        }

    return {
        "source": "Rule-based Recommendation Agent (no LLM provider available)",
        "provider": None,
        "recommendations": rule_based,
        "llm_output": None,
        "llm_errors": errors,
    }
