import os
import json


def build_context_for_llm(
    requirement_result,
    profile,
    kpi_result,
    analysis_result,
    anomaly_result
):
    """
    Builds a clean context package for the LLM.
    The LLM should only explain and recommend based on already-calculated results.
    It should not calculate new numbers.
    """

    simplified_kpis = []

    for kpi in kpi_result.get("kpis", []):
        simplified_kpis.append({
            "kpi_name": kpi.get("kpi_name"),
            "value": kpi.get("value"),
            "calculation": kpi.get("calculation"),
            "type": kpi.get("type"),
            "description": kpi.get("description"),
            "requirement_match": kpi.get("requirement_match")
        })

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
            "date_columns": profile.get("date_columns")
        },
        "kpis": simplified_kpis,
        "executive_summary": analysis_result.get("summary", []),
        "dimension_insights": analysis_result.get("dimension_insights", []),
        "risk_observations": analysis_result.get("risk_observations", []),
        "anomalies": anomaly_result
    }

    return context


def generate_rule_based_recommendations(
    profile,
    kpi_result,
    analysis_result,
    anomaly_result
):
    recommendations = []

    if profile.get("missing_values_total", 0) > 0:
        recommendations.append(
            "Review and handle missing values before using this dataset for final reporting."
        )

    if profile.get("duplicate_rows", 0) > 0:
        recommendations.append(
            "Validate or remove duplicate rows because they may inflate sales, cost, profit, and quantity totals."
        )

    for kpi in kpi_result.get("kpis", []):
        kpi_name = kpi.get("kpi_name", "")
        value = kpi.get("value")

        if kpi_name == "Profit Margin" and value is not None and value < 15:
            recommendations.append(
                "Profit margin appears low. Review pricing, discounting, product mix, and cost structure."
            )

        if kpi_name == "Discount to Sales Ratio" and value is not None and value > 20:
            recommendations.append(
                "Discount-to-sales ratio appears high. Review discount approval rules and margin impact."
            )

    if anomaly_result.get("business_anomalies"):
        recommendations.append(
            "Investigate business anomalies because they may indicate concentration risk, discount leakage, or underperforming segments."
        )

    if anomaly_result.get("numeric_anomalies"):
        recommendations.append(
            "Review numeric outliers before final analysis because extreme values may distort KPI totals and averages."
        )

    if analysis_result.get("dimension_insights"):
        recommendations.append(
            "Use the top and bottom performing dimensions to prioritize deeper root-cause analysis."
        )

    if not recommendations:
        recommendations.append(
            "The dataset appears suitable for initial analysis. Continue with trend, segment, and root-cause analysis."
        )

    return recommendations



def generate_llm_recommendations(context):
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
        import os
        import json

        model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

        llm = ChatGoogleGenerativeAI(
            model=model_name,
            temperature=0.2
        )

        system_prompt = """
You are a senior business analyst helping convert analytical results into clear business recommendations.

Rules:
- Do not invent numbers.
- Use only the numbers, KPIs, insights, anomalies, and risks provided in the context.
- Be practical and business-focused.
- Mention data quality issues when they affect trust in the results.
- Keep the answer structured and concise.
"""
        user_prompt = f"""
Here is the business analysis context in JSON format:

{json.dumps(context, indent=2, default=str)}

Generate the answer in clean markdown using this exact structure:

## Executive Interpretation
Write 3 to 4 concise sentences.

## Business Recommendations
Give exactly 5 numbered recommendations.
Each recommendation should have:
- A bold recommendation title
- One short explanation
- One action the business should take

## Priority Actions
Give exactly 3 priority actions as a numbered list.

## Stakeholder Questions
Give exactly 2 stakeholder questions as a numbered list.

Formatting rules:
- Do not start with "Here are the recommendations."
- Do not repeat the same point multiple times.
- Do not invent numbers.
- Use only the provided analysis context.
- Keep the output concise and presentation-ready.
"""


        response = llm.invoke([
            ("system", system_prompt),
            ("human", user_prompt)
        ])

        return response.content

    except Exception as e:
        return f"LLM recommendation generation failed: {str(e)}"
    
def generate_recommendations(
    requirement_result,
    profile,
    kpi_result,
    analysis_result,
    anomaly_result,
    use_llm=True
):
    rule_based_recommendations = generate_rule_based_recommendations(
        profile,
        kpi_result,
        analysis_result,
        anomaly_result
    )

    if not use_llm:
        return {
            "source": "Rule-based Recommendation Agent",
            "recommendations": rule_based_recommendations,
            "llm_output": None
        }

    if not os.getenv("GOOGLE_API_KEY"):
        return {
            "source": "Rule-based Recommendation Agent because GOOGLE_API_KEY is not set",
            "recommendations": rule_based_recommendations,
            "llm_output": None
        }

    context = build_context_for_llm(
        requirement_result,
        profile,
        kpi_result,
        analysis_result,
        anomaly_result
    )

    llm_output = generate_llm_recommendations(context)

    return {
        "source": "LLM Recommendation Agent",
        "recommendations": rule_based_recommendations,
        "llm_output": llm_output
    }