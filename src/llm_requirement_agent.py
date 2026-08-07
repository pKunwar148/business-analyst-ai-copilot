"""Requirement Understanding Agent — LLM interpretation layer.

The original agent matched substrings: `if "sales" in requirement`. That fails
on anything indirect. "Our executives are worried about declining revenue"
contains no keyword from the Sales list except "revenue", and nothing at all
that signals urgency, time comparison, or the implied question "why".

This module asks a model to interpret instead. The keyword agent remains as
the fallback so the app still works with no API key.
"""

from src.llm_client import any_provider_available, call_llm_json
from src.requirement_agent import understand_requirement as keyword_understand

SYSTEM = """
You are a senior business analyst clarifying what a stakeholder actually wants
before any analysis begins.

Interpret intent, not keywords. Infer the implied question. If someone says
revenue is declining, they are asking why, not just for a revenue total.

Only list KPIs that the provided columns can actually support.

Reply with JSON only, no prose and no code fences:
{"domain": "exactly ONE of: Sales, Finance, Marketing, Operations, HR, Customer, General",
 "business_goal": "one short phrase",
 "priority": "High|Medium|Low",
 "focus_areas": ["Sales", "Profit", ...],
 "suggested_kpi_intent": ["Revenue Analysis", ...],
 "implied_question": "the real question behind the request",
"missing_information": ["at most 3, and only if genuinely unanswerable from the columns given", ...],
 "interpretation": "one or two sentences explaining your reading"}
"""


def understand_requirement_with_llm(requirement_text, profile=None):
    """Returns the same dict shape as the keyword agent, plus richer fields."""
    baseline = keyword_understand(requirement_text)
    baseline["interpreter"] = "keyword matching"

    if not any_provider_available():
        return baseline

    columns = []

    if profile:
        columns = (
            profile.get("numeric_columns", [])
            + profile.get("possible_dimension_columns", [])
            + profile.get("date_columns", [])
        )

    user_prompt = (
        f"Stakeholder request:\n{requirement_text}\n\n"
        f"Columns available in the dataset:\n{columns or 'not yet known'}\n\n"
        "Interpret this request."
    )

    parsed, label, errors = call_llm_json(SYSTEM, user_prompt, temperature=0.1)

    if not parsed:
        baseline["interpreter"] = "keyword matching (LLM unavailable)"
        baseline["llm_errors"] = errors

        return baseline

    def listy(key):
        value = parsed.get(key)

        return [str(v) for v in value] if isinstance(value, list) else []

    return {
        "original_requirement": requirement_text,
        "domain": parsed.get("domain") or baseline["domain"],
        "business_goal": parsed.get("business_goal") or baseline["business_goal"],
        "priority": parsed.get("priority", "Medium"),
        "focus_areas": listy("focus_areas") or baseline["focus_areas"],
        "suggested_kpi_intent": listy("suggested_kpi_intent") or baseline["suggested_kpi_intent"],
        "implied_question": parsed.get("implied_question", ""),
        "missing_information": listy("missing_information"),
        "interpretation": parsed.get("interpretation", ""),
        "interpreter": label,
        "llm_errors": errors,
    }
