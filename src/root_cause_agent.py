"""Root Cause Agent.

The specialist that answers "why", which the rest of the system never did.

Split deliberately:
  - Evidence gathering is deterministic pandas. Which segment moved, by how
    much, and what share of the total change it explains.
  - Causal reasoning is the LLM. It receives only computed evidence and
    proposes explanations with confidence levels.

The model never calculates a contribution. It interprets one.
"""

import pandas as pd

from src.llm_client import any_provider_available, call_llm_json
from src.utils import (
    drop_missing_bucket,
    format_number,
    format_percent,
    get_metric_columns,
    get_usable_dimensions,
    grouped_frame,
    safe_divide,
)

SYSTEM = """
You are a business analyst investigating why a metric moved.

You are given evidence that has already been calculated. Do not compute
anything and do not invent figures. Use only the numbers provided.

For each hypothesis state how confident you are and which evidence supports
it. Be honest when the evidence is weak or when the data cannot distinguish
between competing explanations.

Reply with JSON only, no prose and no code fences:
{"hypotheses": [
   {"cause": "short statement",
    "confidence": "High|Medium|Low",
    "evidence": "which provided figures support this",
    "how_to_verify": "what the business should check"}],
 "data_gaps": ["what extra data would sharpen this", ...],
 "summary": "two or three sentences"}
"""


def _period_split_contributions(df, profile, metric_col, dim):
    """Which groups drove the change between the first and second half.

    Splits chronologically when a date column exists, otherwise by row order.
    Contribution share is each group's change divided by the total change.
    """
    date_cols = [c for c in profile.get("date_columns", []) if c in df.columns]

    working = df.copy()

    if date_cols:
        parsed = pd.to_datetime(working[date_cols[0]], errors="coerce")

        if parsed.notna().mean() >= 0.7:
            working = working.assign(_order=parsed).sort_values("_order")

    midpoint = len(working) // 2

    if midpoint < 2:
        return None

    first = grouped_frame(working.iloc[:midpoint], dim).groupby(dim)[metric_col].sum()
    second = grouped_frame(working.iloc[midpoint:], dim).groupby(dim)[metric_col].sum()

    first = drop_missing_bucket(first)
    second = drop_missing_bucket(second)

    combined = pd.DataFrame({"before": first, "after": second}).fillna(0.0)
    combined["change"] = combined["after"] - combined["before"]

    total_change = float(combined["change"].sum())

    if total_change == 0:
        return None

    combined["share_of_change"] = combined["change"] / total_change * 100
    combined = combined.reindex(combined["change"].abs().sort_values(ascending=False).index)

    rows = []

    for group, row in combined.head(5).iterrows():
        pct = safe_divide(row["change"], abs(row["before"])) if row["before"] else None

        rows.append({
            "group": str(group),
            "before": round(float(row["before"]), 2),
            "after": round(float(row["after"]), 2),
            "change": round(float(row["change"]), 2),
            "percent_change": round(pct * 100, 2) if pct is not None else None,
            "share_of_total_change": round(float(row["share_of_change"]), 2),
        })

    return {
        "dimension": dim,
        "total_change": round(total_change, 2),
        "top_contributors": rows,
    }


def gather_evidence(df, profile):
    """Deterministic. Everything the LLM is allowed to reason over."""
    metrics = get_metric_columns(profile)
    evidence = {"metrics_examined": [], "contributions": []}

    for role, label in (("sales", "Sales"), ("profit", "Profit")):
        column = metrics.get(role)

        if not column or column not in df.columns:
            continue

        evidence["metrics_examined"].append(label)

        for dim in get_usable_dimensions(df, profile, max_dimensions=3):
            contribution = _period_split_contributions(df, profile, column, dim)

            if contribution:
                contribution["metric"] = label
                evidence["contributions"].append(contribution)

    return evidence


def _deterministic_findings(evidence):
    """Readable output when no LLM is available. Facts, not causes."""
    findings = []

    for block in evidence.get("contributions", []):
        top = block["top_contributors"][0] if block["top_contributors"] else None

        if not top:
            continue

        direction = "increase" if block["total_change"] > 0 else "decrease"

        findings.append(
            f"{top['group']} accounts for "
            f"{format_percent(abs(top['share_of_total_change']))} of the total "
            f"{block['metric'].lower()} {direction} across {block['dimension']}, "
            f"moving from {format_number(top['before'], True)} to "
            f"{format_number(top['after'], True)}."
        )

    return findings


def analyze_root_cause(df, profile, kpi_result=None, analysis_result=None,
                       trend_result=None, anomaly_result=None, requirement_result=None):
    evidence = gather_evidence(df, profile)

    if not evidence["contributions"]:
        return {
            "root_cause_available": False,
            "hypotheses": [],
            "data_gaps": [],
            "summary": (
                "Not enough structure in the data to attribute changes to "
                "specific groups. A date column and at least one dimension "
                "column are needed."
            ),
            "evidence": evidence,
            "reasoner": None,
        }

    if not any_provider_available():
        return {
            "root_cause_available": True,
            "hypotheses": [
                {
                    "cause": finding,
                    "confidence": "Observed",
                    "evidence": "Computed contribution to total change.",
                    "how_to_verify": "Review this group with the business owner.",
                }
                for finding in _deterministic_findings(evidence)
            ],
            "data_gaps": ["An LLM is required to propose causal explanations."],
            "summary": (
                "Contribution analysis identified which groups drove the change. "
                "Causal interpretation requires a language model."
            ),
            "evidence": evidence,
            "reasoner": "deterministic",
        }

    user_prompt = (
        f"Business question:\n{(requirement_result or {}).get('original_requirement', 'General analysis')}\n\n"
        f"Implied question: {(requirement_result or {}).get('implied_question', 'not specified')}\n\n"
        f"Contribution evidence (already calculated):\n{evidence}\n\n"
        f"Trend findings:\n{(trend_result or {}).get('trend_insights', [])}\n\n"
        f"Anomalies detected:\n{(anomaly_result or {}).get('business_anomalies', [])}\n\n"
        "Why did the metrics move the way they did?"
    )

    parsed, label, errors = call_llm_json(SYSTEM, user_prompt, temperature=0.3)

    if not parsed:
        return {
            "root_cause_available": True,
            "hypotheses": [
                {"cause": f, "confidence": "Observed", "evidence": "Computed contribution.",
                 "how_to_verify": "Review with the business owner."}
                for f in _deterministic_findings(evidence)
            ],
            "data_gaps": [],
            "summary": "Causal reasoning unavailable. Showing computed contributions only.",
            "evidence": evidence,
            "reasoner": "deterministic (fallback)",
            "errors": errors,
        }

    hypotheses = [h for h in parsed.get("hypotheses", []) if isinstance(h, dict)]

    return {
        "root_cause_available": True,
        "hypotheses": hypotheses,
        "data_gaps": parsed.get("data_gaps", []),
        "summary": parsed.get("summary", ""),
        "evidence": evidence,
        "reasoner": label,
        "errors": errors,
    }
