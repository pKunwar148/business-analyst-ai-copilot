"""Explorer Agent — the tool-using specialist.

Every other specialist runs a fixed computation. This one is different: the
model is given a catalog of pandas tools and decides which to call, with which
arguments, and when it has enough to answer.

That is the difference between "the LLM is called by the workflow" and "the
LLM drives the workflow". The tools still do all the arithmetic.

The loop is bounded by MAX_STEPS so a confused model cannot run forever.
"""

import pandas as pd

from src.llm_client import any_provider_available, call_llm_json
from src.utils import (
    drop_missing_bucket,
    format_number,
    get_metric_columns,
    get_usable_dimensions,
    grouped_frame,
    safe_divide,
)

MAX_STEPS = 4


# ------------------------------------------------------------------- tools


def tool_top_groups(df, profile, dimension, metric, n=5, ascending=False):
    """Rank groups within a dimension by a metric."""
    if dimension not in df.columns or metric not in df.columns:
        return {"error": f"Unknown column: {dimension} or {metric}"}

    grouped = grouped_frame(df, dimension).groupby(dimension)[metric].sum()
    grouped = drop_missing_bucket(grouped).sort_values(ascending=ascending)

    return {
        "dimension": dimension,
        "metric": metric,
        "results": [
            {"group": str(k), "value": round(float(v), 2)}
            for k, v in grouped.head(int(n)).items()
        ],
    }


def tool_ratio_by_group(df, profile, dimension, numerator, denominator, n=5):
    """Compute a ratio per group, such as margin or discount rate."""
    for col in (dimension, numerator, denominator):
        if col not in df.columns:
            return {"error": f"Unknown column: {col}"}

    grouped = grouped_frame(df, dimension).groupby(dimension).agg(
        {numerator: "sum", denominator: "sum"}
    )
    grouped = drop_missing_bucket(grouped)
    grouped = grouped[grouped[denominator] != 0]

    if grouped.empty:
        return {"error": "No groups with a non-zero denominator."}

    ratio = (grouped[numerator] / grouped[denominator] * 100).sort_values(ascending=False)

    return {
        "dimension": dimension,
        "ratio": f"{numerator} / {denominator}",
        "results": [
            {"group": str(k), "percent": round(float(v), 2)}
            for k, v in ratio.head(int(n)).items()
        ],
    }


def tool_describe_metric(df, profile, metric):
    """Summary statistics for one numeric column."""
    if metric not in df.columns:
        return {"error": f"Unknown column: {metric}"}

    series = pd.to_numeric(df[metric], errors="coerce").dropna()

    if series.empty:
        return {"error": f"{metric} has no numeric values."}

    return {
        "metric": metric,
        "count": int(series.count()),
        "total": round(float(series.sum()), 2),
        "mean": round(float(series.mean()), 2),
        "median": round(float(series.median()), 2),
        "min": round(float(series.min()), 2),
        "max": round(float(series.max()), 2),
    }


def tool_compare_two_groups(df, profile, dimension, group_a, group_b, metric):
    """Direct comparison of two named groups on one metric."""
    for col in (dimension, metric):
        if col not in df.columns:
            return {"error": f"Unknown column: {col}"}

    temp = grouped_frame(df, dimension)
    values = {}

    for name in (group_a, group_b):
        subset = temp[temp[dimension].astype(str) == str(name)]
        values[str(name)] = round(float(subset[metric].sum()), 2) if not subset.empty else None

    a_val, b_val = values.get(str(group_a)), values.get(str(group_b))
    difference = None

    if a_val is not None and b_val is not None:
        gap = safe_divide(a_val - b_val, abs(b_val)) if b_val else None
        difference = round(gap * 100, 2) if gap is not None else None

    return {
        "dimension": dimension,
        "metric": metric,
        "values": values,
        "percent_difference": difference,
    }


TOOL_REGISTRY = {
    "top_groups": {
        "fn": tool_top_groups,
        "args": "dimension (str), metric (str), n (int), ascending (bool)",
        "purpose": "Rank groups within a dimension by a metric, highest or lowest first.",
    },
    "ratio_by_group": {
        "fn": tool_ratio_by_group,
        "args": "dimension (str), numerator (str), denominator (str), n (int)",
        "purpose": "Compute a percentage ratio per group, such as profit margin or discount rate.",
    },
    "describe_metric": {
        "fn": tool_describe_metric,
        "args": "metric (str)",
        "purpose": "Summary statistics for a numeric column: total, mean, median, min, max.",
    },
    "compare_two_groups": {
        "fn": tool_compare_two_groups,
        "args": "dimension (str), group_a (str), group_b (str), metric (str)",
        "purpose": "Compare two named groups directly on one metric.",
    },
}


SYSTEM = """
You are a data analyst with access to tools. You cannot see the data. You can
only learn about it by calling tools.

Each turn, either call one tool or finish. Do not guess values you have not
retrieved. Do not perform arithmetic yourself; the tools compute everything.

Reply with JSON only, no prose and no code fences.

To call a tool:
{"action": "call_tool", "tool": "tool_name", "arguments": {...}, "why": "one short sentence"}

To finish:
{"action": "finish", "findings": ["short factual statement", ...]}
"""


def _schema_hint(df, profile):
    metrics = get_metric_columns(profile)

    return {
        "numeric_columns": profile.get("numeric_columns", []),
        "dimension_columns": get_usable_dimensions(df, profile),
        "recognised_metrics": {k: v for k, v in metrics.items() if v},
    }


def _deterministic_exploration(df, profile):
    """Fallback when no LLM is available: a sensible fixed exploration."""
    metrics = get_metric_columns(profile)
    dimensions = get_usable_dimensions(df, profile, max_dimensions=2)

    steps, findings = [], []

    if metrics.get("sales"):
        result = tool_describe_metric(df, profile, metrics["sales"])
        steps.append({"tool": "describe_metric", "arguments": {"metric": metrics["sales"]},
                      "why": "Establish the scale of the main metric.", "result": result})

        if "total" in result:
            findings.append(
                f"{metrics['sales']} totals {format_number(result['total'], True)} "
                f"with a median of {format_number(result['median'], True)}."
            )

    if metrics.get("sales") and dimensions:
        result = tool_top_groups(df, profile, dimensions[0], metrics["sales"], 3)
        steps.append({"tool": "top_groups",
                      "arguments": {"dimension": dimensions[0], "metric": metrics["sales"], "n": 3},
                      "why": "Identify the leading groups.", "result": result})

        for row in result.get("results", []):
            findings.append(
                f"{row['group']} contributes {format_number(row['value'], True)} "
                f"of {metrics['sales']} within {dimensions[0]}."
            )

    return {
        "explorer_available": bool(steps),
        "steps": steps,
        "findings": findings,
        "explorer": "deterministic",
    }


def explore(df, profile, requirement_result=None, question=None):
    """Bounded tool-calling loop driven by the model."""
    if not any_provider_available():
        return _deterministic_exploration(df, profile)

    question = question or (requirement_result or {}).get("original_requirement", "")

    catalog = {
        name: {"purpose": spec["purpose"], "arguments": spec["args"]}
        for name, spec in TOOL_REGISTRY.items()
    }

    steps = []
    transcript = []

    for _ in range(MAX_STEPS):
        user_prompt = (
            f"Question to answer:\n{question}\n\n"
            f"Dataset schema:\n{_schema_hint(df, profile)}\n\n"
            f"Tools available:\n{catalog}\n\n"
            f"Tool results so far:\n{transcript or 'none yet'}\n\n"
            "Call one tool, or finish if you have enough."
        )

        parsed, label, errors = call_llm_json(SYSTEM, user_prompt, temperature=0.1)

        if not parsed:
            break

        if parsed.get("action") == "finish":
            findings = [str(f) for f in parsed.get("findings", []) if f]

            return {
                "explorer_available": True,
                "steps": steps,
                "findings": findings,
                "explorer": label,
            }

        tool_name = parsed.get("tool")
        spec = TOOL_REGISTRY.get(tool_name)

        if not spec:
            transcript.append({"error": f"Unknown tool: {tool_name}"})
            continue

        arguments = parsed.get("arguments", {}) or {}

        try:
            result = spec["fn"](df, profile, **arguments)
        except TypeError as exc:
            result = {"error": f"Bad arguments for {tool_name}: {exc}"}
        except Exception as exc:
            result = {"error": f"{type(exc).__name__}: {exc}"}

        step = {
            "tool": tool_name,
            "arguments": arguments,
            "why": parsed.get("why", ""),
            "result": result,
        }

        steps.append(step)
        transcript.append({"tool": tool_name, "result": result})

    # Ran out of steps without an explicit finish.
    return {
        "explorer_available": bool(steps),
        "steps": steps,
        "findings": [
            f"Called {s['tool']} with {s['arguments']}." for s in steps
        ],
        "explorer": "step limit reached",
    }
