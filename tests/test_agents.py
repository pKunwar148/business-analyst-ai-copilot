"""Tests for the copilot agents.

These focus on the edge cases that previously produced wrong output rather
than on the happy path, since the happy path was never the problem.
"""

import numpy as np
import pandas as pd
import pytest

from src.analysis_agent import generate_business_insights, generate_dimension_insights
from src.anomaly_agent import _concentration_threshold, detect_numeric_outliers
from src.copilot_graph import assess_data_quality
from src.data_profiling_agent import convert_numeric_like_columns, profile_data
from src.kpi_mapping_agent import map_kpis
from src.trend_agent import _ordered_periods, analyze_trends
from src.utils import MISSING_LABEL, find_column, matches_keyword, safe_divide


# ------------------------------------------------------------ numeric parsing


def test_currency_and_percent_are_converted():
    df = pd.DataFrame({
        "Sales": ["$1,234.00", "$2,500.50", "$900.25", "$1,000.00"],
        "Rate": ["45%", "50%", "55%", "60%"],
    })

    converted, warnings = convert_numeric_like_columns(df)

    assert converted["Sales"].sum() == pytest.approx(5634.75)
    assert converted["Rate"].sum() == pytest.approx(210.0)
    assert len(warnings) == 2


def test_parentheses_become_negative():
    df = pd.DataFrame({"Profit": ["(500.00)", "1200.00", "(250.50)", "800.00"]})

    converted, _ = convert_numeric_like_columns(df)

    assert converted["Profit"].iloc[0] == pytest.approx(-500.0)
    assert converted["Profit"].iloc[2] == pytest.approx(-250.5)


def test_genuine_text_column_is_left_alone():
    """Below the 0.6 success threshold the column must stay text."""
    df = pd.DataFrame({
        "Comment": ["good", "bad", "average", "12", "34", "excellent"],
    })

    converted, _ = convert_numeric_like_columns(df)

    # pandas 3 uses StringDtype where pandas 2 used object, so assert the
    # property that matters rather than the exact dtype.
    assert not pd.api.types.is_numeric_dtype(converted["Comment"])


def test_column_named_product_cost_is_still_converted():
    """Regression: substring matching skipped this because of 'product'."""
    df = pd.DataFrame({"Product Cost": ["$100.00", "$200.00", "$300.00"]})

    converted, _ = convert_numeric_like_columns(df)

    assert pd.api.types.is_numeric_dtype(converted["Product Cost"])
    assert converted["Product Cost"].sum() == pytest.approx(600.0)


# ---------------------------------------------------------- keyword matching


def test_matches_keyword_uses_word_boundaries():
    assert matches_keyword("Order ID", ["id"])
    assert not matches_keyword("Paid Amount", ["id"])
    assert not matches_keyword("Product Cost", ["product cost extra"])


def test_find_column_returns_none_when_absent():
    assert find_column(["Alpha", "Beta"], ["sales", "revenue"]) is None


# --------------------------------------------------------------- safe_divide


def test_safe_divide_handles_zero_and_nan():
    assert safe_divide(10, 0) is None
    assert safe_divide(np.nan, 5) is None
    assert safe_divide(10, 4) == pytest.approx(2.5)


# ---------------------------------------------------------------------- KPIs


def _kpi_frame():
    return pd.DataFrame({
        "Sales": [100.0, 200.0, 300.0, 400.0],
        "Profit": [10.0, 20.0, 30.0, 40.0],
        "COGS": [60.0, 120.0, 180.0, 240.0],
        "Units Sold": [1, 2, 3, 4],
    })


def test_kpi_values_are_correct():
    df = _kpi_frame()
    profile = {"numeric_columns": list(df.columns)}

    kpis = {k["kpi_name"]: k["value"] for k in map_kpis(df, profile)["kpis"]}

    assert kpis["Total Sales"] == pytest.approx(1000.0)
    assert kpis["Profit Margin"] == pytest.approx(10.0)
    assert kpis["Gross Margin"] == pytest.approx(40.0)
    assert kpis["Average Revenue per Unit"] == pytest.approx(100.0)


def test_kpi_survives_empty_dataframe():
    df = pd.DataFrame({"Sales": pd.Series(dtype=float)})

    result = map_kpis(df, {"numeric_columns": ["Sales"]})

    assert all(k["value"] in (None, 0.0) for k in result["kpis"])


def test_satisfaction_score_produces_a_kpi():
    """Regression: profiler advertised score columns the KPI agent ignored."""
    df = pd.DataFrame({"Satisfaction Score": [1.0, 2.0, 3.0, 4.0]})

    names = [k["kpi_name"] for k in map_kpis(df, {"numeric_columns": ["Satisfaction Score"]})["kpis"]]

    assert "Average Satisfaction Score" in names


# ------------------------------------------------------------------ outliers


def test_outlier_bounds_are_not_negative_for_positive_metrics():
    # Needs a non-zero IQR, so the bulk must vary.
    values = [100.0 + i for i in range(20)] + [100000.0]
    df = pd.DataFrame({"Sales": values})
    profile = {"numeric_columns": ["Sales"]}

    messages = detect_numeric_outliers(df, profile)

    assert messages
    assert "-" not in messages[0].split("above")[-1]


def test_outliers_skipped_when_too_few_rows():
    df = pd.DataFrame({"Sales": [1.0, 2.0, 900.0]})

    assert detect_numeric_outliers(df, {"numeric_columns": ["Sales"]}) == []


# ------------------------------------------------------------- concentration


def test_concentration_threshold_scales_with_group_count():
    """With 3 groups a 40% share is normal, not an anomaly."""
    assert _concentration_threshold(3) > 0.6
    assert _concentration_threshold(10) < 0.4
    assert _concentration_threshold(1) is None


# ------------------------------------------------------------- missing bucket


def test_missing_dimension_values_excluded_from_rankings():
    df = pd.DataFrame({
        "Segment": ["A", "A", "B", "B", None, None],
        "Sales": [500.0, 500.0, 300.0, 300.0, 1.0, 1.0],
    })
    profile = {
        "numeric_columns": ["Sales"],
        "possible_dimension_columns": ["Segment"],
        "categorical_columns": ["Segment"],
    }

    insights = generate_dimension_insights(df, profile)

    assert insights
    assert all(MISSING_LABEL not in line for line in insights)


def test_missing_values_reported_as_coverage_note():
    df = pd.DataFrame({
        "Segment": ["A", "A", "B", None],
        "Sales": [10.0, 20.0, 30.0, 40.0],
    })
    profile = {
        "numeric_columns": ["Sales"],
        "possible_dimension_columns": ["Segment"],
        "categorical_columns": ["Segment"],
        "missing_values_total": 1,
        "duplicate_rows": 0,
    }

    notes = generate_business_insights(df, profile, {"kpis": []})["data_coverage_notes"]

    assert any("Segment" in n for n in notes)


# -------------------------------------------------------------------- trends


def test_months_sort_chronologically_not_alphabetically():
    ordered = _ordered_periods(["March", "January", "February"], "Month")

    assert ordered == ["January", "February", "March"]


def test_trend_detected_from_date_column():
    df = pd.DataFrame({
        "Order Date": pd.date_range("2025-01-01", periods=12, freq="MS"),
        "Sales": [100.0 * (i + 1) for i in range(12)],
    })
    profile = {
        "numeric_columns": ["Sales"],
        "date_columns": ["Order Date"],
        "time_columns": ["Order Date"],
    }

    result = analyze_trends(df, profile)

    assert result["trend_available"]
    assert any("increased" in line for line in result["trend_insights"])


def test_trend_absent_without_time_columns():
    df = pd.DataFrame({"Sales": [1.0, 2.0, 3.0]})

    result = analyze_trends(df, {"numeric_columns": ["Sales"], "date_columns": [], "time_columns": []})

    assert result["trend_available"] is False
    assert result["note"]


# ------------------------------------------------------------- routing logic


def test_router_sends_unusable_data_to_triage():
    state = {"profile": {"rows": 5, "numeric_columns": [], "possible_kpi_columns": [], "data_readiness_score": 70}}

    assert assess_data_quality(state) == "data_triage_agent"


def test_router_sends_good_data_to_supervisor():
    state = {"profile": {"rows": 100, "numeric_columns": ["Sales"], "possible_kpi_columns": ["Sales"], "data_readiness_score": 90}}

    assert assess_data_quality(state) == "supervisor"


# ------------------------------------------------------------------ profiling


def test_duplicate_column_names_are_made_unique():
    df = pd.DataFrame([[1, 2, 3]], columns=["Sales", "Sales", "Cost"])

    profile, cleaned = profile_data(df)

    assert len(set(cleaned.columns)) == 3
    assert profile["columns"] == 3


# --------------------------------------------------- supervisor / multi-agent

import json

from src import llm_client
from src.supervisor_agent import (
    MAX_REVISIONS,
    fallback_plan,
    next_specialist,
    review_findings,
)


@pytest.fixture
def clear_hook():
    yield
    llm_client.set_test_hook(None)


def _sample_frame():
    return pd.DataFrame({
        "Order Date": pd.date_range("2025-01-01", periods=12, freq="MS"),
        "Region": ["North", "South"] * 6,
        "Sales": [100.0 * (i + 1) for i in range(12)],
        "Profit": [10.0 * (i + 1) for i in range(12)],
    })


def test_fallback_plan_skips_trend_without_time_columns():
    profile = {
        "numeric_columns": ["Sales"],
        "possible_dimension_columns": ["Region"],
        "date_columns": [],
        "time_columns": [],
    }

    assert "trend_agent" not in fallback_plan(profile)


def test_fallback_plan_includes_trend_with_dates():
    profile = {
        "numeric_columns": ["Sales"],
        "possible_dimension_columns": ["Region"],
        "date_columns": ["Order Date"],
        "time_columns": ["Order Date"],
    }

    assert "trend_agent" in fallback_plan(profile)


def test_fallback_plan_never_empty():
    assert fallback_plan({}) == ["kpi_agent"]


def test_next_specialist_skips_completed():
    assert next_specialist(["a", "b", "c"], ["a"]) == "b"
    assert next_specialist(["a"], ["a"]) is None


def test_supervisor_plan_controls_which_specialists_run(clear_hook):
    """A narrow plan must produce a narrow execution path."""
    def stub(system, user):
        if "supervisor of a business analysis team" in system:
            return json.dumps({"plan": ["kpi_agent"], "reasoning": "KPIs only."})
        if "You review a business analysis" in system:
            return json.dumps({"satisfied": True, "gaps": [], "rerun": [], "assessment": "Fine."})
        return "narrative"

    llm_client.set_test_hook(stub)

    from src.copilot_graph import run_copilot

    result = run_copilot(_sample_frame(), "just the headline numbers")

    assert result["completed_agents"] == ["kpi_agent"]
    assert result["trend_result"]["trend_available"] is False


def test_critic_can_force_a_second_pass(clear_hook):
    """The graph must be able to cycle back to the supervisor."""
    state = {"critic_calls": 0}

    def stub(system, user):
        if "supervisor of a business analysis team" in system:
            return json.dumps({"plan": ["kpi_agent"], "reasoning": "Start small."})
        if "You review a business analysis" in system:
            state["critic_calls"] += 1
            if state["critic_calls"] == 1:
                return json.dumps({
                    "satisfied": False,
                    "gaps": ["No trend analysis"],
                    "rerun": ["trend_agent"],
                    "assessment": "Needs trend.",
                })
            return json.dumps({"satisfied": True, "gaps": [], "rerun": [], "assessment": "Good."})
        return "narrative"

    llm_client.set_test_hook(stub)

    from src.copilot_graph import run_copilot

    result = run_copilot(_sample_frame(), "how are sales trending")

    assert result["revision_count"] == 1
    assert "trend_agent" in result["completed_agents"]


def test_critic_stops_at_revision_limit():
    state = {"revision_count": MAX_REVISIONS, "profile": {}, "completed_agents": []}

    critique = review_findings(state)

    assert critique["satisfied"] is True
    assert critique["reviewer"] == "limit"


def test_malformed_llm_plan_falls_back_safely(clear_hook):
    """A model returning junk must not break the run."""
    def stub(system, user):
        if "supervisor of a business analysis team" in system:
            return "I am not JSON at all."
        if "You review a business analysis" in system:
            return json.dumps({"satisfied": True, "gaps": [], "rerun": [], "assessment": "ok"})
        return "narrative"

    llm_client.set_test_hook(stub)

    from src.copilot_graph import run_copilot

    result = run_copilot(_sample_frame(), "sales performance")

    assert result["completed_agents"]
    assert "kpi_agent" in result["completed_agents"]


# ------------------------------------------------- root cause / explorer / memory

from src.explorer_agent import MAX_STEPS, explore, tool_ratio_by_group, tool_top_groups
from src.root_cause_agent import analyze_root_cause, gather_evidence


def _attribution_frame():
    return pd.DataFrame({
        "Order Date": pd.date_range("2025-01-01", periods=20, freq="D"),
        "Region": ["North"] * 10 + ["South"] * 10,
        "Sales": [100.0] * 10 + [500.0] * 10,
        "Profit": [10.0] * 10 + [50.0] * 10,
    })


def test_contribution_shares_sum_to_one_hundred():
    profile = {
        "numeric_columns": ["Sales", "Profit"],
        "possible_dimension_columns": ["Region"],
        "categorical_columns": ["Region"],
        "date_columns": ["Order Date"],
        "time_columns": ["Order Date"],
    }

    evidence = gather_evidence(_attribution_frame(), profile)
    block = evidence["contributions"][0]
    total = sum(r["share_of_total_change"] for r in block["top_contributors"])

    assert total == pytest.approx(100.0, abs=0.5)


def test_root_cause_needs_a_dimension():
    df = pd.DataFrame({"Sales": [1.0, 2.0, 3.0, 4.0]})

    result = analyze_root_cause(df, {"numeric_columns": ["Sales"]})

    assert result["root_cause_available"] is False


def test_explorer_tools_exclude_missing_bucket():
    df = pd.DataFrame({
        "Region": ["North", "South", None],
        "Sales": [100.0, 200.0, 999.0],
    })

    result = tool_top_groups(df, {}, "Region", "Sales", 5)
    groups = [r["group"] for r in result["results"]]

    assert MISSING_LABEL not in groups


def test_explorer_tool_reports_unknown_column():
    df = pd.DataFrame({"Sales": [1.0]})

    assert "error" in tool_top_groups(df, {}, "Nope", "Sales")


def test_ratio_tool_handles_zero_denominator():
    df = pd.DataFrame({"Region": ["A", "B"], "Discount": [5.0, 5.0], "Sales": [0.0, 0.0]})

    assert "error" in tool_ratio_by_group(df, {}, "Region", "Discount", "Sales")


def test_explorer_loop_is_bounded(clear_hook):
    """A model that never finishes must still terminate."""
    def stub(system, user):
        return json.dumps({
            "action": "call_tool",
            "tool": "describe_metric",
            "arguments": {"metric": "Sales"},
            "why": "again",
        })

    llm_client.set_test_hook(stub)

    profile = {"numeric_columns": ["Sales"], "possible_dimension_columns": ["Region"],
               "categorical_columns": ["Region"]}

    result = explore(_attribution_frame(), profile, question="anything")

    assert len(result["steps"]) == MAX_STEPS


def test_explorer_survives_bad_tool_arguments(clear_hook):
    state = {"n": 0}

    def stub(system, user):
        state["n"] += 1
        if state["n"] == 1:
            return json.dumps({"action": "call_tool", "tool": "top_groups",
                               "arguments": {"nonsense": 1}, "why": "bad call"})
        return json.dumps({"action": "finish", "findings": ["recovered"]})

    llm_client.set_test_hook(stub)

    profile = {"numeric_columns": ["Sales"], "possible_dimension_columns": ["Region"],
               "categorical_columns": ["Region"]}

    result = explore(_attribution_frame(), profile, question="anything")

    assert result["findings"] == ["recovered"]


def test_requirement_agent_falls_back_without_llm():
    from src.llm_requirement_agent import understand_requirement_with_llm

    result = understand_requirement_with_llm("analyze sales performance")

    assert result["interpreter"] == "keyword matching"
    assert result["domain"]


def test_followup_reuses_previous_results(clear_hook):
    """Carried findings must survive a turn where their agent does not run."""
    def stub(system, user):
        if "clarifying what a stakeholder" in system:
            return json.dumps({"domain": "Sales", "business_goal": "Check", "priority": "Low",
                               "focus_areas": [], "suggested_kpi_intent": [],
                               "implied_question": "", "missing_information": [],
                               "interpretation": ""})
        if "supervisor of a business analysis team" in system:
            return json.dumps({"plan": ["trend_agent"], "reasoning": "Only trend needed."})
        if "You review a business analysis" in system:
            return json.dumps({"satisfied": True, "gaps": [], "rerun": [], "assessment": "ok"})
        return "narrative"

    llm_client.set_test_hook(stub)

    from src.copilot_graph import run_copilot

    df = _attribution_frame()
    first = {"kpi_result": {"total_kpis_detected": 7, "kpis": [{"kpi_name": "Total Sales", "value": 6000.0}]}}

    result = run_copilot(df, "how is it trending", previous_result=first)

    assert result["completed_agents"] == ["trend_agent"]
    assert result["kpi_result"]["total_kpis_detected"] == 7
