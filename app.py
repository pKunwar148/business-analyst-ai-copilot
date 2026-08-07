import os
from pathlib import Path

import pandas as pd
import streamlit as st

from src.copilot_graph import run_copilot
from src.kpi_mapping_agent import format_kpi_value

SAMPLE_CSV = Path(__file__).parent / "sample_data" / "business_sample_data.csv"

st.set_page_config(page_title="Business Analyst AI Copilot", layout="wide")


# --------------------------------------------------------------------- keys


def configure_api_keys():
    """Resolve credentials from Streamlit secrets, then the sidebar.

    Secrets power the hosted demo. The sidebar lets a visitor supply their own
    key so the demo does not stop working when the shared quota is exhausted.
    """
    for name in ("GOOGLE_API_KEY", "GITHUB_TOKEN", "GEMINI_MODEL", "GITHUB_MODEL"):
        try:
            if name in st.secrets and not os.getenv(name):
                os.environ[name] = str(st.secrets[name])
        except Exception:
            pass

    with st.sidebar:
        st.header("LLM settings")

        user_key = st.text_input(
            "Gemini API key (optional)",
            type="password",
            help="Leave blank to use the shared demo key. Get one free at aistudio.google.com.",
        )

        if user_key:
            os.environ["GOOGLE_API_KEY"] = user_key.strip()

        github_token = st.text_input(
            "GitHub token (optional fallback)",
            type="password",
            help="Enables OpenAI models via GitHub Models if Gemini is unavailable.",
        )

        if github_token:
            os.environ["GITHUB_TOKEN"] = github_token.strip()

        available = []

        if os.getenv("GOOGLE_API_KEY"):
            available.append("Gemini")

        if os.getenv("GITHUB_TOKEN"):
            available.append("GitHub Models")

        if available:
            st.success("Available: " + ", ".join(available))
        else:
            st.info("No LLM key found. The app will run with rule-based recommendations.")

    return bool(available)


# ----------------------------------------------------------------- displays


def md(text):
    """Escape dollar signs before writing generated text.

    Streamlit renders text between two $ symbols as LaTeX, which mangled any
    sentence containing two currency amounts.
    """
    return str(text).replace("$", "\\$")


def show_column_list(title, columns, empty_message):
    st.markdown(f"**{title}**")

    if columns:
        for col in columns:
            st.write(f"• {md(col)}")
    else:
        st.info(empty_message)


def show_triage(triage_result):
    st.error("This dataset is not ready for automated analysis.")

    st.markdown("**Why**")
    for reason in triage_result.get("reasons", []):
        st.write(f"• {md(reason)}")

    st.markdown("**How to fix it**")
    for suggestion in triage_result.get("suggestions", []):
        st.write(f"• {md(suggestion)}")

    with st.expander("Columns detected in the file"):
        st.write(", ".join(triage_result.get("columns_seen", [])) or "None")


def show_supervisor_trace(result):
    """The real execution trace, not a hardcoded list."""
    st.subheader("Supervisor Trace")

    plan = result.get("plan", [])
    completed = result.get("completed_agents", [])
    critique = result.get("critique", {})

    cols = st.columns(3)
    cols[0].metric("Specialists Planned", len(plan))
    cols[1].metric("Specialists Run", len(completed))
    cols[2].metric("Revision Rounds", result.get("revision_count", 0))

    with st.expander("Step-by-step dispatch log"):
        for line in result.get("supervisor_log", []):
            st.write(f"• {md(line)}")

    if critique:
        st.markdown("**Critic verdict**")

        if critique.get("reviewer") == "limit":
            st.info(md(critique.get("assessment", "Revision limit reached.")))
        elif critique.get("satisfied"):
            st.success(md(critique.get("assessment", "Analysis accepted.")))
        else:
            st.warning(md(critique.get("assessment", "Gaps remain.")))

        for gap in critique.get("gaps", []):
            st.write(f"• Gap identified: {md(gap)}")


def show_root_cause(root_cause_result):
    if not root_cause_result.get("root_cause_available"):
        return

    st.subheader("Root Cause Agent")

    if root_cause_result.get("summary"):
        st.write(md(root_cause_result["summary"]))

    for hypothesis in root_cause_result.get("hypotheses", []):
        with st.container(border=True):
            st.markdown(f"**{md(hypothesis.get('cause', 'Unnamed hypothesis'))}**")

            cols = st.columns([1, 3])
            cols[0].write(f"Confidence: {hypothesis.get('confidence', 'Unknown')}")
            cols[1].write(f"Evidence: {md(hypothesis.get('evidence', 'Not stated'))}")

            if hypothesis.get("how_to_verify"):
                st.caption(f"How to verify: {md(hypothesis['how_to_verify'])}")

    if root_cause_result.get("data_gaps"):
        st.markdown("**Data that would sharpen this**")
        for gap in root_cause_result["data_gaps"]:
            st.write(f"• {md(gap)}")


def show_explorer(explorer_result):
    if not explorer_result.get("explorer_available"):
        return

    st.subheader("Explorer Agent (tool-using)")
    st.caption(f"Driven by {explorer_result.get('explorer')}.")

    for index, step in enumerate(explorer_result.get("steps", []), start=1):
        with st.expander(f"Step {index}: called `{step['tool']}`"):
            if step.get("why"):
                st.write(f"Reason: {step['why']}")

            st.write("Arguments:")
            st.json(step.get("arguments", {}))
            st.write("Result:")
            st.json(step.get("result", {}))

    if explorer_result.get("findings"):
        st.markdown("**Findings**")
        for finding in explorer_result["findings"]:
            st.write(f"• {md(finding)}")


def show_requirement_results(requirement_result):
    st.subheader("Requirement Understanding Agent")
    st.caption(f"Interpreted by {requirement_result.get('interpreter', 'unknown')}.")

    if requirement_result.get("interpretation"):
        st.info(md(requirement_result["interpretation"]))

    if requirement_result.get("implied_question"):
        st.write(f"**Implied Question:** {md(requirement_result['implied_question'])}")

    st.write(f"**Business Goal:** {requirement_result['business_goal']}")
    st.write(f"**Domain:** {requirement_result['domain']}")

    if requirement_result.get("priority"):
        st.write(f"**Priority:** {requirement_result['priority']}")

    show_column_list("Focus Areas", requirement_result["focus_areas"], "No specific focus area detected.")
    show_column_list("Suggested KPI Intent", requirement_result["suggested_kpi_intent"], "No KPI intent detected.")

    st.markdown("**Missing Information**")

    if requirement_result["missing_information"]:
        for item in requirement_result["missing_information"]:
            st.warning(md(item))
    else:
        st.success("Requirement has enough context for initial analysis.")


def show_dataset_summary(profile):
    st.subheader("Dataset Summary")

    cols = st.columns(5)
    cols[0].metric("Rows", profile["rows"])
    cols[1].metric("Columns", profile["columns"])
    cols[2].metric("Duplicate Rows", profile["duplicate_rows"])
    cols[3].metric("Missing Values", profile["missing_values_total"])
    cols[4].metric("Readiness Score", f"{profile['data_readiness_score']}/100")


def show_data_structure(profile):
    st.subheader("Data Structure Summary")

    left, right = st.columns(2)

    with left:
        show_column_list("Measures / Numeric Columns", profile["numeric_columns"], "No numeric columns detected.")
        show_column_list("Date Columns", profile["date_columns"], "No date columns detected.")

    with right:
        show_column_list("Dimensions / Categorical Columns", profile["categorical_columns"], "No categorical columns detected.")
        show_column_list("Time Hierarchy Columns", profile["time_columns"], "No time hierarchy columns detected.")


def show_data_quality(profile):
    st.subheader("Data Quality Observations")

    if profile["warnings"]:
        for warning in profile["warnings"]:
            st.info(md(warning))
    else:
        st.success("No major data quality issues detected.")


def show_kpi_results(kpi_result):
    st.subheader("KPI Mapping Agent")
    st.write(f"**Total KPIs Detected:** {kpi_result['total_kpis_detected']}")

    if not kpi_result["kpis"]:
        st.warning("No KPIs were detected from the uploaded dataset.")
        return

    for kpi in kpi_result["kpis"]:
        with st.container(border=True):
            st.markdown(f"### {kpi['kpi_name']}")

            if kpi.get("requirement_match"):
                st.success("Recommended based on your business requirement")

            cols = st.columns(3)
            cols[0].metric("Value", format_kpi_value(kpi))
            cols[1].write(f"**Type:** {kpi['type']}")
            cols[2].write(f"**Column:** {kpi['column']}")

            st.write(f"**Calculation:** `{kpi['calculation']}`")
            st.write(md(kpi["description"]))


def _fmt(value, currency):
    if value is None:
        return "n/a"

    return f"${value:,.0f}" if currency else f"{value:,.0f}"


def show_trend_results(trend_result):
    """Cards first, then at most three short lines per metric.

    The previous version printed twelve dense sentences in one block, which
    buried the one number a reader actually wants: the direction of travel.
    """
    st.subheader("Trend Analysis Agent")

    if not trend_result.get("trend_available"):
        st.info(md(trend_result.get("note", "No trend analysis available.")))
        return

    st.caption(f"Computed by {trend_result['period_type']}.")

    summaries = trend_result.get("summaries", [])
    series = trend_result.get("series", {})

    if not summaries:
        for item in trend_result.get("trend_insights", []):
            st.write(f"• {md(item)}")
        return

    tabs = st.tabs([s["metric"] for s in summaries])

    for tab, summary in zip(tabs, summaries):
        with tab:
            currency = summary["currency"]
            change = summary["overall_change_pct"]
            half = summary["half_over_half_pct"]

            cols = st.columns(3)

            cols[0].metric(
                f"{summary['first_period']} to {summary['last_period']}",
                _fmt(summary["last_value"], currency),
                f"{change:+.1f}%" if change is not None else None,
            )
            cols[1].metric("Peak", _fmt(summary["peak_value"], currency), summary["peak_period"], delta_color="off")
            cols[2].metric("Low", _fmt(summary["trough_value"], currency), summary["trough_period"], delta_color="off")

            data = series.get(summary["metric"])

            if data:
                st.line_chart(
                    pd.DataFrame({summary["metric"]: data["values"]}, index=data["periods"])
                )

            if half is not None:
                direction = "strengthening" if half > 0 else "weakening"
                st.write(
                    f"• Second half of the period ran **{abs(half):.1f}% "
                    f"{'above' if half > 0 else 'below'}** the first half, "
                    f"indicating a {direction} trend."
                )

            if summary["biggest_move_period"] and summary["biggest_move_pct"] is not None:
                move = summary["biggest_move_pct"]
                st.write(
                    f"• Sharpest movement in **{summary['biggest_move_period']}**, "
                    f"{'up' if move > 0 else 'down'} {abs(move):.1f}% on the "
                    f"previous {summary['period_type']}."
                )

            st.caption(
                "Start and end points are single periods and can be noisy. "
                "The half-over-half comparison is the more reliable signal."
            )


def show_analysis_results(analysis_result):
    st.subheader("Business Insights Agent")

    st.markdown("**Executive Summary**")
    for item in analysis_result["summary"] or ["No summary insights generated."]:
        st.write(f"• {md(item)}")

    st.markdown("**Dimension-Level Insights**")
    for item in analysis_result["dimension_insights"] or ["No dimension-level insights generated."]:
        st.write(f"• {md(item)}")

    if analysis_result.get("data_coverage_notes"):
        st.markdown("**Data Coverage Notes**")
        for item in analysis_result["data_coverage_notes"]:
            st.info(md(item))

    st.markdown("**Risk / Attention Areas**")

    if analysis_result["risk_observations"]:
        for item in analysis_result["risk_observations"]:
            st.warning(md(item))
    else:
        st.success("No major risk observations detected.")


def show_anomaly_results(anomaly_result):
    st.subheader("Anomaly Detection Agent")
    st.metric("Total Anomalies Detected", anomaly_result.get("total_anomalies_detected", 0))

    sections = [
        ("Potential Numeric Outliers", "numeric_anomalies", st.warning, "No major numeric outliers detected."),
        ("Business Anomalies", "business_anomalies", st.warning, "No major business anomalies detected."),
        ("Data Quality Anomalies", "data_quality_anomalies", st.info, "No major data quality anomalies detected."),
    ]

    for title, key, renderer, empty_message in sections:
        st.markdown(f"**{title}**")

        if anomaly_result.get(key):
            for item in anomaly_result[key]:
                renderer(md(item))
        else:
            st.success(empty_message)


def show_recommendation_results(recommendation_result):
    st.subheader("Recommendation Agent")

    source = recommendation_result.get("source", "Unknown source")

    if recommendation_result.get("llm_output"):
        st.success(f"Source: {source}")
    else:
        st.info(f"Source: {source}")

    st.markdown("### Rule-Based Recommendations")
    for item in recommendation_result.get("recommendations", []):
        st.write(f"• {md(item)}")

    llm_output = recommendation_result.get("llm_output")

    if llm_output:
        st.markdown("### LLM-Generated Business Recommendations")
        with st.container(border=True):
            st.markdown(md(llm_output))
    else:
        st.info(
            "No LLM output. Add a Gemini key or GitHub token in the sidebar to "
            "enable AI-generated recommendations."
        )

        if recommendation_result.get("llm_errors"):
            with st.expander("Provider attempts"):
                for error in recommendation_result["llm_errors"]:
                    st.write(f"• {error}")


def render_report(result, original_df):
    if result.get("data_usable") is False:
        show_triage(result["triage_result"])
        show_dataset_summary(result["profile"])
        show_recommendation_results(result["recommendation_result"])
        return

    show_supervisor_trace(result)
    show_requirement_results(result["requirement_result"])
    show_dataset_summary(result["profile"])
    show_data_structure(result["profile"])
    show_data_quality(result["profile"])

    with st.expander("Preview Cleaned Data"):
        st.dataframe(result["cleaned_df"].head(), use_container_width=True)

    show_kpi_results(result["kpi_result"])
    show_trend_results(result["trend_result"])
    show_analysis_results(result["analysis_result"])
    show_anomaly_results(result["anomaly_result"])
    show_root_cause(result.get("root_cause_result", {}))
    show_explorer(result.get("explorer_result", {}))
    show_recommendation_results(result["recommendation_result"])


# --------------------------------------------------------------------- main

configure_api_keys()

st.title("Business Analyst AI Copilot")
st.markdown(
    "Upload a CSV and describe what you want to analyze. A supervisor agent "
    "plans which specialists to run, dispatches them, and a critic agent "
    "reviews the result and can send work back for another pass."
)

business_requirement = st.text_area(
    "Enter your business requirement",
    value="I want to analyze sales performance, profit margin, and discount impact by country, product, and customer segment over time.",
)

uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

use_sample = False

if uploaded_file is None and SAMPLE_CSV.exists():
    use_sample = st.checkbox("Use the bundled sample dataset instead", value=False)

df = None

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
elif use_sample:
    df = pd.read_csv(SAMPLE_CSV)

if df is not None:
    df.columns = df.columns.astype(str).str.strip()

    if st.session_state.get("dataset_signature") != tuple(df.columns):
        st.session_state["dataset_signature"] = tuple(df.columns)
        st.session_state["history"] = []
        st.session_state["last_result"] = None

    st.session_state.setdefault("history", [])
    st.session_state.setdefault("last_result", None)

    with st.expander("Data Preview"):
        st.dataframe(df.head(), use_container_width=True)

    cols = st.columns([3, 1])

    run_clicked = cols[0].button("Run AI Copilot", type="primary", use_container_width=True)

    if cols[1].button("Clear conversation", use_container_width=True):
        st.session_state["history"] = []
        st.session_state["last_result"] = None
        st.rerun()

    follow_up = None

    if st.session_state["last_result"] is not None:
        st.divider()
        st.caption(
            "Ask a follow-up. The supervisor sees the previous findings and "
            "plans only the additional work needed."
        )
        follow_up = st.chat_input("Follow-up question, e.g. 'now compare that to Europe'")

    question = None
    previous = None

    if run_clicked:
        if not business_requirement.strip():
            st.error("Please enter a business requirement before running the copilot.")
        else:
            question = business_requirement
            st.session_state["history"] = []
    elif follow_up:
        question = follow_up
        previous = st.session_state["last_result"]

    if question:
        try:
            with st.status("Running the copilot...", expanded=True) as status:
                st.write("Interpreting the request and planning specialists...")

                result = run_copilot(
                    df,
                    question,
                    conversation_history=st.session_state["history"],
                    previous_result=previous,
                )

                ran = ", ".join(result.get("completed_agents", [])) or "none"
                status.update(
                    label=f"Done. Specialists run: {ran}", state="complete", expanded=False
                )

            answer = (
                result.get("recommendation_result", {}).get("llm_output")
                or "\n".join(
                    f"• {r}" for r in result.get("recommendation_result", {}).get("recommendations", [])
                )
                or "No answer produced."
            )

            # Store the FULL answer. Truncating to 600 characters meant earlier
            # turns effectively disappeared from the conversation.
            st.session_state["history"] = st.session_state["history"] + [
                {"role": "user", "content": question},
                {
                    "role": "assistant",
                    "content": answer,
                    "agents": result.get("completed_agents", []),
                },
            ]
            st.session_state["last_result"] = result

        except Exception as exc:
            st.error("There was an issue running the AI Copilot.")
            st.exception(exc)

    result = st.session_state.get("last_result")

    if result:
        history = st.session_state["history"]

        if len(history) > 2:
            st.subheader("Conversation")

            # Every turn except the newest, which is rendered in full below.
            for turn in history[:-2]:
                with st.chat_message(turn["role"]):
                    if turn["role"] == "assistant" and turn.get("agents"):
                        st.caption(f"Specialists run: {', '.join(turn['agents'])}")

                    st.markdown(md(turn["content"]))

            st.divider()
            st.caption("Latest answer")

        if result.get("data_usable") is False:
            path = "profiling -> triage -> report"
        else:
            path = " -> ".join(
                ["supervisor"] + result.get("completed_agents", []) + ["critic", "report"]
            )

        st.success(f"Workflow completed. Path taken: {path}")

        render_report(result, df)