import streamlit as st
import pandas as pd

from src.copilot_graph import run_copilot
from src.kpi_mapping_agent import format_kpi_value


st.set_page_config(
    page_title="Business Analyst AI Copilot",
    layout="wide"
)

st.title("Business Analyst AI Copilot")

st.markdown(
    """
    Upload a CSV file and describe what you want to analyze.  
    The copilot will use a LangGraph multi-agent workflow to understand the requirement, profile the data, detect KPIs, generate insights, detect anomalies, and create recommendations.
    """
)


def show_column_list(title, columns, empty_message):
    st.markdown(f"**{title}**")

    if columns:
        for col in columns:
            st.write(f"• {col}")
    else:
        st.info(empty_message)


def show_requirement_results(requirement_result):
    st.subheader("Requirement Understanding Agent")

    st.write(f"**Business Goal:** {requirement_result['business_goal']}")
    st.write(f"**Domain:** {requirement_result['domain']}")

    show_column_list(
        "Focus Areas",
        requirement_result["focus_areas"],
        "No specific focus area detected."
    )

    show_column_list(
        "Suggested KPI Intent",
        requirement_result["suggested_kpi_intent"],
        "No KPI intent detected."
    )

    st.markdown("**Missing Information**")
    if requirement_result["missing_information"]:
        for item in requirement_result["missing_information"]:
            st.warning(item)
    else:
        st.success("Requirement has enough context for initial analysis.")


def show_dataset_summary(profile):
    st.subheader("Dataset Summary")

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric("Rows", profile["rows"])
    col2.metric("Columns", profile["columns"])
    col3.metric("Duplicate Rows", profile["duplicate_rows"])
    col4.metric("Missing Values", profile["missing_values_total"])
    col5.metric("Readiness Score", f"{profile['data_readiness_score']}/100")


def show_data_structure(profile):
    st.subheader("Data Structure Summary")

    col1, col2 = st.columns(2)

    with col1:
        show_column_list(
            "Measures / Numeric Columns",
            profile["numeric_columns"],
            "No numeric columns detected."
        )

        show_column_list(
            "Date Columns",
            profile["date_columns"],
            "No date columns detected."
        )

    with col2:
        show_column_list(
            "Dimensions / Categorical Columns",
            profile["categorical_columns"],
            "No categorical columns detected."
        )

        show_column_list(
            "Time Hierarchy Columns",
            profile["time_columns"],
            "No time hierarchy columns detected."
        )


def show_business_recommendations(profile):
    st.subheader("Business Analysis Recommendations")

    col1, col2 = st.columns(2)

    with col1:
        show_column_list(
            "Possible KPI Columns",
            profile["possible_kpi_columns"],
            "No KPI columns detected."
        )

    with col2:
        show_column_list(
            "Possible Dimension Columns",
            profile["possible_dimension_columns"],
            "No dimension columns detected."
        )


def show_data_quality(profile):
    st.subheader("Data Quality Observations")

    if profile["warnings"]:
        for warning in profile["warnings"]:
            st.info(warning)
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

            col1, col2, col3 = st.columns(3)

            col1.metric("Value", format_kpi_value(kpi))
            col2.write(f"**Type:** {kpi['type']}")
            col3.write(f"**Column:** {kpi['column']}")

            st.write(f"**Calculation:** `{kpi['calculation']}`")
            st.write(kpi["description"])


def show_analysis_results(analysis_result):
    st.subheader("Business Insights Agent")

    st.markdown("**Executive Summary**")
    if analysis_result["summary"]:
        for item in analysis_result["summary"]:
            st.write(f"• {item}")
    else:
        st.info("No summary insights generated.")

    st.markdown("**Dimension-Level Insights**")
    if analysis_result["dimension_insights"]:
        for item in analysis_result["dimension_insights"]:
            st.write(f"• {item}")
    else:
        st.info("No dimension-level insights generated.")

    st.markdown("**Risk / Attention Areas**")
    if analysis_result["risk_observations"]:
        for item in analysis_result["risk_observations"]:
            st.warning(item)
    else:
        st.success("No major risk observations detected.")


def show_anomaly_results(anomaly_result):
    st.subheader("Anomaly Detection Agent")

    st.metric(
        "Total Anomalies Detected",
        anomaly_result.get("total_anomalies_detected", 0)
    )

    st.markdown("**Potential Numeric Outliers**")
    if anomaly_result.get("numeric_anomalies"):
        for item in anomaly_result["numeric_anomalies"]:
            st.warning(item)
    else:
        st.success("No major numeric outliers detected.")

    st.markdown("**Business Anomalies**")
    if anomaly_result.get("business_anomalies"):
        for item in anomaly_result["business_anomalies"]:
            st.warning(item)
    else:
        st.success("No major business anomalies detected.")

    st.markdown("**Data Quality Anomalies**")
    if anomaly_result.get("data_quality_anomalies"):
        for item in anomaly_result["data_quality_anomalies"]:
            st.info(item)
    else:
        st.success("No major data quality anomalies detected.")



def show_recommendation_results(recommendation_result):
    st.subheader("Recommendation Agent")

    source = recommendation_result.get("source", "Unknown source")

    if source == "LLM Recommendation Agent":
        st.success(f"Source: {source}")
    else:
        st.info(f"Source: {source}")

    st.markdown("### Rule-Based Recommendations")

    if recommendation_result.get("recommendations"):
        for item in recommendation_result["recommendations"]:
            st.write(f"• {item}")
    else:
        st.info("No rule-based recommendations generated.")

    llm_output = recommendation_result.get("llm_output")

    if llm_output:
        st.markdown("### LLM-Generated Business Recommendations")

        with st.container(border=True):
            st.markdown(llm_output)
    else:
        st.info(
            "No LLM output shown. This usually means the API key is not available or the app is using rule-based fallback."
        )


business_requirement = st.text_area(
    "Enter your business requirement",
    placeholder="Example: I want to analyze sales performance by country, product, and discount band."
)

uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        df.columns = df.columns.astype(str).str.strip()

        st.subheader("Data Preview")
        st.dataframe(df.head(), use_container_width=True)

        if st.button("Run AI Copilot"):
            if not business_requirement.strip():
                st.error("Please enter a business requirement before running the copilot.")
            else:
                with st.spinner("Running LangGraph AI Copilot workflow..."):
                    copilot_result = run_copilot(
                        df,
                        business_requirement
                    )

                    st.success("LangGraph workflow completed successfully.")

                    with st.expander("Workflow Trace"):
                       st.write("1. Requirement Understanding Agent")
                       st.write("2. Data Profiling Agent")
                       st.write("3. KPI Mapping Agent")
                       st.write("4. Business Insights Agent")
                       st.write("5. Anomaly Detection Agent")
                       st.write("6. Recommendation Agent")

                requirement_result = copilot_result["requirement_result"]
                profile = copilot_result["profile"]
                cleaned_df = copilot_result["cleaned_df"]
                kpi_result = copilot_result["kpi_result"]
                analysis_result = copilot_result["analysis_result"]
                anomaly_result = copilot_result["anomaly_result"]
                recommendation_result = copilot_result["recommendation_result"]

                show_requirement_results(requirement_result)

                show_dataset_summary(profile)
                show_data_structure(profile)
                show_business_recommendations(profile)
                show_data_quality(profile)

                with st.expander("Debug: Original vs Cleaned Data Types"):
                    debug_df = pd.DataFrame({
                        "Column": cleaned_df.columns,
                        "Original Type": [str(df[col].dtype) for col in df.columns],
                        "Cleaned Type": [str(cleaned_df[col].dtype) for col in cleaned_df.columns]
                    })
                    st.dataframe(debug_df, use_container_width=True)

                with st.expander("Preview Cleaned Data"):
                    st.dataframe(cleaned_df.head(), use_container_width=True)

                show_kpi_results(kpi_result)
                show_analysis_results(analysis_result)
                show_anomaly_results(anomaly_result)
                show_recommendation_results(recommendation_result)

    except Exception as e:
        st.error("There was an issue running the AI Copilot.")
        st.exception(e)