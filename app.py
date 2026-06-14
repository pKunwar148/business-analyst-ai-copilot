import streamlit as st
import pandas as pd
from src.data_profiling_agent import profile_data

st.title("Business Analyst AI Copilot")

def show_column_list(title, columns, empty_message):

    st.markdown(f"**{title}**")

    if columns:
        for col in columns:
            st.write(f"• {col}")
    else:
        st.info(empty_message)

uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    df.columns = df.columns.astype(str).str.strip()

    st.subheader("Data Preview")
    st.dataframe(df.head())

    if st.button("Run Data Profiling Agent"):
        profile, cleaned_df = profile_data(df)

        st.subheader("Dataset Summary")
        st.write(f"Rows: {profile['rows']}")
        st.write(f"Columns: {profile['columns']}")
        st.write(f"Duplicate Rows: {profile['duplicate_rows']}")
        st.write(f"Missing Values: {profile['missing_values_total']}")
        st.write(f"Data Readiness Score: {profile['data_readiness_score']}/100")


        st.subheader("Data Structure Summary")

        show_column_list(
        "Measures (Numeric Columns)",
        profile["numeric_columns"],
        "No numeric columns detected."
        )

        show_column_list(
        "Dimensions (Categorical Columns)",
        profile["categorical_columns"],
        "No categorical columns detected."
        )

        show_column_list(
        "Date Columns",
        profile["date_columns"],
        "No date columns detected." 
        )

        show_column_list(
        "Time Hierarchy Columns",
        profile["time_columns"],
        "No time columns detected."
        )

        st.subheader("Business Analysis Recommendations")

        show_column_list(
        "Key Performance Indicators (KPIs)",
        profile["possible_kpi_columns"],
        "No KPI columns detected."
        )

        show_column_list(
        "Business Dimensions",
        profile["possible_dimension_columns"],
        "No dimension columns detected."
        )

        st.subheader("Data Quality Observations")
        if profile["warnings"]:
            for warning in profile["warnings"]:
                st.info(warning)
        else:
            st.success("No major issues detected.")

        with st.expander("Debug: Original vs Cleaned Data Types"):
            debug_df = pd.DataFrame({
                "Column": cleaned_df.columns,
                "Original Type": [str(df[col].dtype) for col in df.columns],
                "Cleaned Type": [str(cleaned_df[col].dtype) for col in cleaned_df.columns]
            })
            st.dataframe(debug_df)

        with st.expander("Preview Cleaned Data"):
            st.dataframe(cleaned_df.head())