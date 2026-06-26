import pandas as pd
import numpy as np


def find_column(columns, keywords):
    for col in columns:
        col_lower = col.lower()

        if any(keyword in col_lower for keyword in keywords):
            return col

    return None


def format_number(value):
    if value is None or not np.isfinite(value):
        return "not available"

    return f"{value:,.2f}"


def get_metric_columns(profile):
    numeric_columns = profile.get("numeric_columns", [])

    sales_col = find_column(numeric_columns, ["sales", "revenue"])
    profit_col = find_column(numeric_columns, ["profit"])
    cost_col = find_column(numeric_columns, ["cost", "cogs", "expense"])
    units_col = find_column(numeric_columns, ["units", "quantity", "volume"])
    discount_col = find_column(numeric_columns, ["discount"])

    return {
        "sales": sales_col,
        "profit": profit_col,
        "cost": cost_col,
        "units": units_col,
        "discount": discount_col
    }


def get_dimension_columns(profile):
    dimensions = profile.get("possible_dimension_columns", [])

    if not dimensions:
        dimensions = profile.get("categorical_columns", [])

    return dimensions


def generate_summary_insights(df, profile, kpi_result):
    summary = []

    metric_columns = get_metric_columns(profile)

    sales_col = metric_columns["sales"]
    profit_col = metric_columns["profit"]
    cost_col = metric_columns["cost"]
    units_col = metric_columns["units"]
    discount_col = metric_columns["discount"]

    if sales_col:
        total_sales = df[sales_col].sum()
        summary.append(f"Total sales/revenue is {format_number(total_sales)}.")

    if profit_col:
        total_profit = df[profit_col].sum()
        summary.append(f"Total profit is {format_number(total_profit)}.")

    if cost_col:
        total_cost = df[cost_col].sum()
        summary.append(f"Total cost is {format_number(total_cost)}.")

    if units_col:
        total_units = df[units_col].sum()
        summary.append(f"Total units/quantity is {format_number(total_units)}.")

    if discount_col:
        avg_discount = df[discount_col].mean()
        summary.append(f"Average discount is {format_number(avg_discount)}.")

    if not summary and kpi_result.get("kpis"):
        summary.append("KPIs were detected, but summary-level business metrics could not be clearly interpreted.")

    return summary



def generate_dimension_insights(df, profile):
    insights = []

    metric_columns = get_metric_columns(profile)
    dimensions = get_dimension_columns(profile)

    sales_col = metric_columns["sales"]
    profit_col = metric_columns["profit"]
    discount_col = metric_columns["discount"]

    usable_dimensions = []

    for dim in dimensions:
        if dim not in df.columns:
            continue

        unique_count = df[dim].nunique(dropna=True)

        if 2 <= unique_count <= 50:
            usable_dimensions.append(dim)

    for dim in usable_dimensions[:5]:
        temp_df = df.copy()
        temp_df[dim] = temp_df[dim].fillna("Unknown")

        if sales_col:
            grouped_sales = (
                temp_df.groupby(dim, dropna=False)[sales_col]
                .sum()
                .sort_values(ascending=False)
            )

            if not grouped_sales.empty:
                top_item = grouped_sales.index[0]
                top_value = grouped_sales.iloc[0]

                bottom_item = grouped_sales.index[-1]
                bottom_value = grouped_sales.iloc[-1]

                insights.append(
                    f"{top_item} has the highest sales/revenue by {dim} with {format_number(top_value)}."
                )

                insights.append(
                    f"{bottom_item} has the lowest sales/revenue by {dim} with {format_number(bottom_value)}."
                )

        if profit_col:
            grouped_profit = (
                temp_df.groupby(dim, dropna=False)[profit_col]
                .sum()
                .sort_values(ascending=False)
            )

            if not grouped_profit.empty:
                top_item = grouped_profit.index[0]
                top_value = grouped_profit.iloc[0]

                bottom_item = grouped_profit.index[-1]
                bottom_value = grouped_profit.iloc[-1]

                insights.append(
                    f"{top_item} has the highest profit by {dim} with {format_number(top_value)}."
                )

                insights.append(
                    f"{bottom_item} has the lowest profit by {dim} with {format_number(bottom_value)}."
                )

        if discount_col and sales_col:
            grouped = (
                temp_df.groupby(dim, dropna=False)
                .agg({
                    discount_col: "sum",
                    sales_col: "sum"
                })
            )

            grouped["discount_to_sales_ratio"] = np.where(
                grouped[sales_col] != 0,
                grouped[discount_col] / grouped[sales_col] * 100,
                np.nan
            )

            grouped = grouped.dropna(subset=["discount_to_sales_ratio"])
            grouped = grouped.sort_values("discount_to_sales_ratio", ascending=False)

            if not grouped.empty:
                highest_discount_item = grouped.index[0]
                highest_discount_ratio = grouped.iloc[0]["discount_to_sales_ratio"]

                insights.append(
                    f"{highest_discount_item} has the highest discount-to-sales ratio by {dim} at {highest_discount_ratio:.2f}%."
                )

    return insights

def generate_risk_observations(df, profile):
    risks = []

    metric_columns = get_metric_columns(profile)

    sales_col = metric_columns["sales"]
    profit_col = metric_columns["profit"]
    cost_col = metric_columns["cost"]
    discount_col = metric_columns["discount"]

    if profile.get("missing_values_total", 0) > 0:
        risks.append(
            "Missing values are present. This may affect KPI accuracy and should be reviewed before final reporting."
        )

    if profile.get("duplicate_rows", 0) > 0:
        risks.append(
            "Duplicate rows are present. This may inflate totals such as sales, cost, profit, or quantity."
        )

    if sales_col and profit_col:
        total_sales = df[sales_col].sum()
        total_profit = df[profit_col].sum()

        if total_sales != 0:
            profit_margin = total_profit / total_sales * 100

            if profit_margin < 10:
                risks.append(
                    f"Profit margin appears low at {profit_margin:.2f}%. This may require review of cost, pricing, or discount strategy."
                )

    if sales_col and cost_col:
        total_sales = df[sales_col].sum()
        total_cost = df[cost_col].sum()

        if total_cost > total_sales:
            risks.append(
                "Total cost is higher than total sales/revenue. This may indicate negative margin or data quality issues."
            )

    if discount_col and sales_col:
        total_discount = df[discount_col].sum()
        total_sales = df[sales_col].sum()

        if total_sales != 0:
            discount_ratio = total_discount / total_sales * 100

            if discount_ratio > 20:
                risks.append(
                    f"Discount-to-sales ratio is high at {discount_ratio:.2f}%. This may be impacting profitability."
                )

    return risks


def generate_business_insights(df, profile, kpi_result, requirement_result=None):
    summary = generate_summary_insights(
        df,
        profile,
        kpi_result
    )

    dimension_insights = generate_dimension_insights(
        df,
        profile
    )

    risk_observations = generate_risk_observations(
        df,
        profile
    )

    return {
        "summary": summary,
        "dimension_insights": dimension_insights,
        "risk_observations": risk_observations
    }