"""Business Insights Agent.

Reports top / bottom performers per dimension plus threshold-based risks.

Two fixes versus the original:
  - Blank dimension values were bucketed as "Unknown" and then competed in
    rankings, so missing data appeared as a business finding. The placeholder
    bucket is now excluded from rankings and reported separately.
  - Currency formatting now matches the KPI cards.
"""

from src.utils import (
    MISSING_LABEL,
    drop_missing_bucket,
    format_number,
    format_percent,
    get_metric_columns,
    get_usable_dimensions,
    grouped_frame,
    safe_divide,
)


def generate_summary_insights(df, profile, kpi_result):
    summary = []
    metrics = get_metric_columns(profile)

    totals = [
        ("sales", "Total sales/revenue", "sum", True),
        ("profit", "Total profit", "sum", True),
        ("cost", "Total cost", "sum", True),
        ("units", "Total units/quantity", "sum", False),
        ("discount", "Average discount per order", "mean", True),
    ]

    for role, label, how, currency in totals:
        column = metrics.get(role)

        if not column or column not in df.columns:
            continue

        value = df[column].sum() if how == "sum" else df[column].mean()
        summary.append(f"{label} is {format_number(value, currency)}.")

    if not summary and kpi_result.get("kpis"):
        summary.append(
            "KPIs were detected, but summary-level business metrics could not "
            "be clearly interpreted."
        )

    return summary


def _rank_insight(temp_df, dim, column, label, currency):
    """Top and bottom performer for one metric within one dimension."""
    grouped = temp_df.groupby(dim, dropna=False)[column].sum()
    grouped = drop_missing_bucket(grouped).sort_values(ascending=False)

    if grouped.empty:
        return []

    insights = [
        f"{grouped.index[0]} has the highest {label} by {dim} with "
        f"{format_number(float(grouped.iloc[0]), currency)}."
    ]

    if len(grouped) > 1:
        insights.append(
            f"{grouped.index[-1]} has the lowest {label} by {dim} with "
            f"{format_number(float(grouped.iloc[-1]), currency)}."
        )

    return insights


def generate_dimension_insights(df, profile):
    insights = []
    metrics = get_metric_columns(profile)

    sales_col = metrics["sales"]
    profit_col = metrics["profit"]
    discount_col = metrics["discount"]

    for dim in get_usable_dimensions(df, profile):
        temp_df = grouped_frame(df, dim)

        if sales_col:
            insights.extend(
                _rank_insight(temp_df, dim, sales_col, "sales/revenue", True)
            )

        if profit_col:
            insights.extend(
                _rank_insight(temp_df, dim, profit_col, "profit", True)
            )

        if discount_col and sales_col:
            grouped = temp_df.groupby(dim, dropna=False).agg(
                {discount_col: "sum", sales_col: "sum"}
            )
            grouped = drop_missing_bucket(grouped)
            grouped = grouped[grouped[sales_col] != 0]

            if grouped.empty:
                continue

            ratio = (grouped[discount_col] / grouped[sales_col] * 100)
            ratio = ratio.sort_values(ascending=False)

            insights.append(
                f"{ratio.index[0]} has the highest discount-to-sales ratio by "
                f"{dim} at {format_percent(float(ratio.iloc[0]))}."
            )

    return insights


def generate_data_coverage_notes(df, profile):
    """Report blank dimension values as a data issue, not a business finding."""
    notes = []

    for dim in get_usable_dimensions(df, profile):
        missing_count = int(df[dim].isna().sum())

        if missing_count > 0:
            notes.append(
                f"{missing_count} row(s) have no value for {dim}. These are "
                f"grouped under {MISSING_LABEL} and excluded from rankings."
            )

    return notes


def generate_risk_observations(df, profile):
    risks = []
    metrics = get_metric_columns(profile)

    sales_col = metrics["sales"]
    profit_col = metrics["profit"]
    cost_col = metrics["cost"]
    discount_col = metrics["discount"]

    if profile.get("missing_values_total", 0) > 0:
        risks.append(
            "Missing values are present. This may affect KPI accuracy and "
            "should be reviewed before final reporting."
        )

    if profile.get("duplicate_rows", 0) > 0:
        risks.append(
            "Duplicate rows are present. This may inflate totals such as "
            "sales, cost, profit, or quantity."
        )

    if sales_col and profit_col:
        margin = safe_divide(df[profit_col].sum(), df[sales_col].sum())

        if margin is not None and margin * 100 < 10:
            risks.append(
                f"Profit margin appears low at {format_percent(margin * 100)}. "
                f"This may require review of cost, pricing, or discount strategy."
            )

    if sales_col and cost_col and df[cost_col].sum() > df[sales_col].sum():
        risks.append(
            "Total cost is higher than total sales/revenue. This may indicate "
            "negative margin or data quality issues."
        )

    if discount_col and sales_col:
        ratio = safe_divide(df[discount_col].sum(), df[sales_col].sum())

        if ratio is not None and ratio * 100 > 20:
            risks.append(
                f"Discount-to-sales ratio is high at {format_percent(ratio * 100)}. "
                f"This may be impacting profitability."
            )

    return risks


def generate_business_insights(df, profile, kpi_result, requirement_result=None):
    return {
        "summary": generate_summary_insights(df, profile, kpi_result),
        "dimension_insights": generate_dimension_insights(df, profile),
        "risk_observations": generate_risk_observations(df, profile),
        "data_coverage_notes": generate_data_coverage_notes(df, profile),
    }
