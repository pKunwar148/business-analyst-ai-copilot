import numpy as np


def find_column(columns, keywords):
    for col in columns:
        col_lower = col.lower()

        if any(keyword in col_lower for keyword in keywords):
            return col

    return None


def format_number(value):
    if value is None:
        return "not available"

    try:
        if not np.isfinite(value):
            return "not available"
    except Exception:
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


def detect_numeric_outliers(df, profile):
    anomalies = []

    numeric_columns = profile.get("numeric_columns", [])

    for col in numeric_columns:
        if col not in df.columns:
            continue

        series = df[col].dropna()

        if len(series) < 10:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1

        if iqr == 0:
            continue

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = series[
            (series < lower_bound) | (series > upper_bound)
        ]

        if len(outliers) > 0:
            anomalies.append(
                f"{col} has {len(outliers)} potential outlier values outside the expected range "
                f"({format_number(lower_bound)} to {format_number(upper_bound)})."
            )

    return anomalies


def detect_business_anomalies(df, profile):
    anomalies = []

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

            total_sales = grouped_sales.sum()

            if total_sales != 0 and not grouped_sales.empty:
                top_item = grouped_sales.index[0]
                top_value = grouped_sales.iloc[0]
                top_share = top_value / total_sales * 100

                if top_share > 40:
                    anomalies.append(
                        f"{top_item} contributes {top_share:.2f}% of total sales by {dim}. "
                        f"This may indicate sales concentration risk."
                    )

        if profit_col:
            grouped_profit = (
                temp_df.groupby(dim, dropna=False)[profit_col]
                .sum()
                .sort_values()
            )

            negative_profit_groups = grouped_profit[grouped_profit < 0]

            for item, value in negative_profit_groups.head(3).items():
                anomalies.append(
                    f"{item} has negative profit by {dim}: {format_number(value)}."
                )

        if discount_col and sales_col:
            grouped_discount = (
                temp_df.groupby(dim, dropna=False)
                .agg({
                    discount_col: "sum",
                    sales_col: "sum"
                })
            )

            grouped_discount["discount_to_sales_ratio"] = np.where(
                grouped_discount[sales_col] != 0,
                grouped_discount[discount_col] / grouped_discount[sales_col] * 100,
                np.nan
            )

            high_discount_groups = grouped_discount[
                grouped_discount["discount_to_sales_ratio"] > 20
            ]

            for item, row in high_discount_groups.head(3).iterrows():
                anomalies.append(
                    f"{item} has a high discount-to-sales ratio by {dim}: "
                    f"{row['discount_to_sales_ratio']:.2f}%."
                )

    return anomalies


def detect_data_quality_anomalies(profile):
    anomalies = []

    if profile.get("missing_values_total", 0) > 0:
        anomalies.append(
            f"Dataset contains {profile['missing_values_total']} missing values."
        )

    if profile.get("duplicate_rows", 0) > 0:
        anomalies.append(
            f"Dataset contains {profile['duplicate_rows']} duplicate rows."
        )

    if profile.get("data_readiness_score", 100) < 80:
        anomalies.append(
            f"Data readiness score is {profile['data_readiness_score']}/100, which may need review before final reporting."
        )

    return anomalies


def detect_anomalies(df, profile, kpi_result=None, requirement_result=None):
    numeric_anomalies = detect_numeric_outliers(df, profile)
    business_anomalies = detect_business_anomalies(df, profile)
    data_quality_anomalies = detect_data_quality_anomalies(profile)

    total_anomalies = (
        len(numeric_anomalies)
        + len(business_anomalies)
        + len(data_quality_anomalies)
    )

    return {
        "total_anomalies_detected": total_anomalies,
        "numeric_anomalies": numeric_anomalies,
        "business_anomalies": business_anomalies,
        "data_quality_anomalies": data_quality_anomalies
    }