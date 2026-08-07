"""Anomaly Detection Agent.

Three fixes versus the original:
  - IQR bounds were reported raw, producing statements like "Sales outside the
    expected range (-8,788 to 18,318)". Negative sales are impossible. Bounds
    are now clamped to the observed data range for non-negative metrics.
  - Sales concentration used a fixed 40% threshold regardless of how many
    groups existed. With 3 product categories the alert fired by construction,
    since the equal-share baseline is already 33%. The threshold now scales
    with group count.
  - The "(missing)" bucket no longer competes as a business anomaly.
"""

from src.utils import (
    drop_missing_bucket,
    format_number,
    format_percent,
    get_metric_columns,
    get_usable_dimensions,
    grouped_frame,
    safe_divide,
)

# A group is concentrated if it holds this multiple of an equal share.
# 3 groups -> 2 * 33% = 67% needed. 10 groups -> 2 * 10% = 20% needed.
CONCENTRATION_MULTIPLE = 2.0
CONCENTRATION_FLOOR = 0.35

HIGH_DISCOUNT_RATIO = 20.0
MIN_ROWS_FOR_OUTLIERS = 10


def detect_numeric_outliers(df, profile):
    anomalies = []

    for col in profile.get("numeric_columns", []):
        if col not in df.columns:
            continue

        series = df[col].dropna()

        if len(series) < MIN_ROWS_FOR_OUTLIERS:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1

        if iqr == 0:
            continue

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        # If the metric is never negative in the data, a negative lower bound
        # is meaningless. Clamp it and only report the upper tail.
        observed_min = float(series.min())
        non_negative = observed_min >= 0

        if non_negative and lower_bound < 0:
            lower_bound = 0.0

        outliers = series[(series < lower_bound) | (series > upper_bound)]

        if outliers.empty:
            continue

        high_count = int((series > upper_bound).sum())
        low_count = int((series < lower_bound).sum())

        parts = []

        if high_count:
            parts.append(
                f"{high_count} unusually high value(s) above "
                f"{format_number(upper_bound)}"
            )

        if low_count:
            parts.append(
                f"{low_count} unusually low value(s) below "
                f"{format_number(lower_bound)}"
            )

        anomalies.append(f"{col} has {' and '.join(parts)}.")

    return anomalies


def _concentration_threshold(group_count):
    """Share a group must exceed to count as concentrated."""
    if group_count < 2:
        return None

    equal_share = 1.0 / group_count

    return max(equal_share * CONCENTRATION_MULTIPLE, CONCENTRATION_FLOOR)


def detect_business_anomalies(df, profile):
    anomalies = []
    metrics = get_metric_columns(profile)

    sales_col = metrics["sales"]
    profit_col = metrics["profit"]
    discount_col = metrics["discount"]

    for dim in get_usable_dimensions(df, profile):
        temp_df = grouped_frame(df, dim)

        if sales_col:
            grouped = temp_df.groupby(dim, dropna=False)[sales_col].sum()
            grouped = drop_missing_bucket(grouped).sort_values(ascending=False)

            total = float(grouped.sum())
            threshold = _concentration_threshold(len(grouped))

            if total > 0 and threshold is not None and not grouped.empty:
                share = float(grouped.iloc[0]) / total

                if share > threshold:
                    anomalies.append(
                        f"{grouped.index[0]} contributes "
                        f"{format_percent(share * 100)} of total sales across "
                        f"{len(grouped)} {dim} groups, versus an even split of "
                        f"{format_percent(100 / len(grouped))}. This may "
                        f"indicate sales concentration risk."
                    )

        if profit_col:
            grouped = temp_df.groupby(dim, dropna=False)[profit_col].sum()
            grouped = drop_missing_bucket(grouped).sort_values()

            for item, value in grouped[grouped < 0].head(3).items():
                anomalies.append(
                    f"{item} has negative profit by {dim}: "
                    f"{format_number(float(value), currency=True)}."
                )

        if discount_col and sales_col:
            grouped = temp_df.groupby(dim, dropna=False).agg(
                {discount_col: "sum", sales_col: "sum"}
            )
            grouped = drop_missing_bucket(grouped)
            grouped = grouped[grouped[sales_col] != 0]

            if grouped.empty:
                continue

            ratio = grouped[discount_col] / grouped[sales_col] * 100
            high = ratio[ratio > HIGH_DISCOUNT_RATIO].sort_values(ascending=False)

            for item, value in high.head(3).items():
                anomalies.append(
                    f"{item} has a high discount-to-sales ratio by {dim}: "
                    f"{format_percent(float(value))}."
                )

    return anomalies


def detect_data_quality_anomalies(profile):
    anomalies = []

    missing = profile.get("missing_values_total", 0)
    duplicates = profile.get("duplicate_rows", 0)
    readiness = profile.get("data_readiness_score", 100)

    if missing > 0:
        anomalies.append(f"Dataset contains {missing} missing values.")

    if duplicates > 0:
        anomalies.append(f"Dataset contains {duplicates} duplicate row(s).")

    if readiness < 80:
        anomalies.append(
            f"Data readiness score is {readiness}/100, which may need review "
            f"before final reporting."
        )

    return anomalies


def detect_anomalies(df, profile, kpi_result=None, requirement_result=None):
    numeric_anomalies = detect_numeric_outliers(df, profile)
    business_anomalies = detect_business_anomalies(df, profile)
    data_quality_anomalies = detect_data_quality_anomalies(profile)

    return {
        "total_anomalies_detected": (
            len(numeric_anomalies)
            + len(business_anomalies)
            + len(data_quality_anomalies)
        ),
        "numeric_anomalies": numeric_anomalies,
        "business_anomalies": business_anomalies,
        "data_quality_anomalies": data_quality_anomalies,
    }
