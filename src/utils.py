"""Shared helpers used by more than one agent.

Previously find_column / get_metric_columns / get_dimension_columns were
copy-pasted across kpi_mapping_agent, analysis_agent and anomaly_agent.
A matching bug had to be fixed in three places. Now it lives here.
"""

import re

import numpy as np

# Rows whose dimension value was blank get bucketed under this label so the
# groupby does not silently drop them. It is NOT a real business category, so
# every ranking / anomaly check must exclude it explicitly.
MISSING_LABEL = "(missing)"


def _tokenize(name):
    """Split a column name into lowercase word tokens.

    'Product Cost' -> ['product', 'cost']
    'Total_Paid'   -> ['total', 'paid']
    """
    return [t for t in re.split(r"[^a-z0-9]+", str(name).lower()) if t]


def matches_keyword(column_name, keywords):
    """Word-boundary keyword match.

    Substring matching caused false positives: 'id' matched inside 'Paid',
    'product' matched inside 'Product Cost' and wrongly skipped it from
    numeric conversion. This matches whole tokens instead.
    """
    tokens = _tokenize(column_name)
    joined = " ".join(tokens)

    for keyword in keywords:
        keyword = keyword.lower().strip()

        if " " in keyword:
            if keyword in joined:
                return True
        elif keyword in tokens:
            return True

    return False


def find_column(columns, keywords):
    """First column whose name contains any keyword as a whole word."""
    for col in columns:
        if matches_keyword(col, keywords):
            return col

    return None


METRIC_KEYWORDS = {
    "sales": ["sales", "revenue"],
    "profit": ["profit"],
    "cost": ["cost", "cogs", "expense"],
    "units": ["units", "unit", "quantity", "qty", "volume"],
    "discount": ["discount"],
}


def get_metric_columns(profile):
    """Map canonical metric roles onto actual column names."""
    numeric_columns = profile.get("numeric_columns", [])

    metrics = {
        role: find_column(numeric_columns, keywords)
        for role, keywords in METRIC_KEYWORDS.items()
    }

    # 'Unit Price' matches the units keyword list but is a price, not a volume.
    if metrics["units"] and matches_keyword(metrics["units"], ["price"]):
        metrics["units"] = None

    return metrics


def get_usable_dimensions(df, profile, max_dimensions=5):
    """Dimensions worth grouping by.

    Filters out columns that are effectively identifiers (too many distinct
    values) or constant (only one value), then caps the count so the output
    stays readable.
    """
    dimensions = profile.get("possible_dimension_columns", [])

    if not dimensions:
        dimensions = profile.get("categorical_columns", [])

    usable = []

    for dim in dimensions:
        if dim not in df.columns:
            continue

        unique_count = df[dim].nunique(dropna=True)

        if 2 <= unique_count <= 50:
            usable.append(dim)

    return usable[:max_dimensions]


def grouped_frame(df, dim):
    """Copy of df with blanks in `dim` labelled, ready for groupby."""
    temp_df = df.copy()
    temp_df[dim] = temp_df[dim].fillna(MISSING_LABEL)

    return temp_df


def drop_missing_bucket(series_or_frame):
    """Remove the placeholder bucket before ranking or flagging anomalies."""
    if MISSING_LABEL in series_or_frame.index:
        return series_or_frame.drop(index=MISSING_LABEL)

    return series_or_frame


def is_finite(value):
    if value is None:
        return False

    try:
        return bool(np.isfinite(value))
    except (TypeError, ValueError):
        return False


CURRENCY_ROLES = {"sales", "profit", "cost", "discount"}


def format_number(value, currency=False):
    """Single formatter so KPI cards and insight text agree.

    Previously kpi_mapping_agent added a $ and analysis_agent did not, so the
    same figure appeared two different ways in one report.
    """
    if not is_finite(value):
        return "not available"

    if currency:
        return f"${value:,.2f}"

    return f"{value:,.2f}"


def format_percent(value):
    if not is_finite(value):
        return "not available"

    return f"{value:.2f}%"


def safe_divide(numerator, denominator):
    """Guard against divide-by-zero and non-finite operands."""
    if not is_finite(numerator) or not is_finite(denominator):
        return None

    if denominator == 0:
        return None

    return numerator / denominator
