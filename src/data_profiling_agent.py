import pandas as pd
import numpy as np

from pandas.api.types import (
    is_numeric_dtype,
    is_string_dtype,
    is_datetime64_any_dtype
)

from src.utils import matches_keyword


def make_unique_column_names(columns):
    seen = {}
    unique_columns = []

    for col in columns:
        if col not in seen:
            seen[col] = 0
            unique_columns.append(col)
        else:
            seen[col] += 1
            unique_columns.append(f"{col}_{seen[col]}")

    return unique_columns


def clean_column_names(df):
    df = df.copy()

    cleaned_columns = (
        df.columns
        .astype(str)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )

    df.columns = make_unique_column_names(cleaned_columns)

    return df


def should_skip_numeric_conversion(column_name):
    """Columns that look numeric but should stay categorical.

    Uses whole-word matching. Substring matching previously skipped
    "Product Cost" because "product" appeared inside it, and "Paid Amount"
    because "id" appeared inside "Paid".
    """
    skip_keywords = [
         "id",
         "code",
         "zip",
         "postal",
         "phone",
         "mobile",
         "year",
         "month",
         "quarter",
         "date",
         "name",
         "customer",
         "segment",
         "category",
         "region",
         "country",
         "band",
         "type",
         "status"
    ]

    return matches_keyword(column_name, skip_keywords)


def convert_numeric_like_columns(df):
    df = df.copy()
    warnings = []

    for col in df.columns:
        if should_skip_numeric_conversion(col):
            continue

        if is_numeric_dtype(df[col]):
            continue

        if not is_string_dtype(df[col]) and df[col].dtype != "object":
            continue

        original = df[col]

        cleaned = (
            original.astype(str)
            .str.strip()
            .str.replace(r"[\$,₹€£]", "", regex=True)
            .str.replace(",", "", regex=False)
            .str.replace("%", "", regex=False)
            .str.replace(r"\s+", "", regex=True)
            .str.replace(r"\((.*?)\)", r"-\1", regex=True)
            .str.replace(r"[^0-9.\-]", "", regex=True)
        )

        cleaned = cleaned.replace(["", "nan", "NaN", "None", "null", "NULL"], np.nan)
        converted = pd.to_numeric(cleaned, errors="coerce")

        valid_original_count = max(original.notna().sum(), 1)
        valid_converted_count = converted.notna().sum()

        valid_ratio = valid_converted_count / valid_original_count

        if valid_ratio >= 0.6:
            df[col] = converted
            warnings.append(f"{col} was converted from text/currency/percentage format to numeric.")

    return df, warnings


def detect_date_columns(df):
    date_columns = []

    date_keywords = [
        "date",
        "timestamp",
        "created",
        "updated",
        "ordered",
        "shipped"
    ]

    for col in df.columns:
        if is_datetime64_any_dtype(df[col]):
            date_columns.append(col)
            continue

        if matches_keyword(col, date_keywords):
            converted = pd.to_datetime(df[col], errors="coerce")
            valid_ratio = converted.notna().mean()

            if valid_ratio >= 0.7:
                date_columns.append(col)

    return date_columns


def detect_time_columns(df):
    time_keywords = [
        "date",
        "month",
        "year",
        "quarter",
        "week",
        "timestamp"
    ]

    time_columns = []

    for col in df.columns:
        if matches_keyword(col, time_keywords):
            time_columns.append(col)

    return time_columns


def classify_columns(df):
    date_columns = detect_date_columns(df)
    time_columns = detect_time_columns(df)

    numeric_columns = df.select_dtypes(include=["number"]).columns.tolist()

    categorical_columns = df.select_dtypes(
        include=["object", "string", "category", "bool"]
    ).columns.tolist()

    categorical_columns = [
        col for col in categorical_columns
        if col not in date_columns and col not in time_columns
    ]

    numeric_columns = [
        col for col in numeric_columns
        if col not in date_columns and col not in time_columns
    ]

    return {
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "date_columns": date_columns,
        "time_columns": time_columns
    }


def detect_possible_kpi_columns(df, numeric_columns):
    kpi_keywords = [
        "sales",
        "revenue",
        "profit",
        "cost",
        "cogs",
        "price",
        "amount",
        "quantity",
        "units",
        "discount",
        "margin",
        "score",
        "rating",
        "value",
        "expense",
        "budget"
    ]

    possible_kpis = []

    for col in numeric_columns:
        if matches_keyword(col, kpi_keywords):
            possible_kpis.append(col)

    return possible_kpis


def detect_possible_dimension_columns(df, numeric_columns):
    dimension_keywords = [
        "segment",
        "country",
        "region",
        "state",
        "city",
        "product",
        "category",
        "customer",
        "department",
        "team",
        "market",
        "channel",
        "type",
        "band",
        "class",
        "group"
    ]

    dimensions = []

    for col in df.columns:
        if col in numeric_columns:
            continue

        if matches_keyword(col, dimension_keywords):
            dimensions.append(col)

    return dimensions


def calculate_data_readiness_score(df, conversion_warnings, profile):
    score = 100

    total_cells = max(df.shape[0] * df.shape[1], 1)
    missing_ratio = df.isnull().sum().sum() / total_cells
    duplicate_ratio = df.duplicated().mean()

    if missing_ratio > 0.2:
        score -= 25
    elif missing_ratio > 0.1:
        score -= 15
    elif missing_ratio > 0.05:
        score -= 8

    if duplicate_ratio > 0.1:
        score -= 20
    elif duplicate_ratio > 0:
        score -= 5

    if len(profile["date_columns"]) == 0:
        score -= 10

    if len(profile["numeric_columns"]) == 0:
        score -= 20

    if len(profile["possible_kpi_columns"]) == 0:
        score -= 15

    if len(profile["possible_dimension_columns"]) == 0:
        score -= 10

    if len(conversion_warnings) > 0:
        score -= 5

    return max(score, 0)


def generate_warnings(profile, conversion_warnings):
    warnings = []

    warnings.extend(conversion_warnings)

    if profile["missing_values_total"] > 0:
        warnings.append("Missing values detected.")

    if profile["duplicate_rows"] > 0:
        warnings.append("Duplicate rows detected.")

    if len(profile["date_columns"]) == 0:
        warnings.append("No clear date column detected.")

    if len(profile["numeric_columns"]) == 0:
        warnings.append("No numeric measure columns detected.")

    if len(profile["possible_kpi_columns"]) == 0:
        warnings.append("No obvious KPI columns detected.")

    if len(profile["possible_dimension_columns"]) == 0:
        warnings.append("No obvious business dimension columns detected.")

    return warnings


def profile_data(df):
    df = clean_column_names(df)
    df, conversion_warnings = convert_numeric_like_columns(df)

    classification = classify_columns(df)

    possible_kpi_columns = detect_possible_kpi_columns(
        df,
        classification["numeric_columns"]
    )

    possible_dimension_columns = detect_possible_dimension_columns(
        df,
        classification["numeric_columns"]
    )

    profile = {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "column_names": df.columns.tolist(),
        "missing_values_total": int(df.isnull().sum().sum()),
        "missing_values_by_column": df.isnull().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_columns": classification["numeric_columns"],
        "categorical_columns": classification["categorical_columns"],
        "date_columns": classification["date_columns"],
        "time_columns": classification["time_columns"],
        "possible_kpi_columns": possible_kpi_columns,
        "possible_dimension_columns": possible_dimension_columns
    }

    profile["data_readiness_score"] = calculate_data_readiness_score(
        df,
        conversion_warnings,
        profile
    )

    profile["warnings"] = generate_warnings(
        profile,
        conversion_warnings
    )

    return profile, df