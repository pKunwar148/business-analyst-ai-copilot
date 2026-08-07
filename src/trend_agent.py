"""Trend Analysis Agent.

The profiling agent already detects date and time-hierarchy columns, but
nothing downstream used them. A report answering "how is sales performance"
that never says whether sales are rising or falling has not answered the
question. This agent fills that gap.

Strategy: prefer a real date column resampled to months. Fall back to an
explicit period column (Quarter, Month, Year) when no parseable date exists.
"""

import pandas as pd

from src.utils import (
    format_number,
    format_percent,
    get_metric_columns,
    safe_divide,
)

MONTH_ORDER = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

QUARTER_ORDER = ["Q1", "Q2", "Q3", "Q4"]


def _ordered_periods(values, column_name):
    """Sort period labels meaningfully rather than alphabetically.

    Alphabetical sorting puts April before January, which silently produces a
    nonsense trend line.
    """
    values = list(values)
    name = str(column_name).lower()

    if "month" in name:
        known = [m for m in MONTH_ORDER if m in values]
        return known + sorted(v for v in values if v not in known)

    if "quarter" in name:
        known = [q for q in QUARTER_ORDER if q in values]
        return known + sorted(v for v in values if v not in known)

    return sorted(values, key=str)


def _series_from_date(df, date_col, metric_col):
    """Monthly totals indexed by period label, or None if unusable."""
    parsed = pd.to_datetime(df[date_col], errors="coerce")

    if parsed.notna().mean() < 0.7:
        return None, None

    temp = pd.DataFrame({
        "period": parsed.dt.to_period("M"),
        "value": pd.to_numeric(df[metric_col], errors="coerce"),
    }).dropna()

    if temp.empty:
        return None, None

    grouped = temp.groupby("period")["value"].sum().sort_index()

    if len(grouped) < 2:
        return None, None

    grouped.index = grouped.index.astype(str)

    return grouped, "month"


def _series_from_period_column(df, period_col, metric_col):
    """Totals grouped by an explicit period column."""
    temp = pd.DataFrame({
        "period": df[period_col],
        "value": pd.to_numeric(df[metric_col], errors="coerce"),
    }).dropna()

    if temp.empty:
        return None, None

    grouped = temp.groupby("period")["value"].sum()
    order = _ordered_periods(grouped.index, period_col)
    grouped = grouped.reindex(order).dropna()

    if len(grouped) < 2:
        return None, None

    return grouped, str(period_col)


def build_trend_series(df, profile, metric_col):
    """Best available time series for one metric."""
    for date_col in profile.get("date_columns", []):
        if date_col in df.columns:
            series, label = _series_from_date(df, date_col, metric_col)

            if series is not None:
                return series, label

    for period_col in profile.get("time_columns", []):
        if period_col not in df.columns:
            continue

        # Year alone is usually a single value; least useful, try it last.
        if str(period_col).lower() == "year":
            continue

        series, label = _series_from_period_column(df, period_col, metric_col)

        if series is not None:
            return series, label

    return None, None
def summarize_trend(series, metric_label, period_label, currency=False):
    """Structured summary so the UI can render cards instead of paragraphs."""
    first_value, last_value = float(series.iloc[0]), float(series.iloc[-1])
    change = safe_divide(last_value - first_value, abs(first_value))

    deltas = series.pct_change().dropna()
    biggest_period, biggest_move = None, None

    if not deltas.empty:
        biggest_period = str(deltas.abs().idxmax())
        biggest_move = float(deltas.loc[deltas.abs().idxmax()]) * 100

    half_shift = None

    if len(series) >= 4:
        half = len(series) // 2
        early = float(series.iloc[:half].mean())
        late = float(series.iloc[half:].mean())
        shift = safe_divide(late - early, abs(early))
        half_shift = shift * 100 if shift is not None else None

    return {
        "metric": metric_label,
        "currency": currency,
        "period_type": period_label,
        "first_period": str(series.index[0]),
        "last_period": str(series.index[-1]),
        "first_value": first_value,
        "last_value": last_value,
        "overall_change_pct": change * 100 if change is not None else None,
        "peak_period": str(series.idxmax()),
        "peak_value": float(series.max()),
        "trough_period": str(series.idxmin()),
        "trough_value": float(series.min()),
        "biggest_move_period": biggest_period,
        "biggest_move_pct": biggest_move,
        "half_over_half_pct": half_shift,
    }

def describe_trend(series, metric_label, period_label, currency=False):
    
    """Turn a time series into plain-language findings."""
    findings = []

    first_period, last_period = series.index[0], series.index[-1]
    first_value, last_value = float(series.iloc[0]), float(series.iloc[-1])

    change = safe_divide(last_value - first_value, abs(first_value))

    if change is not None:
        direction = "increased" if change > 0 else "decreased"
        findings.append(
            f"{metric_label} {direction} {format_percent(abs(change) * 100)} "
            f"from {first_period} ({format_number(first_value, currency)}) "
            f"to {last_period} ({format_number(last_value, currency)})."
        )

    peak_period = series.idxmax()
    trough_period = series.idxmin()

    findings.append(
        f"Highest {metric_label.lower()} was in {peak_period} at "
        f"{format_number(float(series.max()), currency)}; lowest was in "
        f"{trough_period} at {format_number(float(series.min()), currency)}."
    )

    # Largest single period-over-period swing, which is usually where the
    # interesting business question lives.
    deltas = series.pct_change().dropna()

    if not deltas.empty:
        biggest = deltas.abs().idxmax()
        move = float(deltas.loc[biggest]) * 100
        direction = "rose" if move > 0 else "fell"

        findings.append(
            f"The sharpest movement was in {biggest}, when {metric_label.lower()} "
            f"{direction} {format_percent(abs(move))} versus the previous {period_label}."
        )

    if len(series) >= 4:
        half = len(series) // 2
        early = float(series.iloc[:half].mean())
        late = float(series.iloc[half:].mean())
        shift = safe_divide(late - early, abs(early))

        if shift is not None:
            direction = "above" if shift > 0 else "below"
            findings.append(
                f"The second half of the period averaged {format_percent(abs(shift) * 100)} "
                f"{direction} the first half, indicating a "
                f"{'strengthening' if shift > 0 else 'weakening'} trend."
            )

    return findings


def analyze_trends(df, profile, kpi_result=None, requirement_result=None):
    metrics = get_metric_columns(profile)

    tracked = [
        ("sales", "Sales", True),
        ("profit", "Profit", True),
        ("units", "Units sold", False),
    ]

    trend_insights = []
    summaries = []
    series_data = {}
    period_label = None

    for role, label, currency in tracked:
        column = metrics.get(role)

        if not column or column not in df.columns:
            continue

        series, detected_period = build_trend_series(df, profile, column)

        if series is None:
            continue

        period_label = period_label or detected_period
        series_data[label] = {
            "periods": [str(p) for p in series.index],
            "values": [float(v) for v in series.values],
            "currency": currency,
        }

        trend_insights.extend(
            describe_trend(series, label, detected_period, currency)          
        )
        summaries.append(summarize_trend(series, label, detected_period, currency))

    if not trend_insights:
        return {
            "trend_available": False,
            "period_type": None,
            "trend_insights": [],
            "summaries": [],
            "series": {},
            "note": (
                "No usable time dimension was found, so no trend analysis was "
                "performed. Add a date column or a period column such as Month "
                "or Quarter to enable it."
            ),
        }

    return {
        "trend_available": True,
        "period_type": period_label,
        "trend_insights": trend_insights,
        "summaries": summaries,
        "series": series_data,
        "note": None,
    }
