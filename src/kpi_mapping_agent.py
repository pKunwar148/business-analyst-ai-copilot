"""KPI Mapping Agent.

Restructured versus the original. Previously a KPI's name was defined in
add_basic_kpis and then matched again by string in a long if/elif chain inside
calculate_kpi_values. Renaming a KPI silently produced value=None.

Now each rule carries its own compute function, so definition and computation
cannot drift apart, and adding a KPI means adding one dict entry.
"""

from src.utils import find_column, format_number, format_percent, safe_divide, is_finite

CURRENCY = "currency"
PERCENT = "percent"
PLAIN = "plain"


BASIC_KPI_RULES = [
    {
        "name": "Total Sales",
        "keywords": ["sales", "revenue"],
        "aggregation": "SUM",
        "compute": lambda s: s.sum(),
        "unit": CURRENCY,
        "description": "Total revenue or sales generated.",
    },
    {
        "name": "Total Profit",
        "keywords": ["profit"],
        "aggregation": "SUM",
        "compute": lambda s: s.sum(),
        "unit": CURRENCY,
        "description": "Total profit generated.",
    },
    {
        "name": "Total Cost",
        "keywords": ["cost", "cogs", "expense"],
        "aggregation": "SUM",
        "compute": lambda s: s.sum(),
        "unit": CURRENCY,
        "description": "Total cost, expense, or cost of goods sold.",
    },
    {
        "name": "Total Units Sold",
        "keywords": ["units", "quantity", "qty", "volume"],
        "aggregation": "SUM",
        "compute": lambda s: s.sum(),
        "unit": PLAIN,
        "description": "Total quantity, units, or volume sold.",
    },
    {
        "name": "Average Discount per Order",
        "keywords": ["discount"],
        "aggregation": "AVERAGE",
        "compute": lambda s: s.mean(),
        "unit": CURRENCY,
        "description": "Average discount amount per order row.",
    },
    {
        "name": "Average Unit Price",
        "keywords": ["price"],
        "aggregation": "AVERAGE",
        "compute": lambda s: s.mean(),
        "unit": CURRENCY,
        "description": "Average listed selling price per unit.",
    },
    {
        # The profiling agent advertises score columns as possible KPIs, so the
        # KPI agent must be able to act on them. Previously it could not.
        "name": "Average Satisfaction Score",
        "keywords": ["score", "rating", "csat", "nps"],
        "aggregation": "AVERAGE",
        "compute": lambda s: s.mean(),
        "unit": PLAIN,
        "description": "Average customer satisfaction or rating score.",
    },
]


DERIVED_KPI_RULES = [
    {
        "name": "Profit Margin",
        "inputs": [["profit"], ["sales", "revenue"]],
        "template": "SUM({0}) / SUM({1}) * 100",
        "compute": lambda a, b: _ratio_percent(a.sum(), b.sum()),
        "unit": PERCENT,
        "description": "Percentage of sales retained as profit.",
    },
    {
        "name": "Gross Margin",
        "inputs": [["sales", "revenue"], ["cost", "cogs", "expense"]],
        "template": "(SUM({0}) - SUM({1})) / SUM({0}) * 100",
        "compute": lambda a, b: _ratio_percent(a.sum() - b.sum(), a.sum()),
        "unit": PERCENT,
        "description": (
            "Sales remaining after direct cost, before discounts and other "
            "deductions. Differs from profit margin by whatever costs sit "
            "between gross and net profit."
        ),
    },
    {
        "name": "Average Revenue per Unit",
        "inputs": [["sales", "revenue"], ["units", "quantity", "qty", "volume"]],
        "template": "SUM({0}) / SUM({1})",
        "compute": lambda a, b: safe_divide(a.sum(), b.sum()),
        "unit": CURRENCY,
        "description": "Average revenue generated per unit sold.",
    },
    {
        "name": "Discount to Sales Ratio",
        "inputs": [["discount"], ["sales", "revenue"]],
        "template": "SUM({0}) / SUM({1}) * 100",
        "compute": lambda a, b: _ratio_percent(a.sum(), b.sum()),
        "unit": PERCENT,
        "description": "Discount value as a percentage of total sales.",
    },
]


def _ratio_percent(numerator, denominator):
    result = safe_divide(numerator, denominator)

    return None if result is None else result * 100


def add_basic_kpis(df, numeric_columns):
    kpis = []

    for rule in BASIC_KPI_RULES:
        column = find_column(numeric_columns, rule["keywords"])

        if not column:
            continue

        kpis.append({
            "kpi_name": rule["name"],
            "columns": [column],
            "column": column,
            "calculation": f"{rule['aggregation']}({column})",
            "type": "Basic KPI",
            "unit": rule["unit"],
            "compute": rule["compute"],
            "description": rule["description"],
            "requirement_match": False,
        })

    return kpis


def add_derived_kpis(df, numeric_columns):
    kpis = []

    for rule in DERIVED_KPI_RULES:
        columns = [find_column(numeric_columns, kw) for kw in rule["inputs"]]

        if any(c is None for c in columns):
            continue

        if len(set(columns)) != len(columns):
            continue

        kpis.append({
            "kpi_name": rule["name"],
            "columns": columns,
            "column": ", ".join(columns),
            "calculation": rule["template"].format(*columns),
            "type": "Derived KPI",
            "unit": rule["unit"],
            "compute": rule["compute"],
            "description": rule["description"],
            "requirement_match": False,
        })

    return kpis


INTENT_KEYWORDS = {
    "Sales Performance": ["sales", "revenue"],
    "Revenue Analysis": ["sales", "revenue"],
    "Profitability Analysis": ["profit", "margin"],
    "Margin Analysis": ["profit", "margin"],
    "Cost Analysis": ["cost", "expense", "cogs"],
    "Discount Impact Analysis": ["discount"],
    "Volume Analysis": ["units", "quantity", "volume"],
}

FOCUS_KEYWORDS = {
    "Sales": ["sales", "revenue"],
    "Profit": ["profit", "margin"],
    "Discount": ["discount"],
    "Cost": ["cost", "expense", "cogs"],
}


def apply_requirement_priority(kpis, requirement_result):
    if not requirement_result:
        return kpis

    priority = set()

    for intent in requirement_result.get("suggested_kpi_intent", []):
        priority.update(INTENT_KEYWORDS.get(intent, []))

    for focus in requirement_result.get("focus_areas", []):
        priority.update(FOCUS_KEYWORDS.get(focus, []))

    for kpi in kpis:
        haystack = f"{kpi['kpi_name']} {kpi['calculation']}".lower()
        kpi["requirement_match"] = any(word in haystack for word in priority)

    # Stable sort keeps the original order within each group.
    return sorted(kpis, key=lambda k: k["requirement_match"], reverse=True)


def calculate_kpi_values(df, kpi_list):
    calculated = []

    for kpi in kpi_list:
        result = {k: v for k, v in kpi.items() if k != "compute"}

        try:
            series = [df[c] for c in kpi["columns"]]
            value = kpi["compute"](*series)
            result["value"] = round(float(value), 2) if is_finite(value) else None
        except Exception:
            result["value"] = None

        calculated.append(result)

    return calculated


def format_kpi_value(kpi):
    value = kpi.get("value")

    if value is None:
        return "Not available"

    unit = kpi.get("unit", PLAIN)

    if unit == PERCENT:
        return format_percent(value)

    return format_number(value, currency=(unit == CURRENCY))


def map_kpis(df, profile, requirement_result=None):
    numeric_columns = profile.get("numeric_columns", [])

    all_kpis = add_basic_kpis(df, numeric_columns) + add_derived_kpis(df, numeric_columns)
    all_kpis = apply_requirement_priority(all_kpis, requirement_result)
    calculated = calculate_kpi_values(df, all_kpis)

    return {
        "total_kpis_detected": len(calculated),
        "kpis": calculated,
    }
