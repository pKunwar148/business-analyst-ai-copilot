import numpy as np


def find_column(columns, keywords):
    for col in columns:
        col_lower = col.lower()

        if any(keyword in col_lower for keyword in keywords):
            return col

    return None


def safe_divide(numerator, denominator):
    if denominator == 0 or denominator is None:
        return None

    return numerator / denominator


def add_basic_kpis(df, numeric_columns):
    kpis = []

    kpi_rules = [
        {
            "name": "Total Sales",
            "keywords": ["sales", "revenue"],
            "aggregation": "SUM",
            "description": "Total revenue or sales generated."
        },
        {
            "name": "Total Profit",
            "keywords": ["profit"],
            "aggregation": "SUM",
            "description": "Total profit generated."
        },
        {
            "name": "Total Cost",
            "keywords": ["cost", "cogs", "expense"],
            "aggregation": "SUM",
            "description": "Total cost, expense, or cost of goods sold."
        },
        {
            "name": "Total Units Sold",
            "keywords": ["units", "quantity", "volume"],
            "aggregation": "SUM",
            "description": "Total quantity, units, or volume sold."
        },
        {
            "name": "Average Discount Amount",
            "keywords": ["discount"],
            "aggregation": "AVERAGE",
            "description": "Average discount given."
        },
        {
            "name": "Average Sale Price",
            "keywords": ["price"],
            "aggregation": "AVERAGE",
            "description": "Average selling price."
        }
    ]

    for rule in kpi_rules:
        matched_col = find_column(numeric_columns, rule["keywords"])

        if matched_col:
            kpis.append({
                "kpi_name": rule["name"],
                "column": matched_col,
                "calculation": f"{rule['aggregation']}({matched_col})",
                "type": "Basic KPI",
                "description": rule["description"],
                "requirement_match": False
            })

    return kpis


def add_derived_kpis(df, numeric_columns):
    kpis = []

    sales_col = find_column(numeric_columns, ["sales", "revenue"])
    profit_col = find_column(numeric_columns, ["profit"])
    cost_col = find_column(numeric_columns, ["cost", "cogs", "expense"])
    units_col = find_column(numeric_columns, ["units", "quantity", "volume"])
    discount_col = find_column(numeric_columns, ["discount"])

    if sales_col and profit_col:
        kpis.append({
            "kpi_name": "Profit Margin",
            "column": f"{profit_col}, {sales_col}",
            "calculation": f"SUM({profit_col}) / SUM({sales_col}) * 100",
            "type": "Derived KPI",
            "description": "Percentage of sales retained as profit.",
            "requirement_match": False
        })

    if sales_col and cost_col:
        kpis.append({
            "kpi_name": "Gross Margin",
            "column": f"{sales_col}, {cost_col}",
            "calculation": f"(SUM({sales_col}) - SUM({cost_col})) / SUM({sales_col}) * 100",
            "type": "Derived KPI",
            "description": "Sales remaining after cost as a percentage of sales.",
            "requirement_match": False
        })

    if sales_col and units_col:
        kpis.append({
            "kpi_name": "Average Revenue per Unit",
            "column": f"{sales_col}, {units_col}",
            "calculation": f"SUM({sales_col}) / SUM({units_col})",
            "type": "Derived KPI",
            "description": "Average revenue generated per unit sold.",
            "requirement_match": False
        })

    if discount_col and sales_col:
        kpis.append({
            "kpi_name": "Discount to Sales Ratio",
            "column": f"{discount_col}, {sales_col}",
            "calculation": f"SUM({discount_col}) / SUM({sales_col}) * 100",
            "type": "Derived KPI",
            "description": "Discount value as a percentage of total sales.",
            "requirement_match": False
        })

    return kpis


def apply_requirement_priority(kpis, requirement_result):
    if not requirement_result:
        return kpis

    kpi_intents = requirement_result.get("suggested_kpi_intent", [])
    focus_areas = requirement_result.get("focus_areas", [])

    priority_keywords = []

    if "Sales Performance" in kpi_intents or "Revenue Analysis" in kpi_intents:
        priority_keywords.extend(["sales", "revenue"])

    if "Profitability Analysis" in kpi_intents or "Margin Analysis" in kpi_intents:
        priority_keywords.extend(["profit", "margin"])

    if "Cost Analysis" in kpi_intents:
        priority_keywords.extend(["cost", "expense", "cogs"])

    if "Discount Impact Analysis" in kpi_intents:
        priority_keywords.append("discount")

    if "Volume Analysis" in kpi_intents:
        priority_keywords.extend(["units", "quantity", "volume"])

    if "Sales" in focus_areas:
        priority_keywords.extend(["sales", "revenue"])

    if "Profit" in focus_areas:
        priority_keywords.extend(["profit", "margin"])

    if "Discount" in focus_areas:
        priority_keywords.append("discount")

    if "Cost" in focus_areas:
        priority_keywords.extend(["cost", "expense", "cogs"])

    priority_keywords = list(set(priority_keywords))

    for kpi in kpis:
        kpi_name_lower = kpi["kpi_name"].lower()
        calculation_lower = kpi["calculation"].lower()

        kpi["requirement_match"] = any(
            keyword in kpi_name_lower or keyword in calculation_lower
            for keyword in priority_keywords
        )

    kpis = sorted(
        kpis,
        key=lambda item: item.get("requirement_match", False),
        reverse=True
    )

    return kpis


def calculate_kpi_values(df, kpi_list):
    calculated_kpis = []

    for kpi in kpi_list:
        kpi_copy = kpi.copy()

        try:
            if kpi["kpi_name"] == "Total Sales":
                value = df[kpi["column"]].sum()

            elif kpi["kpi_name"] == "Total Profit":
                value = df[kpi["column"]].sum()

            elif kpi["kpi_name"] == "Total Cost":
                value = df[kpi["column"]].sum()

            elif kpi["kpi_name"] == "Total Units Sold":
                value = df[kpi["column"]].sum()

            elif kpi["kpi_name"] == "Average Discount Amount":
                value = df[kpi["column"]].mean()

            elif kpi["kpi_name"] == "Average Sale Price":
                value = df[kpi["column"]].mean()

            elif kpi["kpi_name"] == "Profit Margin":
                profit_col, sales_col = [
                    x.strip() for x in kpi["column"].split(",")
                ]

                value = safe_divide(
                    df[profit_col].sum(),
                    df[sales_col].sum()
                )

                if value is not None:
                    value = value * 100

            elif kpi["kpi_name"] == "Gross Margin":
                sales_col, cost_col = [
                    x.strip() for x in kpi["column"].split(",")
                ]

                value = safe_divide(
                    df[sales_col].sum() - df[cost_col].sum(),
                    df[sales_col].sum()
                )

                if value is not None:
                    value = value * 100

            elif kpi["kpi_name"] == "Average Revenue per Unit":
                sales_col, units_col = [
                    x.strip() for x in kpi["column"].split(",")
                ]

                value = safe_divide(
                    df[sales_col].sum(),
                    df[units_col].sum()
                )

            elif kpi["kpi_name"] == "Discount to Sales Ratio":
                discount_col, sales_col = [
                    x.strip() for x in kpi["column"].split(",")
                ]

                value = safe_divide(
                    df[discount_col].sum(),
                    df[sales_col].sum()
                )

                if value is not None:
                    value = value * 100

            else:
                value = None

            if value is not None and np.isfinite(value):
                kpi_copy["value"] = round(float(value), 2)
            else:
                kpi_copy["value"] = None

        except Exception:
            kpi_copy["value"] = None

        calculated_kpis.append(kpi_copy)

    return calculated_kpis


def format_kpi_value(kpi):
    value = kpi.get("value")

    if value is None:
        return "Not available"

    kpi_name = kpi.get("kpi_name", "").lower()

    if "margin" in kpi_name or "ratio" in kpi_name:
        return f"{value:.2f}%"

    if (
        "sales" in kpi_name
        or "revenue" in kpi_name
        or "profit" in kpi_name
        or "cost" in kpi_name
        or "price" in kpi_name
        or "discount amount" in kpi_name
    ):
        return f"${value:,.2f}"

    return f"{value:,.2f}"


def map_kpis(df, profile, requirement_result=None):
    numeric_columns = profile.get("numeric_columns", [])

    basic_kpis = add_basic_kpis(df, numeric_columns)
    derived_kpis = add_derived_kpis(df, numeric_columns)

    all_kpis = basic_kpis + derived_kpis

    all_kpis = apply_requirement_priority(
        all_kpis,
        requirement_result
    )

    calculated_kpis = calculate_kpi_values(
        df,
        all_kpis
    )

    return {
        "total_kpis_detected": len(calculated_kpis),
        "kpis": calculated_kpis
    }