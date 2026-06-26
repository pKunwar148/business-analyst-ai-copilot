def detect_domain(requirement_text):
    text = requirement_text.lower()

    domain_keywords = {
        "Sales": [
            "sales",
            "revenue",
            "profit",
            "customer",
            "product",
            "discount",
            "margin"
        ],
        "Operations": [
            "operation",
            "delay",
            "efficiency",
            "process",
            "throughput",
            "cycle time",
            "productivity"
        ],
        "Inventory": [
            "inventory",
            "stock",
            "warehouse",
            "supply",
            "demand",
            "reorder",
            "shortage"
        ],
        "Support": [
            "ticket",
            "sla",
            "resolution",
            "support",
            "complaint",
            "response time"
        ],
        "Finance": [
            "cost",
            "expense",
            "budget",
            "margin",
            "cash flow",
            "forecast",
            "profitability"
        ]
    }

    matched_domains = []

    for domain, keywords in domain_keywords.items():
        if any(keyword in text for keyword in keywords):
            matched_domains.append(domain)

    if matched_domains:
        return matched_domains[0]

    return "General Business Analysis"


def detect_business_goal(requirement_text):
    text = requirement_text.lower()

    if "forecast" in text:
        return "Forecast future performance"

    if "anomaly" in text or "outlier" in text:
        return "Detect anomalies or unusual patterns"

    if "underperform" in text or "decline" in text or "drop" in text:
        return "Identify underperforming areas"

    if "trend" in text:
        return "Analyze trends over time"

    if "compare" in text or "comparison" in text:
        return "Compare business segments"

    if "sales" in text or "revenue" in text:
        return "Analyze sales performance"

    if "profit" in text or "margin" in text:
        return "Analyze profitability"

    if "inventory" in text or "stock" in text or "warehouse" in text:
        return "Analyze inventory performance"

    if "performance" in text:
        return "Analyze business performance"

    return "Understand business performance from the uploaded data"


def detect_focus_areas(requirement_text):
    text = requirement_text.lower()

    focus_keywords = {
        "Country": ["country", "countries"],
        "Region": ["region", "regional"],
        "State": ["state"],
        "City": ["city"],
        "Product": ["product", "products"],
        "Customer": ["customer", "customers"],
        "Segment": ["segment", "segments"],
        "Time": ["month", "year", "date", "trend", "time", "quarter", "week"],
        "Inventory": ["inventory", "stock", "warehouse", "reorder", "supply"],
        "Risk": ["risk", "risks", "shortage", "shortages"],
        "Demand": ["demand", "forecast"],
        "Discount": ["discount", "discounts"],
        "Cost": ["cost", "cogs", "expense"],
        "Profit": ["profit", "margin"],
        "Sales": ["sales", "revenue"],
        "Support": ["ticket", "sla", "resolution", "response time"]
    }

    focus_areas = []

    for area, keywords in focus_keywords.items():
        if any(keyword in text for keyword in keywords):
            focus_areas.append(area)

    return focus_areas


def detect_kpi_intent(requirement_text):
    text = requirement_text.lower()

    kpi_intent = []

    if any(word in text for word in ["sales", "revenue"]):
        kpi_intent.extend(["Sales Performance", "Revenue Analysis"])

    if any(word in text for word in ["profit", "margin"]):
        kpi_intent.extend(["Profitability Analysis", "Margin Analysis"])

    if any(word in text for word in ["cost", "cogs", "expense"]):
        kpi_intent.append("Cost Analysis")

    if any(word in text for word in ["unit", "units", "quantity", "volume"]):
        kpi_intent.append("Volume Analysis")

    if "discount" in text:
        kpi_intent.append("Discount Impact Analysis")

    if any(word in text for word in ["growth", "trend", "month", "year", "quarter"]):
        kpi_intent.extend(["Growth Analysis", "Trend Analysis"])

    if any(word in text for word in ["inventory", "stock", "warehouse"]):
        kpi_intent.extend(["Inventory Analysis", "Stock Optimization"])

    if any(word in text for word in ["ticket", "sla", "resolution", "support"]):
        kpi_intent.extend(["Support Performance", "SLA Analysis"])

    return list(dict.fromkeys(kpi_intent))


def detect_missing_information(requirement_text):
    text = requirement_text.lower()
    missing = []

    if len(requirement_text.strip()) < 15:
        missing.append("Business requirement is too short. More context may improve recommendations.")

    domain_words = [
        "sales",
        "profit",
        "cost",
        "inventory",
        "support",
        "operation",
        "trend",
        "revenue",
        "customer",
        "product",
        "warehouse"
    ]

    if not any(word in text for word in domain_words):
        missing.append("Business domain is not clearly mentioned.")

    analysis_words = [
        "by",
        "compare",
        "trend",
        "over time",
        "country",
        "product",
        "customer",
        "region",
        "segment",
        "month",
        "year"
    ]

    if not any(word in text for word in analysis_words):
        missing.append("No clear analysis breakdown mentioned, such as by product, country, segment, or time.")

    return missing


def understand_requirement(requirement_text):
    return {
        "original_requirement": requirement_text,
        "business_goal": detect_business_goal(requirement_text),
        "domain": detect_domain(requirement_text),
        "focus_areas": detect_focus_areas(requirement_text),
        "suggested_kpi_intent": detect_kpi_intent(requirement_text),
        "missing_information": detect_missing_information(requirement_text)
    }