## Agent 1 Output

# Business Analyst AI Copilot

A Streamlit-based AI business analytics copilot that allows users to upload a CSV file, enter a business requirement, and automatically generate requirement understanding, data profiling, KPI mapping, business insights, anomaly detection, and LLM-powered recommendations.

The project uses a LangGraph multi-agent workflow to coordinate multiple analytical agents and Gemini API for generating business recommendations.

---

## Project Overview

Business Analyst AI Copilot is designed to help business users and analysts quickly understand uploaded datasets and convert them into actionable insights.

Instead of manually inspecting columns, creating KPIs, and writing recommendations, the app performs an end-to-end analysis workflow:

1. Understands the user’s business requirement
2. Profiles and cleans the uploaded dataset
3. Detects KPI-ready columns
4. Calculates business KPIs
5. Generates business insights
6. Detects anomalies and data quality risks
7. Produces AI-generated recommendations using an LLM

---

## Key Features

### Requirement Understanding Agent

Interprets the user’s business requirement and identifies:

* Business goal
* Business domain
* Focus areas
* KPI intent
* Missing information

Example:

```text
I want to analyze sales performance, profit margin, discount impact, and revenue trends by country, product, customer segment, and discount band.
```

The agent detects focus areas such as sales, profit, discount, customer segment, product, country, and time.

---

### Data Profiling Agent

Profiles the uploaded CSV dataset and generates:

* Row and column count
* Missing value count
* Duplicate row count
* Data readiness score
* Numeric columns
* Categorical columns
* Date columns
* Time hierarchy columns
* Possible KPI columns
* Possible dimension columns
* Data quality observations

The agent also converts numeric-looking columns such as currency fields into usable numeric values.

---

### KPI Mapping Agent

Automatically detects and calculates business KPIs such as:

* Total Sales
* Total Profit
* Total Cost
* Total Units Sold
* Average Discount Amount
* Average Sale Price
* Profit Margin
* Gross Margin
* Average Revenue per Unit
* Discount to Sales Ratio

The agent also highlights KPIs that match the user’s business requirement.

---

### Business Insights Agent

Generates executive and dimension-level insights such as:

* Highest and lowest sales by country
* Highest and lowest profit by product
* Discount-to-sales ratio by segment
* Performance comparisons across regions, products, and categories
* Risk observations related to missing values and duplicates

---

### Anomaly Detection Agent

Detects potential business and data anomalies, including:

* Numeric outliers
* High discount-to-sales ratios
* Sales concentration risk
* Negative or low-performing groups
* Missing values
* Duplicate rows

Example anomaly:

```text
Laptop Pro contributes 42.82% of total sales by Product. This may indicate sales concentration risk.
```

---

### Recommendation Agent

Generates both rule-based and LLM-powered recommendations.

The rule-based recommendation layer provides deterministic recommendations based on profiling, KPI, and anomaly results.

The LLM recommendation layer uses Gemini API to generate:

* Executive interpretation
* Business recommendations
* Priority actions
* Stakeholder questions

---

## LangGraph Workflow

This project uses LangGraph to orchestrate the multi-agent workflow.

The workflow follows this sequence:

```text
User Requirement + CSV Upload
        ↓
Requirement Understanding Agent
        ↓
Data Profiling Agent
        ↓
KPI Mapping Agent
        ↓
Business Insights Agent
        ↓
Anomaly Detection Agent
        ↓
Recommendation Agent
        ↓
Streamlit Output
```

The app displays a workflow completion message when the LangGraph workflow runs successfully.

---

## Tech Stack

* Python
* Streamlit
* Pandas
* NumPy
* LangGraph
* LangChain
* Gemini API
* Google Generative AI
* Git/GitHub

---

## Project Structure

```text
business-analyst-ai-copilot/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
└── src/
    ├── requirement_agent.py
    ├── data_profiling_agent.py
    ├── kpi_mapping_agent.py
    ├── analysis_agent.py
    ├── anomaly_agent.py
    ├── recommendation_agent.py
    └── copilot_graph.py
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/business-analyst-ai-copilot.git
cd business-analyst-ai-copilot
```

Create and activate a virtual environment:

```bash
python -m venv venv
```

For Windows:

```bash
venv\Scripts\activate
```

For macOS/Linux:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Environment Variables

This project uses Gemini API for LLM-generated recommendations.

Set your Gemini API key as an environment variable.

For Windows PowerShell:

```powershell
$env:GOOGLE_API_KEY="your_gemini_api_key_here"
```

To check if the key is available:

```powershell
python -c "import os; print('SET' if os.getenv('GOOGLE_API_KEY') else 'NOT SET')"
```

Do not hardcode API keys inside the project files.

---

## Running the App

Run the Streamlit app:

```bash
streamlit run app.py
```

Then open the local Streamlit URL in your browser.

---

## Example Business Requirement

```text
I want to analyze sales performance, profit margin, discount impact, and revenue trends by country, product, customer segment, and discount band.
```

---

## Example Output

The app generates:

* Requirement understanding summary
* Dataset summary
* Data structure summary
* Data quality observations
* KPI mapping results
* Business insights
* Potential numeric outliers
* Business anomalies
* Rule-based recommendations
* LLM-generated recommendations

Example KPIs:

```text
Total Sales: $1,244,185.71
Total Profit: $277,285.34
Profit Margin: 22.29%
Discount to Sales Ratio: 13.10%
```

Example LLM recommendation:

```text
Address sales concentration risk by diversifying revenue beyond high-dependency products and categories.
```

---

## Current Status

The current version is a working MVP with:

* Multi-agent architecture
* LangGraph workflow orchestration
* CSV data upload
* Automated data profiling
* KPI detection and calculation
* Business insight generation
* Anomaly detection
* Gemini-powered LLM recommendations

---

## Future Improvements

Planned improvements include:

* Better UI formatting for LLM recommendations
* Interactive charts for KPI trends
* Downloadable PDF/Excel report generation
* Support for Excel file uploads
* More advanced anomaly detection methods
* Historical trend analysis
* Forecasting agent
* Chat-based follow-up question support
* Deployment to Streamlit Cloud

---

## Resume Description

Built a LangGraph-based Business Analyst AI Copilot that orchestrates requirement understanding, data profiling, KPI mapping, business insight generation, anomaly detection, and Gemini-powered recommendation agents for uploaded business datasets.

---

## Author

Developed by Poonam Kunwar.


