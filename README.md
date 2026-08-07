# Business Analyst AI Copilot

A Streamlit app that takes a business CSV and a plain-English requirement, then
runs a LangGraph workflow to profile the data, calculate KPIs, analyse trends,
detect anomalies, and generate recommendations.

**Design principle: the LLM never does arithmetic.** Every number is computed
deterministically in pandas. The language model receives only finished results
and writes the narrative around them. This means the same file always produces
the same figures, and the calculation behind each KPI is shown on screen.

---

## Quick start

```bash
git clone https://github.com/pKunwar148/business-analyst-ai-copilot.git
cd business-analyst-ai-copilot

python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS / Linux

pip install -r requirements.txt
streamlit run app.py
```

Tick **"Use the bundled sample dataset"** to try it without your own file.

The app runs with no API key at all — it falls back to rule-based
recommendations. To enable AI-generated recommendations, add a key in the
sidebar or set an environment variable:

```powershell
$env:GOOGLE_API_KEY="your_gemini_key"     # free at aistudio.google.com
$env:GITHUB_TOKEN="your_github_pat"       # optional fallback
```

---

## Architecture

A supervisor agent plans and dispatches; specialists compute; a critic reviews
and can send work back.

```
requirement -> profiling -> [readiness gate]
                               |
              not ready -------+------- ready
                  |                        |
               triage                 SUPERVISOR <-----------+
                  |                        |                 |
                  |            dispatches one specialist     |
                  |                        |                 |
                  |          kpi / insights / trend /        |
                  |                  anomaly                 |
                  |                        |                 |
                  |              back to supervisor          |
                  |                        |                 |
                  |          plan done -> CRITIC ------------+
                  |                        |        gaps found
                  |                   satisfied
                  |                        |
                  +---------> REPORT WRITER
```

**Why this is a multi-agent system and not a pipeline:**

- **Dynamic routing.** The supervisor chooses which specialists run based on
  the question and the columns present. Two different questions over the same
  file produce different execution paths.
- **Cycles.** The supervisor is re-entered after every specialist, and the
  critic can route back to it. The number of steps is not fixed at build time.
- **Self-correction.** The critic evaluates the findings against the original
  question and can request additional specialists, bounded by a revision limit.
- **Tool use.** The Explorer Agent is given a catalog of pandas tools and
  decides which to call, with which arguments, and when it has enough. The
  loop is bounded so a confused model cannot run forever.
- **Memory.** Follow-up questions carry the conversation and the previous
  turn's findings, so the supervisor plans only the additional work needed
  rather than recomputing everything.
- **Graceful degradation.** With no API key every LLM agent falls back to
  deterministic behaviour, so the app still runs end to end.

**The deterministic core is preserved on purpose.** Specialists still compute
every number in pandas. The LLM decides *what to run*, never *what the answer
is*.

## Agents

| Agent | What it does | Uses AI |
|---|---|---|
| Supervisor | Plans which specialists to dispatch, and in what order | Yes |
| Critic | Reviews findings against the question, can request more work | Yes |
| Requirement | Interprets stakeholder intent and the implied question | Yes |
| Root Cause | Attributes change to groups (pandas), then reasons about causes | Yes |
| Explorer | Chooses and calls analytics tools to answer a narrow question | Yes |
| Data Profiling | Cleans column names, parses currency/percent text to numeric, classifies columns, scores readiness | No |
| Data Triage | Explains why a dataset cannot be analysed | No |
| KPI Mapping | Detects and calculates basic and derived KPIs | No |
| Business Insights | Top/bottom performers per dimension, threshold-based risks | No |
| Trend Analysis | Period-over-period movement, peaks, sharpest swings | No |
| Anomaly Detection | IQR outliers, concentration risk, negative-profit groups | No |
| Recommendation | Executive interpretation and prioritised actions | Yes |

---

## Tech stack

Python, Streamlit, pandas, NumPy, LangGraph, LangChain (Google GenAI), OpenAI
SDK (for GitHub Models), pytest.

---

## Provider fallback

The recommendation agent tries providers in order and degrades cleanly:

1. **Gemini** via LangChain — `GOOGLE_API_KEY`
2. **GitHub Models** via the OpenAI SDK — `GITHUB_TOKEN`
3. **Rule-based** — always available, no network required

Adding a provider means adding one entry to the `PROVIDERS` dict in
`src/recommendation_agent.py`.

---

## Tests

```bash
pytest tests/ -q
```

38 tests covering currency parsing, the 0.6 conversion threshold, KPI
arithmetic, outlier bounds, the concentration threshold, missing-value
handling, period ordering, the routing gate, supervisor planning, the critic
revision cycle, contribution-share arithmetic, tool argument validation,
explorer loop bounding, conversation carry-forward, and recovery from
malformed model output.

LLM-dependent tests use an injected stub via `llm_client.set_test_hook`, so the
suite runs offline with no API key.

---

## Known limitations

Being explicit about where this breaks down:

- **KPI detection is keyword-based.** It matches column names against word
  lists, so it works well on retail and e-commerce schemas but will find
  nothing in a dataset with domain-specific column names such as `LH_REV` or
  `Proc_Cd`. A production version would need semantic column matching.
- **A single upload has no baseline.** Trend analysis works within one file,
  but the tool cannot compare against a target, a prior period outside the
  file, or an industry benchmark — so it reports what the numbers are, not
  whether they are good.
- **Recommendations are constrained but generic.** The LLM only sees computed
  aggregates, which keeps it honest but limits specificity. Advice such as
  "diversify revenue" is directionally correct rather than actionable.
- **Thresholds are heuristics.** The 0.6 numeric conversion ratio, the 2–50
  unique-value dimension filter, and the concentration multiple are tuned
  choices, not learned parameters.
- **Free-tier LLM providers may use prompts for training.** Fine for the
  sample data; a real deployment would need a paid tier or Vertex AI.

---

## Possible next steps

- Semantic column matching to replace keyword heuristics
- Industry benchmarking via a search-grounded LLM, to give KPIs external context
- Persisting uploads so month-over-month comparison becomes possible
- Excel upload support and PDF export

---

Developed by Poonam Kunwar.
