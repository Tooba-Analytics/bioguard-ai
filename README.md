# BioGuard AI — Autonomous Pharmacovigilance & Trial Intelligence

> **Research & Educational Disclaimer:** BioGuard AI is built for exploratory biomedical data retrieval and multi-agent workflow prototyping. It does **not** provide medical advice, clinical diagnosis, treatment recommendations, or clinical trial eligibility determinations. The signal score is an **Exploratory Heuristic Signal Index (0–100, non-clinical)**—not a clinical risk score or statistical p-value.

## Overview
BioGuard AI streamlines early-stage biomedical research and pharmacovigilance exploration by turning unstructured clinical or research notes into structured evidence summaries, polypharmacy signal checks, recruiting clinical trial lookups, and grounded reports with auditability.

- **Live Web App:** `https://bioguard-ai-ccnly5a4b92mqsspdwsdpc.streamlit.app/`
- **Repository:** `https://github.com/Tooba-Analytics/bioguard-ai`

## Multi-Agent Architecture & Workflow
Built with **LangGraph**, **LangChain (`langchain-groq`)**, and **Streamlit**, the workflow coordinates specialized stages with explicit state tracking:

1. **Triage Agent (`src/agents.py`):** Extracts structured fields (`age`, `sex`, `primary_condition`, `comorbidities`, `medications`, `lab_markers`) from raw research notes, with a deterministic regex fallback if LLM extraction encounters a transient error.
2. **Parallel Evidence Retrieval (`src/tools.py`, `src/agents.py`):** Queries **NIH RxNorm** for drug normalization and RxCUI lookup, **OpenFDA** for sampled adverse event reports (`n=5` or `n=10` per drug), and **ClinicalTrials.gov API v2** for studies filtered by condition and recruitment status, alongside polypharmacy co-occurrence and risk-domain checks.
3. **Critic & Query Refinement Loop (`src/agents.py`, `src/graph.py`):** Detects evidence gaps (unresolved RxNorm terms, `NO_MATCH` OpenFDA records, or zero/sparse trials) and can broaden/refine condition or medication queries up to `MAX_CRITIC_RETRIES` before synthesis.
4. **Synthesizer & Grounding Verifier (`src/agents.py`, `src/verifier.py`):** Generates a structured four-section Markdown report and runs grounding checks over NCT IDs, drug/RxCUI references, and numeric claims.
5. **Audit Ledger & Resilience (`src/telemetry.py`, `app.py`):** Caches API calls (`@st.cache_data(ttl=900)`), supports an optional **Resilient Demo Snapshot Fallback** mode, logs runs and metrics to **DuckDB**, and provides JSON/Markdown/CSV exports.

## Project Structure
- `app.py` — Streamlit UI, presets/filters, report tabs, exports, and DuckDB audit ledger view.
- `src/graph.py` — LangGraph state graph definition and conditional retry routing.
- `src/agents.py` — Triage, parallel retrieval, critic, heuristic signal scoring, and synthesizer/verifier agents.
- `src/tools.py` — RxNorm, OpenFDA, ClinicalTrials.gov integrations, caching, snapshot fallback, and polypharmacy analysis.
- `src/verifier.py` — Post-generation citation, drug/RxCUI, and numeric claim grounding checks.
- `src/schemas.py` — Pydantic models and agent graph state schema.
- `src/telemetry.py` — DuckDB initialization, run persistence, and summary/ledger queries.
- `src/config.py` — Model and retry/runtime configuration constants.

## Running Locally & Deployment Notes
1. Install dependencies from `requirements.txt` and configure required environment variables (such as `GROQ_API_KEY`).
2. Start the Streamlit app locally with `streamlit run app.py`.
3. On Streamlit Community Cloud, pushes/uploads to `main` in the linked GitHub repository can be synced and rebooted from **Manage app → Reboot app**.

## Limitations & Scope
- **Non-Clinical Exploratory Scope:** Intended for research and prototyping only; not for medical diagnosis, treatment decisions, or trial eligibility screening.
- **Bounded OpenFDA Sampling:** Sample sizes (`n=5` or `n=10` per drug) prioritize responsiveness and rate-limit safety over full epidemiological incidence or rare-event completeness.
- **Ephemeral Cloud Storage:** On ephemeral cloud containers, local DuckDB files can reset across container restarts or sleep cycles.

## Third-Party Disclosures & Attribution
- **LangGraph & LangChain (`langchain-groq`)** — Multi-agent workflow orchestration and model integration.
- **Groq LLM** — Structured extraction, query critique, and report generation.
- **NIH RxNorm API (`rxnav.nlm.nih.gov`)** — Drug normalization and RxCUI resolution.
- **OpenFDA Drug Adverse Event API (`api.fda.gov/drug/event.json`)** — Sampled adverse event records.
- **ClinicalTrials.gov API v2 (`clinicaltrials.gov/api/v2/studies`)** — Clinical study retrieval.
- **DuckDB, Streamlit & Plotly** — Audit logging, interactive UI, charts, and file exports.