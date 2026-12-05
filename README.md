# BioGuard AI — Autonomous Pharmacovigilance & Trial Intelligence

> **Research & Educational Disclaimer:** BioGuard AI is built for exploratory biomedical data retrieval and multi-agent workflow prototyping. It does **not** provide medical advice, clinical diagnosis, treatment recommendations, or clinical trial eligibility determinations. The signal score is an **Exploratory Heuristic Signal Index (0–100, non-clinical)**—not a clinical risk score or statistical p-value.

## Problem It Solves
Early-stage biomedical research and pharmacovigilance exploration often slows down due to fragmented tools and manual lookups:
- **Fragmented Evidence Sources:** Researchers must separately check drug normalization (`RxNorm`), sampled adverse event reports (`OpenFDA`), and clinical trial listings (`ClinicalTrials.gov`) instead of reviewing unified context in one pass.
- **Over-Specific or Sparse Queries:** Narrow medical conditions or complex drug lists frequently return zero or few trials on a first query, forcing manual trial-and-error searches.
- **Lack of Grounding & Run Traceability:** Unchecked LLM summaries can introduce unverified numbers or lack a clear record of what ran, how long it took, and what evidence was checked.

BioGuard AI addresses these bottlenecks with an end-to-end multi-agent pipeline, automatic query refinement on gaps, grounding verification, snapshot fallback resilience, and an exportable DuckDB audit ledger.

## Overview
BioGuard AI turns unstructured clinical or research notes into structured evidence summaries, polypharmacy signal checks, recruiting clinical trial lookups, citation-grounded reports, and auditable run logs.

- **Live Web App:** [BioGuard AI on Streamlit](https://bioguard-ai-ccnly5a4b92mqsspdwsdpc.streamlit.app/)
- **Source Code:** [Tooba-Analytics/bioguard-ai](https://github.com/Tooba-Analytics/bioguard-ai)
- **Video Walkthrough:** [BioGuard AI Walkthrough on YouTube](https://www.youtube.com/watch?v=YBnXRaJYZn4)

## Architecture Flow
    Clinical / Research Notes
            │
            ▼
     [1. Triage Agent] ──(fallback: regex extractor)──▶ Structured Patient/Research Profile
            │
            ▼
     [2. Parallel Evidence Retrieval]
       ├── NIH RxNorm ──────────▶ Drug Normalization & RxCUI
       ├── OpenFDA ─────────────▶ Sampled Adverse Events (n=5 or n=10) + Polypharmacy Check
       └── ClinicalTrials.gov ──▶ Filtered Trials (e.g., RECRUITING)
            │
            ▼
     [3. Critic Agent] ──(gaps & retries < MAX_CRITIC_RETRIES)──▶ Broaden Condition / Refine Meds ──┐
            │ (sufficient / max retries reached)                                                  │
            ▼                                                                                     │
     [4. Synthesizer & Verifier] ──▶ 4-Section Report + NCT / RxCUI / Numeric Grounding Check ◀───┘
            │
            ▼
     [5. DuckDB Audit Ledger & Exports] ──▶ Metrics, Filtering, CSV / JSON / Markdown Export

## Multi-Agent & System Components
- **Triage Agent (`src/agents.py`):** Extracts `age`, `sex`, `primary_condition`, `comorbidities`, `medications`, and `lab_markers` into a structured `PatientProfile`, with a deterministic regex fallback if LLM extraction fails transiently.
- **Parallel Evidence & Polypharmacy Engine (`src/tools.py`, `src/agents.py`):** Normalizes medications via NIH RxNorm, fetches sampled OpenFDA adverse events (`n=5` or `n=10`), queries ClinicalTrials.gov API v2, and checks shared reactions or risk domains across medications.
- **Self-Correcting Critic Loop (`src/agents.py`, `src/graph.py`):** Audits for unresolved RxNorm entries, `NO_MATCH` OpenFDA records, or zero/sparse trials, refining queries (such as broadening a narrow subtype to a parent condition) up to `MAX_CRITIC_RETRIES`.
- **Synthesizer & Grounding Verifier (`src/agents.py`, `src/verifier.py`):** Produces a structured four-section report and verifies cited NCT IDs, RxCUIs/drug names, and numeric claims against retrieved evidence.
- **Resilience, Caching & Audit Ledger (`src/telemetry.py`, `app.py`):** Uses `@st.cache_data(ttl=900)` for API caching, offers an optional **Resilient Demo Snapshot Fallback** mode, records run metadata and latency in **DuckDB**, and supports report/ledger exports.

## Project Structure
- `app.py` — Streamlit interface, presets/filters, grounded report view, exports, and DuckDB audit ledger.
- `src/graph.py` — LangGraph state graph and conditional critic retry routing.
- `src/agents.py` — Triage, parallel retrieval, critic, exploratory heuristic signal scoring, and synthesizer/verifier logic.
- `src/tools.py` — RxNorm, OpenFDA, ClinicalTrials.gov integrations, caching, snapshot fallback, and polypharmacy analysis.
- `src/verifier.py` — Post-generation verification for NCT IDs, drugs/RxCUIs, and numeric claims.
- `src/schemas.py` — Pydantic schemas and agent state definitions.
- `src/telemetry.py` — DuckDB audit table initialization, run logging, summary metrics, and ledger queries.
- `src/config.py` — Model selection and retry/runtime configuration constants.

## Local Setup & Cloud Deployment
1. Clone the repository and install dependencies:
   `pip install -r requirements.txt`
2. Set your environment variables (including `GROQ_API_KEY`) and start the app locally:
   `streamlit run app.py`
3. On Streamlit Community Cloud, update files in `main` on GitHub and use **Manage app → Reboot app** to sync changes.

## Limitations & Scope
- **Exploratory Non-Clinical Use Only:** Not a substitute for clinical judgment, medical advice, diagnosis, treatment selection, or clinical trial eligibility screening.
- **Bounded Adverse-Event Sampling:** Small per-drug sample limits (`n=5` or `n=10`) keep queries fast and rate-limit-safe, but do not capture full epidemiological incidence or every rare interaction.
- **Ephemeral Cloud Storage:** On ephemeral cloud instances, local DuckDB storage can reset across container restarts or sleep cycles.

## Third-Party Disclosures & Attribution
- **LangGraph & LangChain (`langchain-groq`)** — Multi-agent orchestration and structured model calls.
- **Groq LLM** — Extraction, query critique, and report synthesis.
- **NIH RxNorm API (`rxnav.nlm.nih.gov`)** — Drug normalization and RxCUI lookup.
- **OpenFDA Drug Adverse Event API (`api.fda.gov/drug/event.json`)** — Sampled adverse event records.
- **ClinicalTrials.gov API v2 (`clinicaltrials.gov/api/v2/studies`)** — Clinical study lookup.
- **DuckDB, Streamlit & Plotly** — Audit ledger storage, web UI, visualizations, and exports.
