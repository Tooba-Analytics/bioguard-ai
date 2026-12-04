# BioGuard AI — Autonomous Pharmacovigilance & Trial Intelligence

> **Research & Educational Disclaimer:** BioGuard AI is built for exploratory biomedical data retrieval and multi-agent workflow prototyping. It does **not** provide medical advice, clinical diagnosis, treatment recommendations, or clinical trial eligibility determinations. The signal score is an **Exploratory Heuristic Signal Index (0–100, non-clinical)**—not a clinical risk score or statistical p-value.

## Key Capabilities
- **Multi-Agent LangGraph Workflow:** Structured patient/research note triage, parallel evidence retrieval, self-correcting query refinement critic loop, grounded synthesis, and verification.
- **Polypharmacy & Risk Cross-Check:** Identifies co-occurring reactions and overlapping organ/risk domains across retrieved drug records.
- **Grounding & Citation Verifier:** Audits mentioned NCT IDs, RxNorm/drug context, and numeric claims against retrieved evidence.
- **Resilience & Caching:** `@st.cache_data(ttl=900, show_spinner=False)` on public APIs plus an optional **Resilient Demo Snapshot Fallback** mode.
- **Persistent Audit Ledger:** Logs runs, signal scores, coverage labels, latency, and grounding status in DuckDB with search, filtering, and CSV/JSON/Markdown exports.

## Sprint Timeline (Dec 1 – Dec 7, 2026)
- **Dec 1, 2026:** Create fresh GitHub repository for the sprint window, push/upload clean application code and documentation, and deploy to Streamlit Community Cloud.
- **Dec 2 – Dec 3, 2026:** Run end-to-end tests across presets, custom notes, trial status filters, `n=5` vs. `n=10` OpenFDA sample depths, and fallback/caching modes.
- **Dec 4 – Dec 5, 2026:** Record and edit a crisp ~2.5-minute demo video showing real workflow execution, self-correction/grounding checks, and ledger/exports.
- **Dec 6 – Dec 7, 2026:** Complete Devpost submission early with verified GitHub repository link, live app URL, demo video link, and disclosures ahead of the **Dec 7, 2026** deadline.

## Third-Party Disclosures & Attribution
- **LangGraph & LangChain (`langchain-groq`):** Multi-agent state orchestration and structured outputs.
- **Groq LLM:** Inference for extraction, query critique/refinement, and report synthesis.
- **NIH RxNorm API (`rxnav.nlm.nih.gov`):** Drug name normalization and RxCUI lookup.
- **OpenFDA API (`api.fda.gov/drug/event.json`):** Sampled adverse event reports (`limit=5` or `limit=10` per query).
- **ClinicalTrials.gov API v2 (`clinicaltrials.gov/api/v2/studies`):** Clinical trial record retrieval filtered by condition and recruitment status.
- **DuckDB:** Local/session audit ledger storage (`bioguard_audit.duckdb`).
- **Streamlit & Plotly:** Interactive web UI, gauge visualization, and file exports.

## Evidence & Deployment Limitations
- OpenFDA sampling uses small per-drug limits (`n=5` or `n=10`) for responsive exploration and does not represent full epidemiological incidence.
- On ephemeral cloud hosting, local SQLite/DuckDB files can reset across container restarts or sleep cycles.