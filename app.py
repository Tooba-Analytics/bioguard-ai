import json
import time
import uuid
import streamlit as st
import plotly.graph_objects as go
from src.graph import create_workflow
from src.telemetry import persist_run, fetch_ledger

st.set_page_config(page_title="BioGuard AI", page_icon="🧬", layout="wide")

st.title("🧬 BioGuard AI — Autonomous Pharmacovigilance & Trial Intelligence")
st.warning(
    "**Research & Educational Disclaimer:** Built for exploratory biomedical data retrieval and workflow prototyping. "
    "Does **not** provide medical advice, diagnosis, treatment recommendations, or clinical trial eligibility determinations. "
    "The signal score is an **Exploratory Heuristic Signal Index (0–100, non-clinical)**—not a clinical risk score or statistical p-value."
)

PRESETS = {
    "Renal Dosing / Polypharmacy (Case 1)": (
        "64-year-old female with Type 2 Diabetes and Chronic Kidney Disease. "
        "Medications: Warfarin, Metformin, Lisinopril. Labs: HbA1c 8.7%, eGFR 44."
    ),
    "Oncology Targeted Therapy (Case 2)": (
        "51-year-old male with Non-Small Cell Lung Cancer (EGFR exon 19 deletion), taking Osimertinib."
    ),
    "Autoimmune / Lupus Nephritis (Case 3)": (
        "34-year-old female with Refractory Lupus Nephritis taking Mycophenolate Mofetil and Hydroxychloroquine."
    ),
    "Rare Disease Self-Correction": (
        "28-year-old male with idiopathic hypocomplementemic urticarial vasculitis taking Dapsone."
    ),
    "Custom Notes": "",
}

col_p1, col_p2, col_p3 = st.columns([2.2, 1.0, 1.0])
with col_p1:
    selected_preset = st.selectbox("Quick Sample Preset / Mode:", list(PRESETS.keys()))
with col_p2:
    trial_status = st.selectbox(
        "Clinical Trial Filter:",
        ["RECRUITING", "ACTIVE_NOT_RECRUITING", "ALL"],
    )
with col_p3:
    sample_depth_label = st.selectbox(
        "OpenFDA Sample Depth:",
        ["n=5 (Fast Demo)", "n=10 (Deeper Sample)"],
    )
    fda_sample_limit = 10 if sample_depth_label.startswith("n=10") else 5

demo_snapshot_fallback = st.toggle(
    "Resilient Demo Snapshot Fallback (instant offline/rate-limit safe mode)",
    value=False,
)

default_text = PRESETS[selected_preset]
notes_input = st.text_area(
    "Clinical / Research Notes (edit or enter custom notes):",
    value=default_text,
    placeholder="Enter patient profile, condition, medications, and labs...",
    height=100,
)

if "run_history" not in st.session_state:
    st.session_state.run_history = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None

if st.button("🚀 Run Autonomous Multi-Agent Audit", type="primary"):
    if not notes_input.strip():
        st.error("Please select a preset or enter clinical/research notes before running the audit.")
    else:
        run_id = str(uuid.uuid4())[:8]
        t0 = time.time()
        app_graph = create_workflow()

        with st.status(f"Executing Run `{run_id}`...", expanded=True) as status:
            try:
                state_out = app_graph.invoke({
                    "run_id": run_id,
                    "raw_notes": notes_input.strip(),
                    "trial_status": trial_status,
                    "fda_sample_limit": fda_sample_limit,
                    "demo_snapshot_fallback": demo_snapshot_fallback,
                    "fallback_mode_active": demo_snapshot_fallback,
                    "trace_logs": [],
                    "api_warnings": [],
                })
                for line in state_out.get("trace_logs", []):
                    st.write(line)
                status.update(label=f"Run `{run_id}` Complete", state="complete", expanded=False)
            except Exception as exc:
                status.update(label=f"Run `{run_id}` Encountered an Issue", state="error", expanded=True)
                st.error(
                    "A temporary network or model service issue occurred during execution. "
                    "Please retry in a moment or switch test cases."
                )
                with st.expander("Technical Error Details"):
                    st.code(str(exc))
                st.stop()

        latency = time.time() - t0
        patient_info = state_out.get("patient", {})
        cond_name = patient_info.get("primary_condition", "Unknown")
        grounded_flag = bool(state_out.get("grounding", {}).get("passed", True))
        critique_info = state_out.get("critique", {})
        init_snap = state_out.get("initial_snapshot", {})
        fb_active = bool(state_out.get("fallback_mode_active", False))
        retried = bool(
            init_snap.get("condition_query")
            and (
                init_snap.get("condition_query") != critique_info.get("broadened_condition")
                or init_snap.get("medications_query") != critique_info.get("fallback_medications")
            )
        )

        persist_run(
            run_id,
            cond_name,
            state_out["signal_score"],
            state_out["confidence_label"],
            len(state_out.get("trials", [])),
            grounded_flag,
            latency,
        )
        st.session_state.run_history.insert(0, {
            "run_id": run_id,
            "preset": selected_preset,
            "condition": cond_name,
            "fda_sample_limit": fda_sample_limit,
            "fallback_mode": fb_active,
            "retried": retried,
            "signal_score": state_out["signal_score"],
            "confidence": state_out["confidence_label"],
            "grounded": grounded_flag,
            "latency_s": round(latency, 2),
        })
        st.session_state.last_result = {
            "run_id": run_id,
            "latency": latency,
            "retried": retried,
            "fallback_mode_active": fb_active,
            "state_out": state_out,
        }

if st.session_state.last_result:
    last = st.session_state.last_result
    run_id = last["run_id"]
    latency = last["latency"]
    retried = last["retried"]
    state_out = last["state_out"]
    fb_active = bool(last.get("fallback_mode_active", state_out.get("fallback_mode_active", False)))
    patient_info = state_out.get("patient", {})
    cond_name = patient_info.get("primary_condition", "Unknown")
    grounded_flag = bool(state_out.get("grounding", {}).get("passed", True))
    critique_info = state_out.get("critique", {})
    init_snap = state_out.get("initial_snapshot", {})
    breakdown = state_out.get("signal_breakdown", {})

    if fb_active:
        st.info("🛡️ **Fallback Mode Active** — Using cached/curated snapshot resilience for API/rate-limit safety.")
    else:
        st.caption("🌐 **Live Cached API Mode** — Queries cached for 15 minutes (`ttl=900s`) to reduce rate-limit risk.")

    if retried:
        st.info(
            f"🔁 **Self-Correction Retry Triggered** | Reason: {critique_info.get('reason', 'Query refined')} | "
            f"Refined Condition: **{critique_info.get('broadened_condition')}**"
        )
    else:
        st.caption("✓ **Single-Pass Sufficient** — Initial retrieval met sufficiency checks.")

    api_warns = state_out.get("api_warnings", [])
    if api_warns:
        st.warning(
            "⚠️ **Partial Evidence / Resilience Notice:** Some upstream APIs or LLM calls fell back safely:\n"
            + "\n".join(f"- {w}" for w in api_warns)
        )

    tab1, tab2, tab3 = st.tabs([
        "📋 Grounded Report & Exports",
        "🔬 Raw & Normalized API Evidence",
        "📊 Production Ledger",
    ])

    with tab1:
        c_left, c_right = st.columns([1, 2.5])
        with c_left:
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=state_out["signal_score"],
                title={"text": "Exploratory Heuristic Signal Index (0–100, non-clinical)"},
                gauge={"axis": {"range": [0, 100]}},
            ))
            fig.update_layout(height=250, margin=dict(l=15, r=15, t=45, b=15))
            st.plotly_chart(fig, width="stretch")
            st.caption("Exploratory Heuristic Signal Index (0–100, non-clinical)")
            st.caption(f"API Mode: **{'Fallback Mode Active' if fb_active else 'Live Cached (TTL 900s)'}**")
            st.caption(f"Coverage: **{state_out['confidence_label']}**")
            st.caption(f"Citation Grounding: **{'PASSED' if grounded_flag else 'FLAGGED'}**")
            st.caption(f"Critic Loop: **{'Refined Retry' if retried else 'No Retry Needed'}**")

            with st.expander("Signal Index Breakdown (Transparent Formula)"):
                st.write(f"Base: `+{breakdown.get('base_pts', 10)}` | Drugs: `+{breakdown.get('drug_pts', 0)}`")
                st.write(f"Serious (in sample): `+{breakdown.get('serious_pts', 0)}` | Trials: `+{breakdown.get('trial_pts', 0)}`")
                st.write(f"Polypharmacy Overlap: `+{breakdown.get('polypharmacy_pts', 0)}` | Sample Limit: `n={breakdown.get('openfda_sample_limit_per_drug', 5)}`")
                st.json(breakdown)

            with st.expander("Grounding Verification Breakdown"):
                st.json(state_out.get("grounding", {}))
            st.metric("End-to-End Latency", f"{latency:.2f}s")
            st.json(patient_info)

        with c_right:
            st.markdown(state_out["final_report"])
            d1, d2 = st.columns(2)
            with d1:
                st.download_button(
                    "Download Report (.md)",
                    data=state_out["final_report"].encode("utf-8"),
                    file_name=f"bioguard_{run_id}.md",
                    mime="text/markdown",
                )
            with d2:
                st.download_button(
                    "Download Audit Payload (.json)",
                    data=json.dumps(state_out, indent=2, default=str).encode("utf-8"),
                    file_name=f"bioguard_{run_id}.json",
                    mime="application/json",
                )

    with tab2:
        st.subheader("Initial Query vs. Refined Query Comparison")
        cmp_l, cmp_r = st.columns(2)
        with cmp_l:
            st.markdown("**Initial Retrieval Pass**")
            st.write(f"Condition Query: `{init_snap.get('condition_query', cond_name)}`")
            st.write(f"Medications Query: `{init_snap.get('medications_query', patient_info.get('medications', []))}`")
            st.write(f"OpenFDA Sample Limit: `n={init_snap.get('fda_sample_limit', 5)}`")
            st.write(f"Trials Found: `{init_snap.get('trials_count', 0)}`")
            st.json(init_snap.get("trials", []))
        with cmp_r:
            st.markdown("**Final / Post-Critic Pass**")
            st.write(f"Condition Query: `{critique_info.get('broadened_condition', cond_name)}`")
            st.write(f"Medications Query: `{critique_info.get('fallback_medications', patient_info.get('medications', []))}`")
            st.write(f"Trials Found: `{len(state_out.get('trials', []))}`")
            st.json(state_out.get("trials", []))

        st.divider()
        st.subheader("NIH RxNorm Drug Normalization & Polypharmacy Cross-Check")
        st.json(state_out.get("normalized_drugs", []))
        st.json(state_out.get("polypharmacy", {}))
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("OpenFDA Sampled Events")
            st.json(state_out.get("fda_records", []))
        with col2:
            st.subheader("Final Recruiting Studies")
            st.json(state_out.get("trials", []))

    with tab3:
        ledger_df = fetch_ledger()
        st.subheader("DuckDB Audit Summary Metrics")
        m1, m2, m3 = st.columns(3)
        if not ledger_df.empty:
            total_runs = len(ledger_df)
            avg_latency = float(ledger_df["latency_s"].mean())
            pass_rate = float(ledger_df["grounded"].mean() * 100.0)
            m1.metric("Total Runs", f"{total_runs}")
            m2.metric("Average Latency", f"{avg_latency:.2f}s")
            m3.metric("Grounding Pass Rate", f"{pass_rate:.1f}%")
        else:
            m1.metric("Total Runs", "0")
            m2.metric("Average Latency", "0.00s")
            m3.metric("Grounding Pass Rate", "0.0%")

        st.divider()
        st.subheader("Filter & Search Audit Ledger")
        f1, f2, f3 = st.columns([2, 1, 1])
        with f1:
            search_q = st.text_input("Search by Condition or Run ID:", placeholder="e.g., Diabetes, NSCLC, a7f2...")
        with f2:
            ground_filter = st.selectbox("Grounding Status:", ["All", "Passed Only", "Flagged Only"])
        with f3:
            cov_filter = st.selectbox(
                "Evidence Coverage:",
                ["All", "High Evidence Coverage", "Partial Evidence Coverage", "Sparse Evidence (Manual Lookup Needed)"],
            )

        filtered_df = ledger_df.copy()
        if not filtered_df.empty:
            if search_q.strip():
                q = search_q.strip().lower()
                filtered_df = filtered_df[
                    filtered_df["condition"].astype(str).str.lower().str.contains(q, na=False)
                    | filtered_df["run_id"].astype(str).str.lower().str.contains(q, na=False)
                ]
            if ground_filter == "Passed Only":
                filtered_df = filtered_df[filtered_df["grounded"] == True]  # noqa: E712
            elif ground_filter == "Flagged Only":
                filtered_df = filtered_df[filtered_df["grounded"] == False]  # noqa: E712
            if cov_filter != "All":
                filtered_df = filtered_df[filtered_df["confidence_label"] == cov_filter]

        st.dataframe(filtered_df, width="stretch")
        if not filtered_df.empty:
            st.download_button(
                "Export Filtered Ledger (.csv)",
                data=filtered_df.to_csv(index=False).encode("utf-8"),
                file_name="bioguard_ledger.csv",
                mime="text/csv",
            )

        if st.session_state.run_history:
            st.subheader("Current Session Runs")
            st.dataframe(st.session_state.run_history, width="stretch")