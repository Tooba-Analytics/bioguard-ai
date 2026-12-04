import re
from langchain_groq import ChatGroq
from src.config import DEFAULT_MODEL, MAX_CRITIC_RETRIES
from src.schemas import AgentState, PatientProfile, CritiqueDecision
from src.tools import collect_parallel_biomedical_evidence, analyze_polypharmacy_signals
from src.verifier import verify_report_grounding

llm = ChatGroq(model=DEFAULT_MODEL, temperature=0.1)


def _score_evidence(meds: list, fda: list, trials: list, poly: dict, sample_limit: int = 5) -> tuple[int, str, dict]:
    eligible_statuses = {"VERIFIED", "DEMO_SNAPSHOT"}
    verified = [x for x in fda if x.get("status") in eligible_statuses]
    samples = sum(x.get("sample_size", 0) for x in verified)
    serious = sum(x.get("serious_count", 0) for x in verified)

    base_pts = 10
    drug_pts = min(20, len(meds) * 5)
    serious_pts = int((serious / max(1, samples)) * 40)
    trial_pts = min(20, len(trials) * 5)
    poly_pts = 10 if (poly.get("overlapping_risk_domains") or poly.get("co_occurring_reactions")) else 0
    raw_total = base_pts + drug_pts + serious_pts + trial_pts + poly_pts
    score = max(5, min(95, raw_total))

    ratio = len(verified) / max(1, len(meds))
    if ratio >= 0.75 and len(trials) > 0:
        label = "High Evidence Coverage"
    elif ratio >= 0.35 or len(trials) > 0:
        label = "Partial Evidence Coverage"
    else:
        label = "Sparse Evidence (Manual Lookup Needed)"

    breakdown = {
        "metric_type": "Exploratory Heuristic Signal Index (0-100, non-clinical)",
        "base_pts": base_pts,
        "drug_pts": drug_pts,
        "serious_pts": serious_pts,
        "trial_pts": trial_pts,
        "polypharmacy_pts": poly_pts,
        "clamped_score": score,
        "sampled_events_total": samples,
        "serious_in_sample": serious,
        "openfda_sample_limit_per_drug": 10 if int(sample_limit) == 10 else 5,
        "disclaimer": "Non-clinical heuristic for exploratory retrieval only; not a clinical risk score or statistical p-value.",
    }
    return score, label, breakdown


def _detect_evidence_gaps(norm_drugs: list, fda_data: list, trials_data: list) -> list[str]:
    gaps = []
    unresolved = [d.get("raw_name") for d in norm_drugs if d.get("status") in ("UNRESOLVED", "ERROR")]
    no_match_fda = [f.get("drug") for f in fda_data if f.get("status") in ("NO_MATCH", "ERROR")]

    if unresolved:
        gaps.append(f"RxNorm unresolved/error for: {unresolved}")
    if no_match_fda:
        gaps.append(f"OpenFDA no match/error for: {no_match_fda}")
    if len(trials_data) == 0:
        gaps.append("Zero recruiting ClinicalTrials.gov studies found")
    elif len(trials_data) < 2:
        gaps.append(f"Sparse recruiting trials found ({len(trials_data)} study)")
    return gaps


def _fallback_profile_from_notes(raw_notes: str) -> PatientProfile:
    age_match = re.search(r"\b(\d{1,3})[\s-]*year[\s-]*old\b", raw_notes, re.IGNORECASE)
    age = int(age_match.group(1)) if age_match else 0
    sex = "Female" if re.search(r"\bfemale\b", raw_notes, re.IGNORECASE) else (
        "Male" if re.search(r"\bmale\b", raw_notes, re.IGNORECASE) else "Unknown"
    )
    meds_match = re.search(r"medications?\s*:\s*([^\n.]+)", raw_notes, re.IGNORECASE)
    meds = [m.strip() for m in meds_match.group(1).split(",") if m.strip()] if meds_match else []
    cond_match = re.search(r"(?:with|condition)\s+([^.\n]+)", raw_notes, re.IGNORECASE)
    condition = cond_match.group(1).strip() if cond_match else raw_notes[:80].strip()
    return PatientProfile(age=age, sex=sex, primary_condition=condition, medications=meds)


def _build_deterministic_fallback_report(
    patient: dict,
    norm_drugs: list,
    fda_records: list,
    poly: dict,
    trials: list,
    score: int,
    label: str,
    warnings: list[str],
) -> str:
    meds_str = ", ".join(patient.get("medications") or []) or "Not specified"
    drug_lines = "\n".join(
        f"- **{d.get('raw_name')}** -> Normalized: `{d.get('normalized_name')}` "
        f"(RxCUI: `{d.get('rxcui') or 'N/A'}`, Status: `{d.get('status')}`)"
        for d in norm_drugs
    ) or "- No normalized drug records available."

    fda_lines = "\n".join(
        f"- **{f.get('drug')}** (Status: `{f.get('status')}`, Total Reports: `{f.get('total_reports', 0)}`, "
        f"Sample: `n={f.get('sample_size', 0)}` [limit={f.get('sample_limit', 5)}], Serious in Sample: `{f.get('serious_count', 0)}`): "
        f"{', '.join(f.get('reactions') or []) or 'No sampled reactions'}"
        for f in fda_records
    ) or "- No OpenFDA records retrieved."

    trial_lines = "\n".join(
        f"- **{t.get('nct_id')}**: {t.get('title')} (Status: `{t.get('status', 'N/A')}`, "
        f"Min Age: `{t.get('min_age', 'N/A')}`, Sex: `{t.get('sex', 'ALL')}`)"
        for t in trials
    ) or "- No matching trials retrieved in this pass."

    warn_block = "\n".join(f"- {w}" for w in warnings) if warnings else "- Partial/fallback summary generated safely."

    return (
        f"### 1. Research Overview & Evidence Limitations\n"
        f"- **Condition Focus:** {patient.get('primary_condition', 'Unknown')} | **Medications:** {meds_str}\n"
        f"- **Evidence Coverage:** {label} | **Exploratory Heuristic Signal Index (0–100, non-clinical):** `{score}/100`\n"
        f"- **Fallback / Resilience Notes:**\n{warn_block}\n\n"
        f"### 2. Drug Normalization, OpenFDA Signals & Polypharmacy Cross-Check\n"
        f"{drug_lines}\n{fda_lines}\n"
        f"- **Polypharmacy Cross-Check:** {poly.get('summary', 'Not available')}\n\n"
        f"### 3. Recruiting ClinicalTrials.gov Entries\n"
        f"{trial_lines}\n\n"
        f"### 4. Follow-Up Questions for Domain Experts\n"
        f"1. Which retrieved safety signals or polypharmacy overlaps warrant clinical pharmacist/specialist review?\n"
        f"2. Do any listed clinical trials match eligibility criteria after full protocol screening?"
    )


def triage_agent(state: AgentState):
    logs = list(state.get("trace_logs", []))
    warnings = list(state.get("api_warnings", []))
    try:
        extractor = llm.with_structured_output(PatientProfile)
        profile = extractor.invoke(f"Extract structured biomedical & research fields from:\n{state['raw_notes']}")
        logs.append(f"[Triage Agent] Condition='{profile.primary_condition}' | Meds={profile.medications}")
    except Exception as exc:
        profile = _fallback_profile_from_notes(state["raw_notes"])
        msg = f"LLM Triage fallback used due to transient error: {exc}"
        warnings.append(msg)
        logs.append(f"[Triage Agent -> Fallback] Condition='{profile.primary_condition}' | Reason={exc}")

    return {
        "patient": profile.model_dump(),
        "retry_count": 0,
        "initial_snapshot": {},
        "fallback_mode_active": bool(state.get("demo_snapshot_fallback", False)),
        "api_warnings": warnings,
        "trace_logs": logs,
    }


def parallel_evidence_agent(state: AgentState):
    patient = state["patient"]
    retry = state.get("retry_count", 0)
    critique = state.get("critique") or {}
    sample_limit = 10 if int(state.get("fda_sample_limit", 5)) == 10 else 5
    demo_fallback_opt = bool(state.get("demo_snapshot_fallback", False))

    base_meds = patient.get("medications", [])
    cond_query = (
        critique.get("broadened_condition")
        if retry > 0 and critique.get("broadened_condition")
        else patient["primary_condition"]
    )
    meds_query = (
        critique.get("fallback_medications")
        if retry > 0 and critique.get("fallback_medications")
        else base_meds
    )

    trial_status = state.get("trial_status", "RECRUITING")
    norm_drugs, fda_data, trials_data, tool_warnings, fb_triggered = collect_parallel_biomedical_evidence(
        meds_query,
        cond_query,
        trial_status=trial_status,
        fda_sample_limit=sample_limit,
        demo_snapshot_fallback=demo_fallback_opt,
    )
    poly_data = analyze_polypharmacy_signals(fda_data)

    warnings = list(state.get("api_warnings", []))
    for w in tool_warnings:
        if w not in warnings:
            warnings.append(w)

    fallback_active = bool(state.get("fallback_mode_active", False) or fb_triggered)

    updates: dict = {
        "normalized_drugs": norm_drugs,
        "fda_records": fda_data,
        "polypharmacy": poly_data,
        "trials": trials_data,
        "fallback_mode_active": fallback_active,
        "api_warnings": warnings,
    }

    if retry == 0:
        updates["initial_snapshot"] = {
            "condition_query": cond_query,
            "medications_query": meds_query,
            "fda_sample_limit": sample_limit,
            "normalized_drugs": norm_drugs,
            "fda_records": fda_data,
            "trials": trials_data,
            "trials_count": len(trials_data),
        }

    logs = list(state.get("trace_logs", []))
    logs.append(
        f"[Parallel Retrieval #{retry + 1}] Condition='{cond_query}' | Meds={meds_query} | "
        f"FDA_Sample_Limit=n={sample_limit} | FallbackActive={fallback_active} | "
        f"RxNorm={len(norm_drugs)} | OpenFDA={len(fda_data)} | Trials={len(trials_data)}"
    )
    updates["trace_logs"] = logs
    return updates


def critic_agent(state: AgentState):
    gaps = _detect_evidence_gaps(
        state.get("normalized_drugs", []),
        state.get("fda_records", []),
        state.get("trials", []),
    )
    can_retry = state.get("retry_count", 0) < MAX_CRITIC_RETRIES
    logs = list(state.get("trace_logs", []))
    warnings = list(state.get("api_warnings", []))

    try:
        critic = llm.with_structured_output(CritiqueDecision)
        prompt = f"""
        Audit biomedical evidence completeness and decide whether to refine queries:
        - Primary Condition: {state['patient']['primary_condition']}
        - Current Medications: {state['patient'].get('medications', [])}
        - Normalized Drugs: {state.get('normalized_drugs', [])}
        - OpenFDA Records: {state.get('fda_records', [])}
        - Recruiting Trials Found: {len(state.get('trials', []))}
        - Detected Gaps: {gaps if gaps else ["None"]}
        - Current Retry Count: {state.get('retry_count', 0)} (Max Allowed Retries: {MAX_CRITIC_RETRIES})

        Rules:
        1. If there are gaps (UNRESOLVED RxNorm, NO_MATCH OpenFDA, or 0/sparse trials) AND Current Retry Count < {MAX_CRITIC_RETRIES}:
           Set is_sufficient=False, explain the exact gap in reason, provide a broader clinical condition in broadened_condition
           (for example, if a rare/specific subtype returns 0 trials, broaden to the parent condition like "urticarial vasculitis" or "vasculitis"),
           and provide cleaned/fallback medication names in fallback_medications.
        2. Otherwise set is_sufficient=True, set broadened_condition to Primary Condition, and set fallback_medications to Current Medications.
        """
        decision = critic.invoke(prompt)
        will_retry = (not decision.is_sufficient) and can_retry
        if will_retry:
            logs.append(
                f"[Critic -> Retry] Reason: {decision.reason} | "
                f"Refined Condition='{decision.broadened_condition}' | Meds={decision.fallback_medications}"
            )
        else:
            logs.append(f"[Critic -> Proceed] {decision.reason}")
        decision_dict = decision.model_dump()
    except Exception as exc:
        fallback_cond = state["patient"]["primary_condition"].split("(")[0].strip()
        decision_dict = {
            "is_sufficient": not (bool(gaps) and can_retry),
            "reason": f"Fallback critic heuristic used due to LLM transient error ({exc}). Gaps: {gaps}",
            "broadened_condition": fallback_cond or state["patient"]["primary_condition"],
            "fallback_medications": state["patient"].get("medications", []),
        }
        warnings.append(f"Critic LLM fallback used: {exc}")
        logs.append(f"[Critic -> Fallback] {decision_dict['reason']}")

    return {
        "critique": decision_dict,
        "retry_count": state.get("retry_count", 0) + 1,
        "api_warnings": warnings,
        "trace_logs": logs,
    }


def synthesizer_and_verifier_agent(state: AgentState):
    sample_limit = 10 if int(state.get("fda_sample_limit", 5)) == 10 else 5
    poly = state.get("polypharmacy") or analyze_polypharmacy_signals(state.get("fda_records", []))
    score, label, breakdown = _score_evidence(
        state["patient"].get("medications", []),
        state.get("fda_records", []),
        state.get("trials", []),
        poly,
        sample_limit=sample_limit,
    )
    logs = list(state.get("trace_logs", []))
    warnings = list(state.get("api_warnings", []))
    fallback_active = bool(state.get("fallback_mode_active", False))

    prompt = f"""
    You are a Biomedical Research Summarizer.
    Rely STRICTLY on the JSON below. Do NOT invent NCT IDs, clinical risk scores, statistical p-values, or medical advice.
    Always refer to the score as "Exploratory Heuristic Signal Index (0–100, non-clinical)" and note OpenFDA sample size (limit=n={sample_limit} per drug).
    If Fallback Mode Active is True, explicitly note that curated demo snapshot data was used for resilience.

    Patient Profile: {state['patient']}
    Fallback Mode Active: {fallback_active}
    Initial vs Refined Query Audit: {state.get('critique', {})}
    RxNorm Normalized Drugs: {state.get('normalized_drugs', [])}
    OpenFDA Sampled Records: {state.get('fda_records', [])}
    Polypharmacy & Risk Cross-Check: {poly}
    Recruiting Trials: {state.get('trials', [])}
    Evidence Coverage: {label}
    Exploratory Heuristic Signal Index (0-100, non-clinical): {score}/100
    Signal Breakdown (transparent engineering components): {breakdown}

    Write a clean Markdown summary with these exact headings:
    ### 1. Research Overview & Evidence Limitations
    ### 2. Drug Normalization, OpenFDA Signals & Polypharmacy Cross-Check
    ### 3. Recruiting ClinicalTrials.gov Entries
    ### 4. Follow-Up Questions for Domain Experts
    """
    try:
        draft = llm.invoke(prompt).content
    except Exception as exc:
        fallback_active = True
        warnings.append(f"Synthesizer LLM fallback used due to transient error: {exc}")
        draft = _build_deterministic_fallback_report(
            patient=state.get("patient", {}),
            norm_drugs=state.get("normalized_drugs", []),
            fda_records=state.get("fda_records", []),
            poly=poly,
            trials=state.get("trials", []),
            score=score,
            label=label,
            warnings=warnings,
        )
        logs.append(f"[Synthesizer -> Partial Evidence Fallback] Reason: {exc}")

    grounding = verify_report_grounding(
        report_text=draft,
        retrieved_trials=state.get("trials", []),
        normalized_drugs=state.get("normalized_drugs", []),
        fda_records=state.get("fda_records", []),
        patient=state.get("patient", {}),
        signal_score=score,
    )

    final_text = draft if grounding["passed"] else f"{draft}\n\n> **Grounding Warning:** {grounding['notes']}"

    logs.append(f"[Verifier & Synthesizer] Grounding={grounding['passed']} | Signal={score}/100 ({label}).")
    return {
        "polypharmacy": poly,
        "fallback_mode_active": fallback_active,
        "api_warnings": warnings,
        "grounding": grounding,
        "final_report": final_text,
        "signal_score": score,
        "confidence_label": label,
        "signal_breakdown": breakdown,
        "trace_logs": logs,
    }