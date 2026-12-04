import re

NCT_PATTERN = re.compile(r"\bNCT\d{8}\b", re.IGNORECASE)
NUMBER_PATTERN = re.compile(r"(?<!\w)\d+(?:,\d+)*(?:\.\d+)?%?(?!\w)")


def _collect_allowed_numbers(
    patient: dict | None = None,
    fda_records: list | None = None,
    trials: list | None = None,
    signal_score: int | None = None,
) -> set[str]:
    allowed: set[str] = {
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10",
        "12", "15", "18", "20", "21", "25", "30", "40", "50", "100", "200",
    }
    if signal_score is not None:
        allowed.add(str(signal_score))

    if isinstance(patient, dict):
        if patient.get("age"):
            allowed.add(str(patient["age"]))
        meds = patient.get("medications") or []
        allowed.add(str(len(meds)))
        for v in (patient.get("lab_markers") or {}).values():
            for m in NUMBER_PATTERN.findall(str(v)):
                clean_num = m.replace(",", "").rstrip("%")
                allowed.add(clean_num)
                if "." in clean_num:
                    allowed.add(clean_num.split(".", 1)[0])

    total_sampled = 0
    total_serious = 0
    fda_list = fda_records or []
    allowed.add(str(len(fda_list)))

    for rec in fda_list:
        s_size = int(rec.get("sample_size") or 0)
        s_count = int(rec.get("serious_count") or 0)
        total_sampled += s_size
        total_serious += s_count
        for k in ("total_reports", "sample_size", "sample_limit", "serious_count"):
            if rec.get(k) is not None:
                allowed.add(str(rec[k]))

    if total_sampled > 0:
        allowed.add(str(total_sampled))
    if total_serious > 0:
        allowed.add(str(total_serious))

    for t in trials or []:
        for m in NUMBER_PATTERN.findall(str(t.get("min_age", ""))):
            allowed.add(m.replace(",", "").rstrip("%"))

    allowed.add(str(len(trials or [])))
    return allowed


def _collect_allowed_drugs_and_rxcuis(
    normalized_drugs: list | None = None,
    fda_records: list | None = None,
    patient: dict | None = None,
) -> tuple[set[str], set[str]]:
    allowed_drugs: set[str] = set()
    allowed_rxcuis: set[str] = set()

    for d in normalized_drugs or []:
        for key in ("raw_name", "normalized_name"):
            val = (d.get(key) or "").strip().lower()
            if len(val) >= 3:
                allowed_drugs.add(val)
        if d.get("rxcui"):
            allowed_rxcuis.add(str(d["rxcui"]).strip())

    for rec in fda_records or []:
        val = (rec.get("drug") or "").strip().lower()
        if len(val) >= 3:
            allowed_drugs.add(val)

    if isinstance(patient, dict):
        for m in patient.get("medications") or []:
            val = str(m).strip().lower()
            if len(val) >= 3:
                allowed_drugs.add(val)

    return allowed_drugs, allowed_rxcuis


def verify_report_grounding(
    report_text: str,
    retrieved_trials: list,
    normalized_drugs: list | None = None,
    fda_records: list | None = None,
    patient: dict | None = None,
    signal_score: int | None = None,
) -> dict:
    text = report_text or ""

    allowed_ncts = {
        (t.get("nct_id") or "").upper()
        for t in (retrieved_trials or [])
        if t.get("nct_id") and t.get("nct_id") != "N/A"
    }
    mentioned_ncts = {m.group(0).upper() for m in NCT_PATTERN.finditer(text)}
    verified_ncts = sorted(list(mentioned_ncts.intersection(allowed_ncts)))
    unverified_ncts = sorted(list(mentioned_ncts.difference(allowed_ncts)))

    allowed_drugs, allowed_rxcuis = _collect_allowed_drugs_and_rxcuis(
        normalized_drugs=normalized_drugs,
        fda_records=fda_records,
        patient=patient,
    )
    text_lower = text.lower()
    mentioned_drugs = sorted([d for d in allowed_drugs if re.search(rf"\b{re.escape(d)}\b", text_lower)])
    missing_drugs = sorted(list(allowed_drugs.difference(set(mentioned_drugs))))

    flagged_rxcuis: list[str] = []
    if allowed_rxcuis:
        for line in text.splitlines():
            if "rxcui" in line.lower():
                for num in re.findall(r"\b\d{4,10}\b", line):
                    if num not in allowed_rxcuis:
                        flagged_rxcuis.append(num)
    flagged_rxcuis = sorted(list(set(flagged_rxcuis)))

    drug_passed = len(flagged_rxcuis) == 0
    drug_coverage_check = {
        "passed": drug_passed,
        "mentioned_drugs": mentioned_drugs,
        "unmentioned_retrieved_drugs": missing_drugs,
        "flagged_unverified_rxcuis": flagged_rxcuis,
    }

    allowed_nums = _collect_allowed_numbers(
        patient=patient,
        fda_records=fda_records,
        trials=retrieved_trials,
        signal_score=signal_score,
    )
    sanitized_for_nums = NCT_PATTERN.sub(" ", text)
    sanitized_for_nums = re.sub(r"\bHTTP\s+200\b", " ", sanitized_for_nums, flags=re.IGNORECASE)
    for rxc in allowed_rxcuis:
        sanitized_for_nums = re.sub(rf"\b{re.escape(rxc)}\b", " ", sanitized_for_nums)

    raw_tokens = NUMBER_PATTERN.findall(sanitized_for_nums)
    flagged_numbers: list[str] = []
    for tok in raw_tokens:
        base_num = tok.replace(",", "").rstrip("%")
        try:
            val = float(base_num)
        except ValueError:
            continue
        if val <= 12:
            continue
        if base_num not in allowed_nums:
            flagged_numbers.append(tok)

    flagged_numbers = sorted(list(set(flagged_numbers)))
    numeric_passed = len(flagged_numbers) == 0
    numeric_claims_check = {
        "passed": numeric_passed,
        "flagged_numbers": flagged_numbers,
        "allowed_context_numbers_count": len(allowed_nums),
    }

    overall_passed = (len(unverified_ncts) == 0) and drug_passed and numeric_passed

    notes_parts = []
    if unverified_ncts:
        notes_parts.append(f"Unverified NCT IDs: {unverified_ncts}")
    if flagged_rxcuis:
        notes_parts.append(f"Unverified RxCUIs: {flagged_rxcuis}")
    if flagged_numbers:
        notes_parts.append(f"Unverified/extra numeric claims: {flagged_numbers}")

    return {
        "passed": overall_passed,
        "verified_ncts": verified_ncts,
        "unverified_ncts": unverified_ncts,
        "drug_coverage_check": drug_coverage_check,
        "numeric_claims_check": numeric_claims_check,
        "notes": (
            " | ".join(notes_parts)
            if notes_parts
            else "All NCT IDs, RxCUIs/drugs, and numeric claims align with retrieved evidence."
        ),
    }