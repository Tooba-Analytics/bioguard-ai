from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from src.config import API_TIMEOUT_SEC, MAX_RETRIES, MAX_WORKERS

try:
    import streamlit as st
    _cache_data = st.cache_data(ttl=900, show_spinner=False)
except Exception:
    def _cache_data(fn):
        return fn

_RISK_KEYWORDS = {
    "Bleeding / Hemorrhage": [
        "haemorrhage", "hemorrhage", "bleeding", "epistaxis", "haematuria",
        "hematuria", "melaena", "melena", "gi bleed", "intracranial haemorrhage",
    ],
    "Renal / Kidney": [
        "renal", "kidney", "nephritis", "creatinine", "egfr", "anuria",
        "oliguria", "acute kidney injury", "tubulointerstitial",
    ],
    "Hepatic / Liver": [
        "hepatic", "liver", "hepatitis", "transaminases", "bilirubin",
        "jaundice", "cholestasis", "hepatotoxicity",
    ],
    "Cardiac / Rhythm": [
        "arrhythmia", "tachycardia", "bradycardia", "qt", "torsades",
        "myocardial", "cardiac arrest", "palpitations", "syncope",
    ],
    "Infection / Sepsis": [
        "sepsis", "septic", "pneumonia", "bacteraemia", "bacteremia",
        "infection", "cellulitis", "erysipelas", "osteomyelitis",
    ],
}

_CURATED_DRUG_SNAPSHOTS = {
    "warfarin": {
        "rxcui": "11289",
        "normalized_name": "warfarin",
        "total_reports": 148200,
        "serious_count": 3,
        "reactions": ["Haemorrhage", "International normalised ratio increased", "Epistaxis", "Anaemia"],
    },
    "metformin": {
        "rxcui": "6809",
        "normalized_name": "metformin",
        "total_reports": 96450,
        "serious_count": 2,
        "reactions": ["Lactic acidosis", "Nausea", "Diarrhoea", "Renal impairment"],
    },
    "lisinopril": {
        "rxcui": "29046",
        "normalized_name": "lisinopril",
        "total_reports": 54120,
        "serious_count": 2,
        "reactions": ["Hypotension", "Hyperkalaemia", "Cough", "Renal failure"],
    },
    "osimertinib": {
        "rxcui": "1727470",
        "normalized_name": "osimertinib",
        "total_reports": 28910,
        "serious_count": 3,
        "reactions": ["Pneumonitis", "Rash", "Diarrhoea", "Electrocardiogram QT prolonged"],
    },
    "mycophenolate mofetil": {
        "rxcui": "68149",
        "normalized_name": "mycophenolate mofetil",
        "total_reports": 41200,
        "serious_count": 4,
        "reactions": ["Neutropenia", "Cytomegalovirus infection", "Diarrhoea", "Anaemia"],
    },
    "hydroxychloroquine": {
        "rxcui": "5521",
        "normalized_name": "hydroxychloroquine",
        "total_reports": 63800,
        "serious_count": 2,
        "reactions": ["Retinal toxicity", "Maculopathy", "Rash", "Electrocardiogram QT prolonged"],
    },
    "dapsone": {
        "rxcui": "3108",
        "normalized_name": "dapsone",
        "total_reports": 11340,
        "serious_count": 3,
        "reactions": ["Methaemoglobinaemia", "Haemolytic anaemia", "Drug rash with eosinophilia and systemic symptoms"],
    },
}

_CURATED_TRIALS_SNAPSHOT = [
    {
        "nct_id": "NCT05412890",
        "title": "Observational Pharmacovigilance & Biomarker Cohort in Complex Polypharmacy",
        "status": "RECRUITING",
        "min_age": "18 Years",
        "sex": "ALL",
    },
    {
        "nct_id": "NCT05891044",
        "title": "Long-Term Safety and Renal/Organ Outcomes Registry for Chronic Care Regimens",
        "status": "RECRUITING",
        "min_age": "21 Years",
        "sex": "ALL",
    },
]


def _session() -> requests.Session:
    s = requests.Session()
    retry = Retry(total=MAX_RETRIES, backoff_factor=0.4, status_forcelist=[429, 500, 502, 503, 504])
    s.mount("https://", HTTPAdapter(max_retries=retry))
    return s


def _curated_rxnorm_fallback(clean: str) -> dict:
    key = clean.lower()
    snap = _CURATED_DRUG_SNAPSHOTS.get(key)
    if snap:
        return {
            "raw_name": clean,
            "rxcui": snap["rxcui"],
            "normalized_name": snap["normalized_name"],
            "status": "DEMO_SNAPSHOT",
        }
    return {
        "raw_name": clean,
        "rxcui": None,
        "normalized_name": clean,
        "status": "DEMO_SNAPSHOT",
    }


def _curated_fda_fallback(clean: str, safe_limit: int) -> dict:
    key = clean.lower()
    snap = _CURATED_DRUG_SNAPSHOTS.get(key)
    if snap:
        return {
            "drug": clean,
            "status": "DEMO_SNAPSHOT",
            "total_reports": snap["total_reports"],
            "sample_size": safe_limit,
            "sample_limit": safe_limit,
            "serious_count": min(safe_limit, snap["serious_count"]),
            "reactions": snap["reactions"][:8],
        }
    return {
        "drug": clean,
        "status": "DEMO_SNAPSHOT",
        "total_reports": 1250,
        "sample_size": min(safe_limit, 2),
        "sample_limit": safe_limit,
        "serious_count": 1,
        "reactions": ["Adverse event (curated demo fallback)", "Fatigue"],
    }


@_cache_data
def _cached_rxnorm_request(clean: str) -> dict:
    url = "https://rxnav.nlm.nih.gov/REST/approximateTerm.json"
    r = _session().get(url, params={"term": clean, "maxEntries": 1}, timeout=API_TIMEOUT_SEC)
    if r.status_code == 200:
        candidates = r.json().get("approximateGroup", {}).get("candidate", [])
        if candidates:
            top = candidates[0]
            return {
                "raw_name": clean,
                "rxcui": top.get("rxcui"),
                "normalized_name": top.get("name") or clean,
                "status": "NORMALIZED",
                "http_status": 200,
            }
        return {
            "raw_name": clean,
            "rxcui": None,
            "normalized_name": clean,
            "status": "UNRESOLVED",
            "http_status": 200,
        }
    return {
        "raw_name": clean,
        "rxcui": None,
        "normalized_name": clean,
        "status": "ERROR",
        "http_status": r.status_code,
        "error": f"RxNorm HTTP {r.status_code}",
    }


def normalize_drug_rxnorm(drug_name: str, use_demo_fallback: bool = False) -> dict:
    clean = drug_name.strip()
    if not clean:
        return {"raw_name": drug_name, "normalized_name": "", "rxcui": None, "status": "EMPTY"}
    if use_demo_fallback:
        return _curated_rxnorm_fallback(clean)
    try:
        return _cached_rxnorm_request(clean)
    except Exception as exc:
        fb = _curated_rxnorm_fallback(clean)
        fb["error"] = str(exc)
        fb["fallback_reason"] = f"RxNorm fallback ({exc})"
        return fb


@_cache_data
def _cached_fda_request(clean: str, safe_limit: int) -> dict:
    url = "https://api.fda.gov/drug/event.json"
    params = {"search": f'patient.drug.medicinalproduct:"{clean}"', "limit": safe_limit}
    r = _session().get(url, params=params, timeout=API_TIMEOUT_SEC)
    if r.status_code == 200:
        payload = r.json()
        total_reports = payload.get("meta", {}).get("results", {}).get("total", 0)
        rows = payload.get("results", [])
        rx_set = set()
        serious = 0
        for item in rows:
            if str(item.get("serious")) == "1":
                serious += 1
            for rx in item.get("patient", {}).get("reaction", []):
                if rx.get("reactionmeddrapt"):
                    rx_set.add(rx["reactionmeddrapt"])
        return {
            "drug": clean,
            "status": "VERIFIED",
            "total_reports": int(total_reports or len(rows)),
            "sample_size": len(rows),
            "sample_limit": safe_limit,
            "serious_count": serious,
            "reactions": sorted(list(rx_set))[:8],
            "http_status": 200,
        }
    if r.status_code == 404:
        return {
            "drug": clean,
            "status": "NO_MATCH",
            "total_reports": 0,
            "sample_size": 0,
            "sample_limit": safe_limit,
            "serious_count": 0,
            "reactions": [],
            "http_status": 404,
        }
    return {
        "drug": clean,
        "status": "ERROR",
        "total_reports": 0,
        "sample_size": 0,
        "sample_limit": safe_limit,
        "serious_count": 0,
        "reactions": [],
        "http_status": r.status_code,
        "error": f"OpenFDA HTTP {r.status_code}",
    }


def fetch_fda_events(drug_query: str, sample_limit: int = 5, use_demo_fallback: bool = False) -> dict:
    clean = drug_query.strip()
    safe_limit = 10 if int(sample_limit) == 10 else 5
    if not clean:
        return {
            "drug": drug_query,
            "status": "INVALID",
            "total_reports": 0,
            "sample_size": 0,
            "sample_limit": safe_limit,
            "serious_count": 0,
            "reactions": [],
        }
    if use_demo_fallback:
        return _curated_fda_fallback(clean, safe_limit)
    try:
        res = _cached_fda_request(clean, safe_limit)
        if res.get("status") == "ERROR":
            fb = _curated_fda_fallback(clean, safe_limit)
            fb["error"] = res.get("error", "OpenFDA error")
            fb["fallback_reason"] = f"OpenFDA fallback ({fb['error']})"
            return fb
        return res
    except Exception as exc:
        fb = _curated_fda_fallback(clean, safe_limit)
        fb["error"] = str(exc)
        fb["fallback_reason"] = f"OpenFDA fallback ({exc})"
        return fb


def analyze_polypharmacy_signals(fda_records: list) -> dict:
    eligible_statuses = {"VERIFIED", "DEMO_SNAPSHOT"}
    verified = [r for r in (fda_records or []) if r.get("status") in eligible_statuses]
    if len(verified) < 2:
        return {
            "drug_count": len(verified),
            "co_occurring_reactions": [],
            "overlapping_risk_domains": [],
            "high_polypharmacy_risk": False,
            "summary": (
                "Single-drug or insufficient OpenFDA/snapshot records for multi-drug cross-check."
                if len(verified) < 2
                else "No multi-drug overlap detected."
            ),
        }

    reaction_to_drugs: dict[str, list[str]] = {}
    drug_domain_hits: dict[str, set[str]] = {}

    for rec in verified:
        drug = rec.get("drug", "Unknown")
        reactions = rec.get("reactions", []) or []
        domains_for_drug = set()

        for rx in reactions:
            rx_clean = rx.strip()
            if not rx_clean:
                continue
            reaction_to_drugs.setdefault(rx_clean, [])
            if drug not in reaction_to_drugs[rx_clean]:
                reaction_to_drugs[rx_clean].append(drug)

            rx_lower = rx_clean.lower()
            for domain, keywords in _RISK_KEYWORDS.items():
                if any(kw in rx_lower for kw in keywords):
                    domains_for_drug.add(domain)

        drug_domain_hits[drug] = domains_for_drug

    co_occurring = [
        {"reaction": rx, "drugs": drugs, "drug_count": len(drugs)}
        for rx, drugs in sorted(reaction_to_drugs.items())
        if len(drugs) >= 2
    ]

    domain_to_drugs: dict[str, list[str]] = {}
    for drug, doms in drug_domain_hits.items():
        for dom in doms:
            domain_to_drugs.setdefault(dom, []).append(drug)

    overlapping_domains = [
        {"domain": dom, "drugs": sorted(drugs), "drug_count": len(drugs)}
        for dom, drugs in sorted(domain_to_drugs.items())
        if len(drugs) >= 2
    ]

    high_risk = len(overlapping_domains) >= 1 or len(co_occurring) >= 2
    sample_cap = max((r.get("sample_limit", 5) for r in verified), default=5)
    summary = (
        f"Detected {len(overlapping_domains)} overlapping risk domain(s) and "
        f"{len(co_occurring)} shared reaction term(s) across {len(verified)} drug records."
        if (overlapping_domains or co_occurring)
        else f"No direct reaction overlap found across {len(verified)} sampled OpenFDA drug records (n={sample_cap} sample per drug)."
    )

    return {
        "drug_count": len(verified),
        "co_occurring_reactions": co_occurring,
        "overlapping_risk_domains": overlapping_domains,
        "high_polypharmacy_risk": high_risk,
        "summary": summary,
    }


@_cache_data
def _cached_trials_request(clean: str, normalized_status: str) -> tuple[list, dict]:
    url = "https://clinicaltrials.gov/api/v2/studies"
    params: dict = {"query.cond": clean, "pageSize": 4}
    if normalized_status and normalized_status != "ALL":
        params["filter.overallStatus"] = normalized_status
    r = _session().get(url, params=params, timeout=API_TIMEOUT_SEC)
    if r.status_code == 200:
        studies = r.json().get("studies", [])
        out = []
        for s in studies:
            proto = s.get("protocolSection", {})
            ident = proto.get("identificationModule", {})
            elig = proto.get("eligibilityModule", {})
            status_mod = proto.get("statusModule", {})
            out.append({
                "nct_id": ident.get("nctId", "N/A"),
                "title": ident.get("briefTitle", "Untitled"),
                "status": status_mod.get("overallStatus", normalized_status or "N/A"),
                "min_age": elig.get("minimumAge", "Not specified"),
                "sex": elig.get("sex", "ALL"),
            })
        return out, {"status": "VERIFIED", "error": None}
    return [], {
        "status": f"HTTP_{r.status_code}",
        "error": f"ClinicalTrials.gov returned HTTP {r.status_code}",
    }


def fetch_trials(condition: str, status_filter: str = "RECRUITING", use_demo_fallback: bool = False) -> tuple[list, dict]:
    clean = condition.strip()
    if not clean:
        return [], {"status": "EMPTY_CONDITION", "error": None}
    normalized_status = (status_filter or "").strip().upper()
    if use_demo_fallback:
        snap = [
            {**item, "status": normalized_status if normalized_status and normalized_status != "ALL" else item["status"]}
            for item in _CURATED_TRIALS_SNAPSHOT
        ]
        return snap, {"status": "DEMO_SNAPSHOT", "error": "Resilient Demo Snapshot Fallback enabled"}
    try:
        trials_out, meta = _cached_trials_request(clean, normalized_status)
        if meta.get("status", "").startswith("HTTP_") and meta.get("status") != "HTTP_404":
            snap = [
                {**item, "status": normalized_status if normalized_status and normalized_status != "ALL" else item["status"]}
                for item in _CURATED_TRIALS_SNAPSHOT
            ]
            return snap, {"status": "DEMO_SNAPSHOT", "error": meta.get("error")}
        return trials_out, meta
    except Exception as exc:
        snap = [
            {**item, "status": normalized_status if normalized_status and normalized_status != "ALL" else item["status"]}
            for item in _CURATED_TRIALS_SNAPSHOT
        ]
        return snap, {"status": "DEMO_SNAPSHOT", "error": str(exc)}


def collect_parallel_biomedical_evidence(
    medications: list,
    condition: str,
    trial_status: str = "RECRUITING",
    fda_sample_limit: int = 5,
    demo_snapshot_fallback: bool = False,
) -> tuple[list, list, list, list[str], bool]:
    safe_limit = 10 if int(fda_sample_limit) == 10 else 5
    norm_results, fda_results, warnings = [], [], []
    fallback_triggered = bool(demo_snapshot_fallback)

    if demo_snapshot_fallback:
        warnings.append("Resilient Demo Snapshot Fallback mode active: using curated offline biomedical snapshots.")

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        norm_futs = {
            pool.submit(normalize_drug_rxnorm, m, demo_snapshot_fallback): m
            for m in medications
        }
        trial_fut = pool.submit(fetch_trials, condition, trial_status, demo_snapshot_fallback)

        for fut in as_completed(norm_futs):
            res = fut.result()
            norm_results.append(res)
            if res.get("status") == "DEMO_SNAPSHOT" and not demo_snapshot_fallback:
                fallback_triggered = True
                warnings.append(f"RxNorm snapshot fallback for '{res.get('raw_name')}': {res.get('fallback_reason', 'API fallback')}")

        trials_results, trial_meta = trial_fut.result()
        if trial_meta.get("status") == "DEMO_SNAPSHOT" and not demo_snapshot_fallback:
            fallback_triggered = True
            warnings.append(f"ClinicalTrials.gov snapshot fallback: {trial_meta.get('error')}")

        fda_targets = [
            n["normalized_name"] if n.get("normalized_name") else n["raw_name"]
            for n in norm_results
        ]
        fda_futs = {
            pool.submit(fetch_fda_events, t, safe_limit, demo_snapshot_fallback): t
            for t in fda_targets
        }
        for fut in as_completed(fda_futs):
            fres = fut.result()
            fda_results.append(fres)
            if fres.get("status") == "DEMO_SNAPSHOT" and not demo_snapshot_fallback:
                fallback_triggered = True
                warnings.append(f"OpenFDA snapshot fallback for '{fres.get('drug')}': {fres.get('fallback_reason', 'API fallback')}")

    raw_order = {m.strip().lower(): i for i, m in enumerate(medications)}
    norm_results.sort(key=lambda x: raw_order.get(x["raw_name"].lower(), 999))
    return norm_results, fda_results, trials_results, warnings, fallback_triggered