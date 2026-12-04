from typing import TypedDict, List, Dict, Any
from pydantic import BaseModel, Field

class PatientProfile(BaseModel):
    age: int = Field(default=0)
    sex: str = Field(default="Unknown")
    primary_condition: str = Field(description="Primary condition or research focus")
    comorbidities: List[str] = Field(default_factory=list)
    medications: List[str] = Field(default_factory=list)
    lab_markers: Dict[str, str] = Field(default_factory=dict)

class CritiqueDecision(BaseModel):
    is_sufficient: bool = Field(description="True if retrieved biomedical evidence is sufficient")
    reason: str = Field(description="Specific reason for sufficiency or refinement")
    broadened_condition: str = Field(description="Broadened or refined medical condition query")
    fallback_medications: List[str] = Field(
        default_factory=list,
        description="Refined or fallback drug names if any drug was UNRESOLVED or NO_MATCH",
    )

class AgentState(TypedDict):
    run_id: str
    raw_notes: str
    trial_status: str
    fda_sample_limit: int
    demo_snapshot_fallback: bool
    fallback_mode_active: bool
    patient: Dict[str, Any]
    normalized_drugs: List[Dict[str, Any]]
    fda_records: List[Dict[str, Any]]
    polypharmacy: Dict[str, Any]
    trials: List[Dict[str, Any]]
    initial_snapshot: Dict[str, Any]
    critique: Dict[str, Any]
    retry_count: int
    grounding: Dict[str, Any]
    final_report: str
    signal_score: int
    confidence_label: str
    signal_breakdown: Dict[str, Any]
    api_warnings: List[str]
    trace_logs: List[str]