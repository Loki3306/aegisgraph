"""Pydantic v2 schemas for AegisGraph API contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

CaseDecision = Literal[
    "pending",
    "under_investigation",
    "confirmed_suspicious",
    "likely_legitimate",
    "inconclusive",
]

QuadrantType = Literal["priority_review", "review", "monitor", "routine"]


class ShapContribution(BaseModel):
    feature: str
    label: str
    value: float
    shap_impact: float
    direction: Literal["increases_risk", "decreases_risk"]


class TransactionAlertItem(BaseModel):
    transaction_id: str
    timestamp: datetime
    day_index: int
    window_tag: str
    sender_account_id: str
    receiver_id: str
    receiver_type: str
    amount: float
    tx_type: str
    risk_score: float
    rule_score: float
    xgb_tx_score: float
    network_change_score: float
    drift_report_id: str | None = None
    triggered_rules: list[str]
    quadrant: QuadrantType
    is_new_beneficiary: bool = False
    is_rapid_onward: bool = False


class TransactionDetailResponse(TransactionAlertItem):
    device_id: str | None = None
    channel: str
    sender_customer_id: str | None = None
    sender_customer_name: str | None = None
    receiver_name: str | None = None
    feature_snapshot: dict[str, Any]
    shap_contributions: list[ShapContribution]
    score_disclaimer: str
    network_context_note: str


class MatrixCellSummary(BaseModel):
    quadrant: QuadrantType
    label: str
    description: str
    count: int
    share_pct: float
    sample_tx_ids: list[str]


class OverviewResponse(BaseModel):
    window_key: str
    window_label: str
    window_description: str
    total_transactions: int
    total_accounts: int
    flagged_transactions: int
    active_change_reports: int
    priority_review_count: int
    open_cases_count: int
    matured_cases_count: int
    drift_regime: str
    drift_regime_label: str
    mean_amount_reference: float
    mean_amount_current: float
    thresholds: dict[str, float]
    prioritisation_matrix: list[MatrixCellSummary]
    top_priority_transactions: list[TransactionAlertItem]
    top_change_report: dict[str, Any] | None = None
    scenario_comparison_summary: dict[str, Any]
    governance_notice: str


class GraphNode(BaseModel):
    id: str
    label: str
    node_type: Literal["customer", "account", "beneficiary", "device", "merchant"]
    risk_score: float = 0.0
    change_score: float = 0.0
    is_focus: bool = False
    is_new_in_window: bool = False
    subgroup: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class GraphEdge(BaseModel):
    id: str
    source: str
    target: str
    relation_type: str
    evidence_type: Literal["direct_observed", "inferred_association"]
    label: str
    amount: float | None = None
    timestamp: str | None = None
    tx_id: str | None = None
    risk_score: float = 0.0
    is_rapid_onward: bool = False
    is_new_beneficiary: bool = False
    uncertainty_note: str | None = None


class TimelineEvent(BaseModel):
    event_id: str
    timestamp: datetime
    day_index: int
    tx_id: str
    sender_account_id: str
    receiver_id: str
    receiver_type: str
    amount: float
    tx_type: str
    risk_score: float
    is_rapid_onward: bool
    is_new_beneficiary: bool
    chain_delta_minutes: float | None = None
    note: str
    source_record: str


class SubgraphResponse(BaseModel):
    query_type: str
    query_id: str
    hops: int
    window_key: str
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    timeline: list[TimelineEvent]
    stats: dict[str, Any]
    uncertainty_banner: str


class FeatureDriftMetric(BaseModel):
    feature: str
    label: str
    signal_type: Literal["data_drift_signal", "alert_rate_signal", "performance_change_mature_only"]
    reference_mean: float
    current_mean: float
    reference_median: float
    current_median: float
    pct_change: float
    psi: float
    ks_stat: float
    ks_pvalue: float
    severity: Literal["stable", "moderate", "high"]
    histogram_bins: list[float]
    reference_density: list[float]
    current_density: list[float]
    limitation_note: str


class AccountEvidenceItem(BaseModel):
    account_id: str
    customer_name: str
    subgroup: str | None
    change_score: float
    top_feature: str
    evidence_summary: str
    feature_deltas: dict[str, float]
    tx_count_current: int
    new_beneficiaries_count: int
    rapid_onward_count: int


class DriftReportResponse(BaseModel):
    report_id: str
    window_key: str
    title: str
    rank: int
    classification: str
    status: str
    summary: str
    interpretation: str
    attribution_share: float
    concentration_lift: float
    mean_change_score: float
    accounts_count: int
    relevant_transactions_count: int
    new_beneficiaries_count: int
    subgroups_count: int
    first_event_at: str | None = None
    last_event_at: str | None = None
    account_ids: list[str]
    new_beneficiary_ids: list[str]
    transaction_ids: list[str]
    account_evidence: list[AccountEvidenceItem]
    feature_contributions: dict[str, float]
    evidence_bullets: list[str]


class MonitorCompareResponse(BaseModel):
    reference_window: dict[str, Any]
    current_window: dict[str, Any]
    regime_classification: Literal["CONCENTRATED_NETWORK_CHANGE", "BROAD_BEHAVIOURAL_CHANGE", "STABLE"]
    regime_label: str
    regime_explanation: str
    global_metrics: list[FeatureDriftMetric]
    top_attributed_share: float
    diffusion_fraction: float
    elevated_accounts_count: int
    total_active_accounts: int
    performance_comparison: dict[str, Any]
    account_change_distribution: list[dict[str, Any]]
    reports: list[DriftReportResponse]
    disclaimer: str


class CaseFeedbackCreate(BaseModel):
    reviewer: str = "Senior Investigator"
    decision: CaseDecision = "under_investigation"
    drift_report_id: str | None = None
    related_transaction_ids: list[str] = Field(default_factory=list)
    related_entity_ids: list[str] = Field(default_factory=list)
    evidence_references: list[str] = Field(default_factory=list)
    notes: str = ""
    prioritisation_quadrant: QuadrantType = "priority_review"


class CaseFeedbackUpdate(BaseModel):
    reviewer: str | None = None
    decision: CaseDecision | None = None
    notes: str | None = None
    evidence_references: list[str] | None = None
    label_matured: bool | None = None


class CaseFeedbackResponse(BaseModel):
    case_id: str
    created_at: datetime
    updated_at: datetime
    reviewer: str
    decision: CaseDecision
    drift_report_id: str | None
    related_transaction_ids: list[str]
    related_entity_ids: list[str]
    evidence_references: list[str]
    notes: str
    label_available_at: datetime | None
    is_label_matured: bool
    prioritisation_quadrant: str


class ModelApprovalUpdate(BaseModel):
    approval_status: Literal["proposed_awaiting_review", "approved_shadow_trial", "rejected"]
    approved_by: str = "Model Risk Committee"
    approval_notes: str = ""
