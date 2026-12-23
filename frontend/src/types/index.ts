export type WindowKey = 'scenario_a' | 'scenario_b';
export type TabKey = 'overview' | 'detect' | 'connect' | 'monitor' | 'feedback';
export type QuadrantType = 'priority_review' | 'review' | 'monitor' | 'routine';
export type CaseDecision =
  | 'pending'
  | 'under_investigation'
  | 'confirmed_suspicious'
  | 'likely_legitimate'
  | 'inconclusive';

export interface ShapContribution {
  feature: string;
  label: string;
  value: number;
  shap_impact: number;
  direction: 'increases_risk' | 'decreases_risk';
}

export interface TransactionAlertItem {
  transaction_id: string;
  timestamp: string;
  day_index: number;
  window_tag: string;
  sender_account_id: string;
  receiver_id: string;
  receiver_type: string;
  amount: number;
  tx_type: string;
  risk_score: number;
  rule_score: number;
  xgb_tx_score: number;
  network_change_score: number;
  drift_report_id: string | null;
  triggered_rules: string[];
  quadrant: QuadrantType;
  is_new_beneficiary: boolean;
  is_rapid_onward: boolean;
}

export interface TransactionDetail extends TransactionAlertItem {
  device_id: string | null;
  channel: string;
  sender_customer_id: string | null;
  sender_customer_name: string | null;
  receiver_name: string | null;
  feature_snapshot: Record<string, number | null>;
  shap_contributions: ShapContribution[];
  score_disclaimer: string;
  network_context_note: string;
}

export interface MatrixCellSummary {
  quadrant: QuadrantType;
  label: string;
  description: string;
  count: number;
  share_pct: number;
  sample_tx_ids: string[];
}

export interface AccountEvidenceItem {
  account_id: string;
  customer_name: string;
  subgroup: string | null;
  change_score: number;
  top_feature: string;
  evidence_summary: string;
  feature_deltas: Record<string, number>;
  tx_count_current: number;
  new_beneficiaries_count: number;
  rapid_onward_count: number;
}

export interface DriftReport {
  report_id: string;
  window_key: string;
  title: string;
  rank: number;
  classification: string;
  status: string;
  summary: string;
  interpretation: string;
  attribution_share: number;
  concentration_lift: number;
  mean_change_score: number;
  accounts_count: number;
  relevant_transactions_count: number;
  new_beneficiaries_count: number;
  subgroups_count: number;
  first_event_at: string | null;
  last_event_at: string | null;
  account_ids: string[];
  new_beneficiary_ids: string[];
  transaction_ids: string[];
  account_evidence: AccountEvidenceItem[];
  feature_contributions: Record<string, number>;
  evidence_bullets: string[];
}

export interface FeatureDriftMetric {
  feature: string;
  label: string;
  signal_type: string;
  reference_mean: number;
  current_mean: number;
  reference_median: number;
  current_median: number;
  pct_change: number;
  psi: number;
  ks_stat: number;
  ks_pvalue: number;
  severity: 'stable' | 'moderate' | 'high';
  histogram_bins: number[];
  reference_density: number[];
  current_density: number[];
  limitation_note: string;
}

export interface MonitorCompareResponse {
  reference_window: { key: string; label: string; transaction_count: number };
  current_window: { key: string; label: string; description: string; transaction_count: number };
  regime_classification: 'CONCENTRATED_NETWORK_CHANGE' | 'BROAD_BEHAVIOURAL_CHANGE' | 'STABLE';
  regime_label: string;
  regime_explanation: string;
  global_metrics: FeatureDriftMetric[];
  top_attributed_share: number;
  diffusion_fraction: number;
  elevated_accounts_count: number;
  total_active_accounts: number;
  performance_comparison: {
    reference_precision: number;
    reference_recall: number;
    current_mature_precision: number | null;
    current_mature_recall: number | null;
    current_mature_count: number;
    current_pending_count: number;
    note: string;
  };
  account_change_distribution: Array<{
    account_id: string;
    change_score: number;
    is_elevated: boolean;
    in_report: string | null;
    new_beneficiary_delta: number;
    rapid_onward_delta: number;
    amount_delta: number;
  }>;
  reports: DriftReport[];
  disclaimer: string;
}

export interface OverviewResponse {
  window_key: string;
  window_label: string;
  window_description: string;
  total_transactions: number;
  total_accounts: number;
  flagged_transactions: number;
  active_change_reports: number;
  priority_review_count: number;
  open_cases_count: number;
  matured_cases_count: number;
  drift_regime: string;
  drift_regime_label: string;
  mean_amount_reference: number;
  mean_amount_current: number;
  thresholds: { tx_risk_threshold: number; network_change_threshold: number };
  prioritisation_matrix: MatrixCellSummary[];
  top_priority_transactions: TransactionAlertItem[];
  top_change_report: DriftReport | null;
  scenario_comparison_summary: {
    scenario_a: {
      label: string;
      mean_amount_change: string;
      amount_psi: number;
      regime: string;
      escalated_reports: number;
    };
    scenario_b: {
      label: string;
      mean_amount_change: string;
      amount_psi: number;
      regime: string;
      escalated_reports: number;
    };
  };
  governance_notice: string;
}

export interface GraphNode {
  id: string;
  label: string;
  node_type: 'customer' | 'account' | 'beneficiary' | 'device' | 'merchant';
  risk_score: number;
  change_score: number;
  is_focus: boolean;
  is_new_in_window: boolean;
  subgroup: string | null;
  metadata: Record<string, unknown>;
}

export interface GraphEdge {
  id: string;
  source: string;
  target: string;
  relation_type: string;
  evidence_type: 'direct_observed' | 'inferred_association';
  label: string;
  amount: number | null;
  timestamp: string | null;
  tx_id: string | null;
  risk_score: number;
  is_rapid_onward: boolean;
  is_new_beneficiary: boolean;
  uncertainty_note: string | null;
}

export interface TimelineEvent {
  event_id: string;
  timestamp: string;
  day_index: number;
  tx_id: string;
  sender_account_id: string;
  receiver_id: string;
  receiver_type: string;
  amount: number;
  tx_type: string;
  risk_score: number;
  is_rapid_onward: boolean;
  is_new_beneficiary: boolean;
  chain_delta_minutes: number | null;
  note: string;
  source_record: string;
}

export interface SubgraphResponse {
  query_type: string;
  query_id: string;
  hops: number;
  window_key: string;
  nodes: GraphNode[];
  edges: GraphEdge[];
  timeline: TimelineEvent[];
  stats: {
    node_count: number;
    edge_count: number;
    direct_observed_edges: number;
    inferred_association_edges: number;
    transaction_events: number;
    rapid_onward_events: number;
    new_beneficiary_events: number;
    total_volume_inr: number;
    weakly_connected_components: number;
  };
  uncertainty_banner: string;
}

export interface CaseFeedback {
  case_id: string;
  created_at: string;
  updated_at: string;
  reviewer: string;
  decision: CaseDecision;
  drift_report_id: string | null;
  related_transaction_ids: string[];
  related_entity_ids: string[];
  evidence_references: string[];
  notes: string;
  label_available_at: string | null;
  is_label_matured: boolean;
  prioritisation_quadrant: string;
}

export interface EvaluationResponse {
  delayed_label_evaluation: {
    oracle_precision: number;
    oracle_recall: number;
    takeaway: string;
    curve: Array<{
      review_lag_days: number;
      matured_fraction: number;
      pending_count: number;
      naive_precision: number;
      naive_recall: number;
      maturity_aware_precision: number;
      maturity_aware_recall: number;
      oracle_precision: number;
      oracle_recall: number;
      precision_distortion: number;
      recall_distortion: number;
    }>;
  };
  champion_challenger: Array<{
    model_id: string;
    display_name: string;
    role: string;
    threshold: number;
    precision: number;
    recall: number;
    f1: number;
    flagged_count: number;
    approval_status: string;
    approved_by: string | null;
    approval_notes: string;
  }>;
  governance_note: string;
}

export interface ExperimentResults {
  generated_at: string;
  dataset_summary: {
    total_transactions: number;
    total_accounts: number;
    total_customers: number;
    suspicious_transactions: number;
    class_imbalance_pct: number;
  };
  experiment_1_detection: {
    split: Record<string, string | number>;
    shap_backend: string;
    test_results: Record<
      string,
      {
        threshold: number;
        precision: number;
        recall: number;
        f1: number;
        pr_auc: number;
        precision_at_50: number;
        precision_at_100: number;
        confusion_matrix: { tn: number; fp: number; fn: number; tp: number };
      }
    >;
  };
  experiment_2_drift_attribution: {
    ground_truth_groups_scenario_b: string[];
    ground_truth_accounts_scenario_b: number;
    ground_truth_transactions_scenario_b: number;
    methods: Array<{
      name: string;
      affected_group_precision: number;
      affected_group_recall: number;
      entity_recovery_f1: number;
      evidence_precision: number;
      false_attribution_rate: number;
      detection_delay_days: number | null;
      note: string;
    }>;
  };
  experiment_3_investigation_usefulness: {
    scenario: string;
    total_ground_truth_entities: number;
    total_ground_truth_transactions: number;
    comparison: Array<{
      view: string;
      relevant_entities_retrieved: number;
      entity_coverage_pct: number;
      irrelevant_connections: number;
      chronological_completeness_pct: number;
      manual_hops_to_full_group: number;
      est_reconstruction_summary: string;
    }>;
  };
  experiment_4_delayed_feedback: EvaluationResponse['delayed_label_evaluation'];
}

export interface TrainingManifest {
  model_version: string;
  trained_at: string;
  total_training_seconds: number;
  dataset_source: string;
  split: Record<string, string | number>;
  best_config: {
    params: Record<string, number>;
    best_iteration: number;
    train_seconds: number;
    val_pr_auc: number;
    val_best_f1: number;
    val_best_threshold: number;
    calibrated_val_threshold: number;
    hybrid_alpha_ml: number;
    hybrid_val_threshold: number;
  };
  learning_curves: Record<
    string,
    Array<{ round: number; train_aucpr: number; val_aucpr: number }>
  >;
  test_metrics: Record<
    string,
    {
      threshold: number;
      precision: number;
      recall: number;
      f1: number;
      pr_auc: number;
      roc_auc: number;
      precision_at_50: number;
      precision_at_100: number;
      brier: number;
      ece: number;
      confusion_matrix: { tn: number; fp: number; fn: number; tp: number };
    }
  >;
  per_typology_recall: Array<Record<string, string | number>>;
  feature_importances: Array<{
    feature: string;
    label: string;
    gain: number;
    mean_abs_shap: number;
  }>;
}

export interface AblationBundle {
  generated_at: string;
  total_runtime_seconds: number;
  dataset_source: string;
  seeds: number[];
  detect_ablations: {
    progressive_feature_groups: Array<{
      step: string;
      name: string;
      feature_count: number;
      pr_auc_mean: number;
      pr_auc_std: number;
      roc_auc_mean: number;
      precision_mean: number;
      recall_mean: number;
      f1_mean: number;
      f1_std: number;
      precision_at_100_mean: number;
      fp_mean: number;
    }>;
    leave_one_group_out: Array<{
      dropped_group: string;
      remaining_feature_count: number;
      pr_auc_mean: number;
      delta_pr_auc: number;
      f1_mean: number;
      delta_f1: number;
      fp_mean: number;
      delta_fp: number;
    }>;
    model_architectures: Array<{
      model: string;
      threshold: number;
      pr_auc: number;
      roc_auc: number;
      precision: number;
      recall: number;
      f1: number;
      precision_at_100: number;
      brier: number;
      ece: number;
      confusion_matrix: { tn: number; fp: number; fn: number; tp: number };
    }>;
    per_typology_recall: Array<{
      typology: string;
      count: number;
      rule_recall: number;
      xgb_tx_base_recall: number;
      xgb_full_graph_recall: number;
    }>;
  };
  monitor_ablations: {
    ground_truth_groups_count: number;
    ground_truth_accounts_count: number;
    component_ablations: Array<{
      id: string;
      config: string;
      groups_flagged: number;
      group_precision: number;
      group_recall: number;
      group_f1: number;
      entity_precision: number;
      entity_recall: number;
      entity_f1: number;
      evidence_precision: number;
      scenario_a_false_escalations: number;
      scenario_a_far: number;
    }>;
    feature_drop_ablations: Array<{
      dropped_feature: string;
      groups_flagged: number;
      group_precision: number;
      group_recall: number;
      group_f1: number;
      entity_f1: number;
      evidence_precision: number;
      scenario_a_far: number;
    }>;
    threshold_sensitivity_sweep: Array<{
      tau_d: number;
      groups_flagged: number;
      group_precision: number;
      group_recall: number;
      group_f1: number;
      entity_recall: number;
      evidence_precision: number;
      scenario_a_false_escalations: number;
      scenario_a_far: number;
    }>;
  };
}

export interface AblationsApiResponse {
  training_manifest: TrainingManifest | null;
  ablations: AblationBundle | null;
}
