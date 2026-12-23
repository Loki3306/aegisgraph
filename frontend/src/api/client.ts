import type {
  AblationsApiResponse,
  CaseDecision,
  CaseFeedback,
  EvaluationResponse,
  ExperimentResults,
  MonitorCompareResponse,
  OverviewResponse,
  QuadrantType,
  SubgraphResponse,
  TransactionAlertItem,
  TransactionDetail,
  WindowKey,
} from '../types';

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
    ...init,
  });
  if (!res.ok) {
    const text = await res.text().catch(() => '');
    throw new Error(`API ${res.status}: ${text || res.statusText}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getOverview: (windowKey: WindowKey) =>
    fetchJson<OverviewResponse>(`/api/overview?window=${windowKey}`),

  getTransactions: (params: {
    window: WindowKey;
    quadrant?: QuadrantType | '';
    min_risk?: number;
    search?: string;
    limit?: number;
  }) => {
    const q = new URLSearchParams({ window: params.window, limit: String(params.limit ?? 120) });
    if (params.quadrant) q.set('quadrant', params.quadrant);
    if (params.min_risk && params.min_risk > 0) q.set('min_risk', String(params.min_risk));
    if (params.search) q.set('search', params.search);
    return fetchJson<{
      window_key: string;
      total_matched: number;
      shap_backend: string;
      score_disclaimer: string;
      items: TransactionAlertItem[];
    }>(`/api/detect/transactions?${q.toString()}`);
  },

  getTransactionDetail: (txId: string) =>
    fetchJson<TransactionDetail>(`/api/detect/transactions/${encodeURIComponent(txId)}`),

  getSubgraph: (params: {
    tx_id?: string;
    account_id?: string;
    report_id?: string;
    hops?: number;
    window?: WindowKey;
  }) => {
    const q = new URLSearchParams();
    if (params.tx_id) q.set('tx_id', params.tx_id);
    if (params.account_id) q.set('account_id', params.account_id);
    if (params.report_id) q.set('report_id', params.report_id);
    if (params.hops) q.set('hops', String(params.hops));
    if (params.window) q.set('window', params.window);
    return fetchJson<SubgraphResponse>(`/api/connect/subgraph?${q.toString()}`);
  },

  getMonitorCompare: (windowKey: WindowKey) =>
    fetchJson<MonitorCompareResponse>(`/api/monitor/compare?window=${windowKey}`),

  listCases: () => fetchJson<CaseFeedback[]>('/api/feedback/cases'),

  createCase: (payload: {
    reviewer: string;
    decision: CaseDecision;
    drift_report_id?: string | null;
    related_transaction_ids: string[];
    related_entity_ids: string[];
    evidence_references: string[];
    notes: string;
    prioritisation_quadrant?: QuadrantType;
  }) =>
    fetchJson<CaseFeedback>('/api/feedback/cases', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  updateCase: (caseId: string, payload: { decision?: CaseDecision; notes?: string; reviewer?: string }) =>
    fetchJson<CaseFeedback>(`/api/feedback/cases/${encodeURIComponent(caseId)}`, {
      method: 'PATCH',
      body: JSON.stringify(payload),
    }),

  getEvaluation: () => fetchJson<EvaluationResponse>('/api/feedback/evaluation'),

  updateModelApproval: (
    modelId: string,
    payload: {
      approval_status: 'proposed_awaiting_review' | 'approved_shadow_trial' | 'rejected';
      approved_by: string;
      approval_notes: string;
    }
  ) =>
    fetchJson(`/api/feedback/models/${encodeURIComponent(modelId)}/approval`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getExperiments: () => fetchJson<ExperimentResults>('/api/experiments/results'),

  getAblations: () => fetchJson<AblationsApiResponse>('/api/experiments/ablations'),
};
