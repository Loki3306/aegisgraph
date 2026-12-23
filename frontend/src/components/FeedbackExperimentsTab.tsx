import React, { useEffect, useState } from 'react';
import { CheckCircle2, ClipboardCheck, FlaskConical, ShieldCheck } from 'lucide-react';
import { api } from '../api/client';
import type {
  AblationsApiResponse,
  CaseDecision,
  CaseFeedback,
  EvaluationResponse,
  ExperimentResults,
} from '../types';
import { PlotlyChart } from './PlotlyChart';

export interface PrefillCaseDraft {
  drift_report_id?: string | null;
  related_transaction_ids: string[];
  related_entity_ids: string[];
  evidence_references: string[];
  notes: string;
  prioritisation_quadrant: 'priority_review' | 'review' | 'monitor' | 'routine';
}

interface FeedbackExperimentsTabProps {
  draftCase: PrefillCaseDraft | null;
  onClearDraft: () => void;
  onCasesChanged: () => void;
}

const DECISION_OPTIONS: Array<{ value: CaseDecision; label: string; style: string }> = [
  { value: 'pending', label: 'Pending', style: 'bg-slate-100 text-slate-700' },
  { value: 'under_investigation', label: 'Under Investigation', style: 'bg-amber-100 text-amber-800' },
  { value: 'confirmed_suspicious', label: 'Confirmed Suspicious', style: 'bg-red-100 text-red-800' },
  { value: 'likely_legitimate', label: 'Likely Legitimate', style: 'bg-emerald-100 text-emerald-800' },
  { value: 'inconclusive', label: 'Inconclusive', style: 'bg-indigo-100 text-indigo-800' },
];

export const FeedbackExperimentsTab: React.FC<FeedbackExperimentsTabProps> = ({
  draftCase,
  onClearDraft,
  onCasesChanged,
}) => {
  const [cases, setCases] = useState<CaseFeedback[]>([]);
  const [evaluation, setEvaluation] = useState<EvaluationResponse | null>(null);
  const [experiments, setExperiments] = useState<ExperimentResults | null>(null);
  const [ablationData, setAblationData] = useState<AblationsApiResponse | null>(null);

  const [reviewer, setReviewer] = useState('Senior Investigator');
  const [decision, setDecision] = useState<CaseDecision>('under_investigation');
  const [reportId, setReportId] = useState('');
  const [txIds, setTxIds] = useState('');
  const [entityIds, setEntityIds] = useState('');
  const [notes, setNotes] = useState('');
  const [saving, setSaving] = useState(false);
  const [toast, setToast] = useState<string | null>(null);

  const loadAll = async () => {
    const [c, ev, ex, ab] = await Promise.all([
      api.listCases(),
      api.getEvaluation(),
      api.getExperiments(),
      api.getAblations().catch(() => null),
    ]);
    setCases(c);
    setEvaluation(ev);
    setExperiments(ex);
    setAblationData(ab);
  };

  useEffect(() => {
    void loadAll();
  }, []);

  useEffect(() => {
    if (!draftCase) return;
    setReportId(draftCase.drift_report_id || '');
    setTxIds(draftCase.related_transaction_ids.join(', '));
    setEntityIds(draftCase.related_entity_ids.join(', '));
    setNotes(draftCase.notes);
    setDecision('under_investigation');
  }, [draftCase]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    try {
      const created = await api.createCase({
        reviewer,
        decision,
        drift_report_id: reportId.trim() || null,
        related_transaction_ids: txIds.split(',').map((s) => s.trim()).filter(Boolean),
        related_entity_ids: entityIds.split(',').map((s) => s.trim()).filter(Boolean),
        evidence_references: draftCase?.evidence_references || ['Manual investigator review'],
        notes,
        prioritisation_quadrant: draftCase?.prioritisation_quadrant || 'priority_review',
      });
      setToast(`Recorded ${created.case_id} (${created.decision.replace('_', ' ')}). Retained for delayed-label evaluation.`);
      setNotes('');
      onClearDraft();
      await loadAll();
      onCasesChanged();
    } finally {
      setSaving(false);
    }
  };

  const handleQuickDecision = async (caseId: string, newDec: CaseDecision) => {
    await api.updateCase(caseId, { decision: newDec });
    setToast(`Updated ${caseId} → ${newDec.replace('_', ' ')}.`);
    await loadAll();
    onCasesChanged();
  };

  const handleApproveShadow = async (modelId: string, status: 'approved_shadow_trial' | 'proposed_awaiting_review') => {
    await api.updateModelApproval(modelId, {
      approval_status: status,
      approved_by: 'Model Risk Committee',
      approval_notes:
        status === 'approved_shadow_trial'
          ? 'Human reviewer approved offline/shadow comparison trial (no automatic live cutover).'
          : 'Returned to proposed awaiting review state.',
    });
    setToast(`Updated governance status for ${modelId}.`);
    await loadAll();
  };

  return (
    <div className="space-y-6">
      {toast && (
        <div className="rounded-lg bg-emerald-50 border border-emerald-200 px-4 py-2.5 flex items-center justify-between text-xs text-emerald-900">
          <span className="flex items-center gap-2">
            <CheckCircle2 className="h-4 w-4 text-emerald-700" />
            {toast}
          </span>
          <button type="button" onClick={() => setToast(null)} className="text-emerald-700 font-semibold">
            Dismiss
          </button>
        </div>
      )}

      {/* Case Outcome Capture + Persisted Table */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
        <form onSubmit={handleSubmit} className="card p-5 xl:col-span-4 space-y-3">
          <h2 className="text-sm font-semibold text-slate-900 flex items-center gap-2">
            <ClipboardCheck className="h-4 w-4 text-blue-700" />
            Record Investigator Outcome
          </h2>
          <p className="text-[11px] text-slate-500">
            Outcomes are persisted with timestamps for later maturity-aware evaluation. Unverified feedback never
            triggers automatic retraining.
          </p>

          <div>
            <label className="text-[11px] font-medium text-slate-600">Reviewer</label>
            <input
              value={reviewer}
              onChange={(e) => setReviewer(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-1.5 text-xs"
              required
            />
          </div>

          <div>
            <label className="text-[11px] font-medium text-slate-600">Outcome Status</label>
            <select
              value={decision}
              onChange={(e) => setDecision(e.target.value as CaseDecision)}
              className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-1.5 text-xs bg-white"
            >
              {DECISION_OPTIONS.map((o) => (
                <option key={o.value} value={o.value}>
                  {o.label}
                </option>
              ))}
            </select>
          </div>

          <div className="grid grid-cols-2 gap-2">
            <div>
              <label className="text-[11px] font-medium text-slate-600">Drift Report ID</label>
              <input
                value={reportId}
                onChange={(e) => setReportId(e.target.value)}
                placeholder="RPT-024"
                className="mt-1 w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs font-mono"
              />
            </div>
            <div>
              <label className="text-[11px] font-medium text-slate-600">Transaction IDs</label>
              <input
                value={txIds}
                onChange={(e) => setTxIds(e.target.value)}
                placeholder="TX-10412, TX-10413"
                className="mt-1 w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs font-mono"
              />
            </div>
          </div>

          <div>
            <label className="text-[11px] font-medium text-slate-600">Related Entity IDs</label>
            <input
              value={entityIds}
              onChange={(e) => setEntityIds(e.target.value)}
              placeholder="ACC-024-A1, ACC-024-B1"
              className="mt-1 w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs font-mono"
            />
          </div>

          <div>
            <label className="text-[11px] font-medium text-slate-600">Evidence Notes</label>
            <textarea
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
              rows={3}
              placeholder="Summarize evidence reviewed and rationale..."
              className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-1.5 text-xs"
            />
          </div>

          <button
            type="submit"
            disabled={saving}
            className="w-full rounded-lg bg-aegis-navy text-white py-2 text-xs font-semibold hover:bg-slate-800 disabled:opacity-60"
          >
            {saving ? 'Saving outcome…' : 'Save Outcome to Audit Log'}
          </button>
        </form>

        <div className="card overflow-hidden xl:col-span-8">
          <div className="px-5 py-3.5 border-b border-slate-200 flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-900">Retained Case Review Queue ({cases.length})</h2>
            <span className="text-[11px] text-slate-500">5 statuses • Matured labels tracked separately</span>
          </div>
          <div className="overflow-x-auto max-h-[430px] overflow-y-auto">
            <table className="w-full text-xs text-left">
              <thead className="bg-slate-50 text-slate-500 border-b border-slate-200 sticky top-0">
                <tr>
                  <th className="py-2.5 px-3 font-medium">Case ID</th>
                  <th className="py-2.5 px-3 font-medium">Linked</th>
                  <th className="py-2.5 px-3 font-medium">Reviewer / Notes</th>
                  <th className="py-2.5 px-3 font-medium">Label Maturity</th>
                  <th className="py-2.5 px-3 font-medium">Decision</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {cases.map((c) => {
                  const badge = DECISION_OPTIONS.find((o) => o.value === c.decision)?.style || 'bg-slate-100';
                  return (
                    <tr key={c.case_id} className="hover:bg-slate-50">
                      <td className="py-2.5 px-3 font-mono font-semibold text-slate-900 whitespace-nowrap">
                        {c.case_id}
                        <div className="text-[10px] font-sans text-slate-400">
                          {new Date(c.updated_at).toLocaleDateString()}
                        </div>
                      </td>
                      <td className="py-2.5 px-3 text-[11px] font-mono">
                        {c.drift_report_id && <div className="text-red-700 font-semibold">{c.drift_report_id}</div>}
                        <div className="text-slate-500">
                          {c.related_entity_ids.length} entities • {c.related_transaction_ids.length} txs
                        </div>
                      </td>
                      <td className="py-2.5 px-3 max-w-xs">
                        <div className="font-medium text-slate-800">{c.reviewer}</div>
                        <div className="text-[11px] text-slate-500 truncate">{c.notes}</div>
                      </td>
                      <td className="py-2.5 px-3 whitespace-nowrap">
                        {c.is_label_matured ? (
                          <span className="rounded-full bg-emerald-50 border border-emerald-200 text-emerald-800 px-2 py-0.5 text-[10px] font-medium">
                            Matured
                          </span>
                        ) : (
                          <span className="rounded-full bg-amber-50 border border-amber-200 text-amber-800 px-2 py-0.5 text-[10px] font-medium">
                            Pending label
                          </span>
                        )}
                      </td>
                      <td className="py-2.5 px-3">
                        <select
                          value={c.decision}
                          onChange={(e) => void handleQuickDecision(c.case_id, e.target.value as CaseDecision)}
                          className={`rounded-md px-2 py-1 text-[10px] font-semibold border border-transparent cursor-pointer ${badge}`}
                        >
                          {DECISION_OPTIONS.map((o) => (
                            <option key={o.value} value={o.value}>
                              {o.label}
                            </option>
                          ))}
                        </select>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Delayed-Label Maturity Chart + Champion-Challenger */}
      {evaluation && (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
          <div className="card p-5 xl:col-span-6 space-y-2">
            <h3 className="text-sm font-semibold text-slate-900">
              Experiment 4: Delayed-Label Distortion (Naive vs Maturity-Aware Precision)
            </h3>
            <p className="text-xs text-slate-500">{evaluation.delayed_label_evaluation.takeaway}</p>
            <PlotlyChart
              height={265}
              data={[
                {
                  type: 'scatter',
                  mode: 'lines+markers',
                  name: 'Naive (pending = negative)',
                  x: evaluation.delayed_label_evaluation.curve.map((c) => c.review_lag_days),
                  y: evaluation.delayed_label_evaluation.curve.map((c) => c.naive_precision),
                  line: { color: '#DC2626', width: 2.5 },
                },
                {
                  type: 'scatter',
                  mode: 'lines+markers',
                  name: 'Maturity-Aware (AegisGraph)',
                  x: evaluation.delayed_label_evaluation.curve.map((c) => c.review_lag_days),
                  y: evaluation.delayed_label_evaluation.curve.map((c) => c.maturity_aware_precision),
                  line: { color: '#0F766E', width: 2.5 },
                },
                {
                  type: 'scatter',
                  mode: 'lines',
                  name: 'Oracle eventual precision',
                  x: evaluation.delayed_label_evaluation.curve.map((c) => c.review_lag_days),
                  y: evaluation.delayed_label_evaluation.curve.map((c) => c.oracle_precision),
                  line: { color: '#1E40AF', width: 1.5, dash: 'dash' },
                },
              ]}
              layout={{
                margin: { t: 14, r: 16, b: 40, l: 48 },
                xaxis: { title: 'Review lag cutoff (days)' },
                yaxis: { title: 'Reported Precision', range: [0, 1.05] },
                legend: { orientation: 'h', y: 1.15 },
              }}
            />
          </div>

          <div className="card p-5 xl:col-span-6 space-y-3">
            <div>
              <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-2">
                <ShieldCheck className="h-4 w-4 text-emerald-700" />
                Champion–Challenger Validation (Human Sign-Off Required)
              </h3>
              <p className="text-xs text-slate-500 mt-0.5">{evaluation.governance_note}</p>
            </div>
            <div className="space-y-2.5">
              {evaluation.champion_challenger.map((m) => (
                <div key={m.model_id} className="rounded-lg border border-slate-200 p-3 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
                  <div>
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-xs font-semibold text-slate-900">{m.display_name}</span>
                      <span className="rounded bg-slate-100 text-slate-600 px-1.5 py-0.5 text-[10px] uppercase font-mono">
                        {m.role}
                      </span>
                    </div>
                    <div className="text-[11px] text-slate-600 mt-1 tabular-nums">
                      P=<strong>{m.precision.toFixed(3)}</strong> • R=<strong>{m.recall.toFixed(3)}</strong> • F1=
                      <strong>{m.f1.toFixed(3)}</strong> • thr={m.threshold.toFixed(2)} ({m.flagged_count} flags)
                    </div>
                    <div className="text-[10px] text-slate-500 mt-0.5">{m.approval_notes}</div>
                  </div>
                  <div className="flex flex-col items-end gap-1.5 shrink-0">
                    <span
                      className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                        m.approval_status === 'approved_shadow_trial'
                          ? 'bg-emerald-100 text-emerald-800'
                          : 'bg-amber-100 text-amber-800'
                      }`}
                    >
                      {m.approval_status.replace(/_/g, ' ')}
                    </span>
                    {m.role === 'challenger' && (
                      <button
                        type="button"
                        onClick={() =>
                          void handleApproveShadow(
                            m.model_id,
                            m.approval_status === 'approved_shadow_trial'
                              ? 'proposed_awaiting_review'
                              : 'approved_shadow_trial'
                          )
                        }
                        className="text-[11px] font-medium text-blue-700 hover:underline"
                      >
                        {m.approval_status === 'approved_shadow_trial'
                          ? 'Revert to review'
                          : 'Approve for shadow trial'}
                      </button>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Experiments 1-3 Reproducible Scorecard */}
      {experiments && (
        <div className="card p-5 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-bold text-slate-900 flex items-center gap-2">
                <FlaskConical className="h-4.5 w-4.5 text-indigo-700" />
                Reproducible Evaluation Scorecard (Experiments 1–3)
              </h2>
              <p className="text-xs text-slate-500">
                Computed live on deterministic synthetic AMLSim-compatible benchmark ({experiments.dataset_summary.total_transactions.toLocaleString()} txs,{' '}
                {experiments.dataset_summary.class_imbalance_pct}% positive rate).
              </p>
            </div>
          </div>

          {/* Exp 2 Primary Research Experiment */}
          <div>
            <h3 className="text-xs font-bold uppercase tracking-wider text-red-700 mb-2">
              Experiment 2 — Graph-Aware Drift Attribution (Primary Research Experiment)
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left border border-slate-200 rounded-lg overflow-hidden">
                <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                  <tr>
                    <th className="py-2 px-3 font-medium">Method</th>
                    <th className="py-2 px-3 font-medium text-right">Group Prec.</th>
                    <th className="py-2 px-3 font-medium text-right">Group Recall</th>
                    <th className="py-2 px-3 font-medium text-right">Entity F1</th>
                    <th className="py-2 px-3 font-medium text-right">Evidence Prec.</th>
                    <th className="py-2 px-3 font-medium text-right">False Attr. Rate</th>
                    <th className="py-2 px-3 font-medium text-right">Delay (d)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {experiments.experiment_2_drift_attribution.methods.map((m, idx) => (
                    <tr key={m.name} className={idx === 2 ? 'bg-red-50/50 font-semibold' : ''}>
                      <td className="py-2.5 px-3">
                        <div className="text-slate-900">{m.name}</div>
                        <div className="text-[10px] font-normal text-slate-500">{m.note}</div>
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums">
                        {m.affected_group_precision.toFixed(3)}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums">
                        {m.affected_group_recall.toFixed(3)}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums">
                        {m.entity_recovery_f1.toFixed(3)}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums">
                        {m.evidence_precision.toFixed(3)}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums">
                        {m.false_attribution_rate.toFixed(3)}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums">
                        {m.detection_delay_days !== null ? m.detection_delay_days.toFixed(1) : '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            {/* Exp 1 */}
            <div>
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-600 mb-2">
                Experiment 1 — Chronological Transaction Detection
              </h3>
              <table className="w-full text-xs text-left border border-slate-200 rounded-lg overflow-hidden">
                <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                  <tr>
                    <th className="py-2 px-3 font-medium">Model</th>
                    <th className="py-2 px-3 font-medium text-right">PR-AUC</th>
                    <th className="py-2 px-3 font-medium text-right">P@50</th>
                    <th className="py-2 px-3 font-medium text-right">F1</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {Object.entries(experiments.experiment_1_detection.test_results).map(([k, m]) => (
                    <tr key={k} className={k === 'aegis_hybrid' ? 'bg-blue-50/50 font-semibold' : ''}>
                      <td className="py-2 px-3 font-mono">{k}</td>
                      <td className="py-2 px-3 text-right font-mono tabular-nums">{m.pr_auc.toFixed(4)}</td>
                      <td className="py-2 px-3 text-right font-mono tabular-nums">{m.precision_at_50.toFixed(4)}</td>
                      <td className="py-2 px-3 text-right font-mono tabular-nums">{m.f1.toFixed(4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {/* Exp 3 */}
            <div>
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-600 mb-2">
                Experiment 3 — Investigation Usefulness
              </h3>
              <table className="w-full text-xs text-left border border-slate-200 rounded-lg overflow-hidden">
                <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                  <tr>
                    <th className="py-2 px-3 font-medium">View</th>
                    <th className="py-2 px-3 font-medium text-right">Entities</th>
                    <th className="py-2 px-3 font-medium text-right">Timeline %</th>
                    <th className="py-2 px-3 font-medium text-right">Steps</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {experiments.experiment_3_investigation_usefulness.comparison.map((row, idx) => (
                    <tr key={row.view} className={idx === 1 ? 'bg-teal-50/50 font-semibold' : ''}>
                      <td className="py-2 px-3">{row.view}</td>
                      <td className="py-2 px-3 text-right font-mono tabular-nums">
                        {row.relevant_entities_retrieved}/
                        {experiments.experiment_3_investigation_usefulness.total_ground_truth_entities}
                      </td>
                      <td className="py-2 px-3 text-right font-mono tabular-nums">
                        {row.chronological_completeness_pct.toFixed(1)}%
                      </td>
                      <td className="py-2 px-3 text-right font-mono tabular-nums">
                        {row.manual_hops_to_full_group}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* Trained Models & Comprehensive Ablation Studies */}
      {ablationData && (ablationData.training_manifest || ablationData.ablations) && (
        <div className="card p-5 space-y-6">
          <div>
            <h2 className="text-base font-bold text-slate-900">
              Trained Model Artifacts &amp; Ablation Studies (DETECT + MONITOR)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Persisted early-stopped XGBoost + Platt calibrator artifacts tuned strictly on Validation (Sep 5), with
              multi-seed feature-group, architecture, component, and threshold-sensitivity ablations.
            </p>
          </div>

          {ablationData.training_manifest && (
            <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
              <div className="xl:col-span-6 space-y-3">
                <h3 className="text-xs font-bold uppercase tracking-wider text-blue-800">
                  Persisted Model Training Summary ({ablationData.training_manifest.model_version})
                </h3>
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs">
                  <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5">
                    <div className="text-[10px] text-slate-500">Best Iter</div>
                    <div className="font-mono font-bold text-sm">
                      {ablationData.training_manifest.best_config.best_iteration}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5">
                    <div className="text-[10px] text-slate-500">Val PR-AUC</div>
                    <div className="font-mono font-bold text-sm text-blue-800">
                      {ablationData.training_manifest.best_config.val_pr_auc.toFixed(4)}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5">
                    <div className="text-[10px] text-slate-500">Raw → Cal Brier</div>
                    <div className="font-mono font-bold text-[11px] mt-0.5">
                      {ablationData.training_manifest.test_metrics.xgb_full_graph?.brier.toFixed(4)} →{' '}
                      {ablationData.training_manifest.test_metrics.xgb_full_calibrated?.brier.toFixed(4)}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5">
                    <div className="text-[10px] text-slate-500">Raw → Cal ECE</div>
                    <div className="font-mono font-bold text-[11px] mt-0.5 text-emerald-700">
                      {ablationData.training_manifest.test_metrics.xgb_full_graph?.ece.toFixed(4)} →{' '}
                      {ablationData.training_manifest.test_metrics.xgb_full_calibrated?.ece.toFixed(4)}
                    </div>
                  </div>
                </div>
                <div className="text-[11px] text-slate-600 bg-slate-50 border border-slate-200 rounded-lg p-2.5 font-mono">
                  max_depth={ablationData.training_manifest.best_config.params.max_depth} • lr=
                  {ablationData.training_manifest.best_config.params.learning_rate} • reg_lambda=
                  {ablationData.training_manifest.best_config.params.reg_lambda} • val_thr=
                  {ablationData.training_manifest.best_config.val_best_threshold} • hyb_alpha=
                  {ablationData.training_manifest.best_config.hybrid_alpha_ml}
                </div>
              </div>

              <div className="xl:col-span-6">
                <h3 className="text-xs font-bold uppercase tracking-wider text-slate-600 mb-1">
                  Early-Stopped Learning Curve (Train vs Val PR-AUC)
                </h3>
                <PlotlyChart
                  height={210}
                  data={[
                    {
                      type: 'scatter',
                      mode: 'lines',
                      name: 'Train AUCPR',
                      x: (ablationData.training_manifest.learning_curves.xgb_full_graph || []).map((p) => p.round),
                      y: (ablationData.training_manifest.learning_curves.xgb_full_graph || []).map((p) => p.train_aucpr),
                      line: { color: '#1E40AF', width: 2 },
                    },
                    {
                      type: 'scatter',
                      mode: 'lines',
                      name: 'Val AUCPR (Sep 5)',
                      x: (ablationData.training_manifest.learning_curves.xgb_full_graph || []).map((p) => p.round),
                      y: (ablationData.training_manifest.learning_curves.xgb_full_graph || []).map((p) => p.val_aucpr),
                      line: { color: '#0F766E', width: 2.5 },
                    },
                  ]}
                  layout={{
                    margin: { t: 10, r: 16, b: 36, l: 48 },
                    xaxis: { title: 'Boosting round' },
                    yaxis: { title: 'PR-AUC' },
                    legend: { orientation: 'h', y: 1.16 },
                  }}
                />
              </div>
            </div>
          )}

          {ablationData.ablations && (
            <div className="space-y-6">
              <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
                <div className="xl:col-span-5">
                  <h3 className="text-xs font-bold uppercase tracking-wider text-slate-600 mb-1">
                    Leave-One-Group-Out Impact (ΔPR-AUC when dropped)
                  </h3>
                  <PlotlyChart
                    height={230}
                    data={[
                      {
                        type: 'bar',
                        orientation: 'h',
                        y: ablationData.ablations.detect_ablations.leave_one_group_out
                          .map((r) => r.dropped_group)
                          .reverse(),
                        x: ablationData.ablations.detect_ablations.leave_one_group_out
                          .map((r) => r.delta_pr_auc)
                          .reverse(),
                        marker: {
                          color: ablationData.ablations.detect_ablations.leave_one_group_out
                            .map((r) => (r.delta_pr_auc < 0 ? '#DC2626' : '#0F766E'))
                            .reverse(),
                        },
                      },
                    ]}
                    layout={{
                      margin: { t: 8, r: 16, b: 36, l: 110 },
                      xaxis: { title: 'ΔPR-AUC vs Full Model', zeroline: true, zerolinecolor: '#64748B' },
                    }}
                  />
                </div>

                <div className="xl:col-span-7">
                  <h3 className="text-xs font-bold uppercase tracking-wider text-slate-600 mb-2">
                    Model Family Comparison (Identical Full Features, Val-Tuned Threshold)
                  </h3>
                  <div className="overflow-x-auto">
                    <table className="w-full text-xs text-left border border-slate-200 rounded-lg overflow-hidden">
                      <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                        <tr>
                          <th className="py-2 px-3 font-medium">Model</th>
                          <th className="py-2 px-2 font-medium text-right">PR-AUC</th>
                          <th className="py-2 px-2 font-medium text-right">F1</th>
                          <th className="py-2 px-2 font-medium text-right">Brier</th>
                          <th className="py-2 px-2 font-medium text-right">ECE</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {ablationData.ablations.detect_ablations.model_architectures.map((m) => (
                          <tr
                            key={m.model}
                            className={m.model.includes('Hybrid') || m.model.includes('Platt') ? 'bg-blue-50/40 font-semibold' : ''}
                          >
                            <td className="py-2 px-3">{m.model}</td>
                            <td className="py-2 px-2 text-right font-mono tabular-nums">{m.pr_auc.toFixed(4)}</td>
                            <td className="py-2 px-2 text-right font-mono tabular-nums">{m.f1.toFixed(4)}</td>
                            <td className="py-2 px-2 text-right font-mono tabular-nums">{m.brier.toFixed(4)}</td>
                            <td className="py-2 px-2 text-right font-mono tabular-nums">{m.ece.toFixed(4)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
                <div className="xl:col-span-5">
                  <h3 className="text-xs font-bold uppercase tracking-wider text-red-700 mb-1">
                    Drift Attribution τ_D Sensitivity Pareto Curve
                  </h3>
                  <PlotlyChart
                    height={235}
                    data={[
                      {
                        type: 'scatter',
                        mode: 'lines+markers',
                        name: 'Group Precision',
                        x: ablationData.ablations.monitor_ablations.threshold_sensitivity_sweep.map((r) => r.tau_d),
                        y: ablationData.ablations.monitor_ablations.threshold_sensitivity_sweep.map((r) => r.group_precision),
                        line: { color: '#1E40AF', width: 2.5 },
                      },
                      {
                        type: 'scatter',
                        mode: 'lines+markers',
                        name: 'Group Recall',
                        x: ablationData.ablations.monitor_ablations.threshold_sensitivity_sweep.map((r) => r.tau_d),
                        y: ablationData.ablations.monitor_ablations.threshold_sensitivity_sweep.map((r) => r.group_recall),
                        line: { color: '#0F766E', width: 2.5 },
                      },
                      {
                        type: 'scatter',
                        mode: 'lines+markers',
                        name: 'Scenario A FAR',
                        x: ablationData.ablations.monitor_ablations.threshold_sensitivity_sweep.map((r) => r.tau_d),
                        y: ablationData.ablations.monitor_ablations.threshold_sensitivity_sweep.map((r) => r.scenario_a_far),
                        line: { color: '#DC2626', width: 2, dash: 'dash' },
                      },
                    ]}
                    layout={{
                      margin: { t: 10, r: 16, b: 36, l: 48 },
                      xaxis: { title: 'Threshold τ_D' },
                      yaxis: { title: 'Rate', range: [0, 1.05] },
                      legend: { orientation: 'h', y: 1.15 },
                    }}
                  />
                </div>

                <div className="xl:col-span-7">
                  <h3 className="text-xs font-bold uppercase tracking-wider text-slate-600 mb-2">
                    Graph-Aware Drift Attribution Component Ablations (G0–G8)
                  </h3>
                  <div className="overflow-x-auto">
                    <table className="w-full text-xs text-left border border-slate-200 rounded-lg overflow-hidden">
                      <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                        <tr>
                          <th className="py-2 px-2 font-medium">ID</th>
                          <th className="py-2 px-2 font-medium">Configuration</th>
                          <th className="py-2 px-2 font-medium text-right">Groups</th>
                          <th className="py-2 px-2 font-medium text-right">Grp P</th>
                          <th className="py-2 px-2 font-medium text-right">Grp R</th>
                          <th className="py-2 px-2 font-medium text-right">Ent F1</th>
                          <th className="py-2 px-2 font-medium text-right">Scen. A FAR</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {ablationData.ablations.monitor_ablations.component_ablations.map((r) => (
                          <tr key={r.id} className={r.id === 'G8' ? 'bg-red-50/40 font-semibold' : ''}>
                            <td className="py-1.5 px-2 font-mono">{r.id}</td>
                            <td className="py-1.5 px-2">{r.config}</td>
                            <td className="py-1.5 px-2 text-right font-mono tabular-nums">{r.groups_flagged}</td>
                            <td className="py-1.5 px-2 text-right font-mono tabular-nums">{r.group_precision.toFixed(3)}</td>
                            <td className="py-1.5 px-2 text-right font-mono tabular-nums">{r.group_recall.toFixed(3)}</td>
                            <td className="py-1.5 px-2 text-right font-mono tabular-nums">{r.entity_f1.toFixed(3)}</td>
                            <td className="py-1.5 px-2 text-right font-mono tabular-nums">{r.scenario_a_far.toFixed(3)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
