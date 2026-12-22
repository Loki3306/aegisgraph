import React from 'react';
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  GitBranch,
  Network,
  ShieldAlert,
  TrendingUp,
} from 'lucide-react';
import type { OverviewResponse, QuadrantType, TabKey, WindowKey } from '../types';

interface OverviewTabProps {
  data: OverviewResponse;
  onNavigateTab: (tab: TabKey) => void;
  onFilterQuadrant: (q: QuadrantType) => void;
  onInspectReport: (reportId: string) => void;
  onInspectTx: (txId: string) => void;
  onWindowChange: (win: WindowKey) => void;
}

const QUADRANT_STYLE: Record<QuadrantType, { bg: string; border: string; badge: string; text: string }> = {
  priority_review: {
    bg: 'bg-red-50/90 hover:bg-red-50',
    border: 'border-red-200',
    badge: 'bg-red-600 text-white',
    text: 'text-red-900',
  },
  review: {
    bg: 'bg-amber-50/80 hover:bg-amber-50',
    border: 'border-amber-200',
    badge: 'bg-amber-600 text-white',
    text: 'text-amber-900',
  },
  monitor: {
    bg: 'bg-blue-50/80 hover:bg-blue-50',
    border: 'border-blue-200',
    badge: 'bg-blue-700 text-white',
    text: 'text-blue-900',
  },
  routine: {
    bg: 'bg-slate-50 hover:bg-slate-100/80',
    border: 'border-slate-200',
    badge: 'bg-slate-500 text-white',
    text: 'text-slate-800',
  },
};

export const OverviewTab: React.FC<OverviewTabProps> = ({
  data,
  onNavigateTab,
  onFilterQuadrant,
  onInspectReport,
  onInspectTx,
  onWindowChange,
}) => {
  const byQuad = Object.fromEntries(data.prioritisation_matrix.map((m) => [m.quadrant, m])) as Record<
    QuadrantType,
    (typeof data.prioritisation_matrix)[number]
  >;

  const isConcentrated = data.drift_regime === 'CONCENTRATED_NETWORK_CHANGE';

  return (
    <div className="space-y-5">
      {/* Regime Headline Banner */}
      <div
        className={`rounded-xl border p-4 sm:p-5 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4 ${
          isConcentrated
            ? 'bg-gradient-to-r from-red-50 via-white to-orange-50/60 border-red-200'
            : 'bg-gradient-to-r from-teal-50 via-white to-sky-50/60 border-teal-200'
        }`}
      >
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <span
              className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                isConcentrated ? 'bg-red-600 text-white' : 'bg-teal-700 text-white'
              }`}
            >
              {isConcentrated ? <AlertTriangle className="h-3 w-3" /> : <CheckCircle2 className="h-3 w-3" />}
              {data.drift_regime_label}
            </span>
            <span className="text-xs font-medium text-slate-500">{data.window_label}</span>
          </div>
          <p className="text-sm text-slate-700 max-w-3xl">{data.window_description}</p>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {data.top_change_report && (
            <button
              type="button"
              onClick={() => onInspectReport(data.top_change_report!.report_id)}
              className="inline-flex items-center gap-1.5 rounded-lg bg-aegis-navy text-white px-3.5 py-2 text-xs font-medium hover:bg-slate-800 transition-colors"
            >
              <GitBranch className="h-3.5 w-3.5" />
              Inspect {data.top_change_report.report_id} in Graph
            </button>
          )}
          <button
            type="button"
            onClick={() => onNavigateTab('monitor')}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white text-slate-800 px-3.5 py-2 text-xs font-medium hover:bg-slate-50 transition-colors"
          >
            Open Drift Attribution
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* KPI Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="card p-4">
          <div className="flex items-center justify-between text-xs text-slate-500 font-medium">
            <span>Flagged Transactions</span>
            <ShieldAlert className="h-4 w-4 text-amber-600" />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl font-bold text-slate-900 tabular-nums">{data.flagged_transactions}</span>
            <span className="text-xs text-slate-500 tabular-nums">of {data.total_transactions.toLocaleString()}</span>
          </div>
          <p className="mt-1 text-[11px] text-slate-500">
            Risk score ≥ {data.thresholds.tx_risk_threshold.toFixed(2)} (uncalibrated ranking)
          </p>
        </div>

        <div className="card p-4">
          <div className="flex items-center justify-between text-xs text-slate-500 font-medium">
            <span>Escalated Change Reports</span>
            <Network className="h-4 w-4 text-red-600" />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl font-bold text-slate-900 tabular-nums">{data.active_change_reports}</span>
            <span className="text-xs text-slate-500">concentrated clusters</span>
          </div>
          <p className="mt-1 text-[11px] text-slate-500">
            {isConcentrated ? 'High group lift detected above threshold' : 'Diffuse change — no coordinated cluster'}
          </p>
        </div>

        <div className="card p-4">
          <div className="flex items-center justify-between text-xs text-slate-500 font-medium">
            <span>Priority Review Queue</span>
            <AlertTriangle className="h-4 w-4 text-red-600" />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl font-bold text-slate-900 tabular-nums">{data.priority_review_count}</span>
            <span className="text-xs text-slate-500">high tx risk + changing network</span>
          </div>
          <p className="mt-1 text-[11px] text-slate-500">
            Top-right quadrant of the prioritisation matrix
          </p>
        </div>

        <div className="card p-4">
          <div className="flex items-center justify-between text-xs text-slate-500 font-medium">
            <span>Mean Transaction Amount</span>
            <TrendingUp className="h-4 w-4 text-teal-600" />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl font-bold text-slate-900 tabular-nums">
              ₹{Math.round(data.mean_amount_current).toLocaleString('en-IN')}
            </span>
            <span className="text-xs text-slate-500 tabular-nums">
              vs ₹{Math.round(data.mean_amount_reference).toLocaleString('en-IN')} ref
            </span>
          </div>
          <p className="mt-1 text-[11px] text-slate-500">
            Open cases: {data.open_cases_count} • Matured outcomes: {data.matured_cases_count}
          </p>
        </div>
      </div>

      {/* Main Grid: 2x2 Matrix + Scenario Contrast */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        {/* Interactive 2x2 Investigation Prioritisation Matrix */}
        <div className="card p-5 lg:col-span-2">
          <div className="flex flex-wrap items-start justify-between gap-2 mb-4">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Investigation Prioritisation Matrix (Separate Signals)
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Transaction Risk (DETECT) and Network Behavioural Change (MONITOR) are kept separate and combined
                only to triage review priority. Click any quadrant to inspect matching transactions.
              </p>
            </div>
            <span className="text-[11px] font-mono bg-slate-100 text-slate-600 px-2 py-1 rounded">
              R ≥ {data.thresholds.tx_risk_threshold} | D_i ≥ {data.thresholds.network_change_threshold}
            </span>
          </div>

          <div className="grid grid-cols-[28px_1fr_1fr] gap-2.5 items-stretch">
            {/* Y-axis label */}
            <div className="row-span-2 flex items-center justify-center">
              <span className="-rotate-90 whitespace-nowrap text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                Transaction Risk ↑
              </span>
            </div>

            {(['review', 'priority_review', 'routine', 'monitor'] as QuadrantType[]).map((q) => {
              const cell = byQuad[q];
              const st = QUADRANT_STYLE[q];
              const netAxis = q === 'review' || q === 'routine' ? 'Low Network Change' : 'High Network Change';
              return (
                <button
                  key={q}
                  type="button"
                  onClick={() => onFilterQuadrant(q)}
                  className={`text-left rounded-xl border p-4 transition-all cursor-pointer ${st.bg} ${st.border}`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${st.badge}`}>
                      {cell.label}
                    </span>
                    <span className="text-[10px] font-medium text-slate-500">{netAxis}</span>
                  </div>
                  <div className="mt-3 flex items-baseline gap-2">
                    <span className={`text-2xl font-bold tabular-nums ${st.text}`}>{cell.count.toLocaleString()}</span>
                    <span className="text-xs text-slate-500 tabular-nums">({cell.share_pct}%)</span>
                  </div>
                  <p className="mt-1 text-xs text-slate-600 leading-snug">{cell.description}</p>
                </button>
              );
            })}

            <div />
            <div className="text-center text-[10px] font-semibold uppercase tracking-wider text-slate-400 pt-1">
              Low Network Change
            </div>
            <div className="text-center text-[10px] font-semibold uppercase tracking-wider text-slate-400 pt-1">
              High Network Change →
            </div>
          </div>
        </div>

        {/* Scenario A vs Scenario B Switcher Comparison */}
        <div className="card p-5 flex flex-col justify-between gap-4">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">Why Graph-Aware Attribution Matters</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Toggle between the two controlled evaluation scenarios to compare conventional drift vs AegisGraph.
            </p>

            <div className="mt-4 space-y-3">
              <button
                type="button"
                onClick={() => onWindowChange('scenario_a')}
                className={`w-full text-left rounded-lg border p-3.5 transition-all ${
                  data.window_key === 'scenario_a'
                    ? 'border-teal-500 bg-teal-50/70 ring-1 ring-teal-500/30'
                    : 'border-slate-200 hover:border-slate-300 bg-white'
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-slate-900">Scenario A: Widespread Seasonal</span>
                  <span className="text-[10px] font-semibold text-teal-700 bg-teal-100 px-2 py-0.5 rounded-full">
                    {data.scenario_comparison_summary.scenario_a.escalated_reports} escalations
                  </span>
                </div>
                <p className="text-[11px] text-slate-600 mt-1 tabular-nums">
                  Mean: <strong>{data.scenario_comparison_summary.scenario_a.mean_amount_change}</strong> (PSI{' '}
                  {data.scenario_comparison_summary.scenario_a.amount_psi.toFixed(3)})
                </p>
                <p className="text-[11px] text-slate-500 mt-0.5">
                  Broad shift across unrelated accounts → labelled <em>Broad Behavioural Change</em>.
                </p>
              </button>

              <button
                type="button"
                onClick={() => onWindowChange('scenario_b')}
                className={`w-full text-left rounded-lg border p-3.5 transition-all ${
                  data.window_key === 'scenario_b'
                    ? 'border-red-500 bg-red-50/70 ring-1 ring-red-500/30'
                    : 'border-slate-200 hover:border-slate-300 bg-white'
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-slate-900">Scenario B: Coordinated Network</span>
                  <span className="text-[10px] font-semibold text-red-700 bg-red-100 px-2 py-0.5 rounded-full">
                    {data.scenario_comparison_summary.scenario_b.escalated_reports} reports
                  </span>
                </div>
                <p className="text-[11px] text-slate-600 mt-1 tabular-nums">
                  Mean: <strong>{data.scenario_comparison_summary.scenario_b.mean_amount_change}</strong> (PSI{' '}
                  {data.scenario_comparison_summary.scenario_b.amount_psi.toFixed(3)})
                </p>
                <p className="text-[11px] text-slate-500 mt-0.5">
                  Bank-wide mean barely moves, yet Report #024 isolates concentrated coordinated accounts.
                </p>
              </button>
            </div>
          </div>

          <button
            type="button"
            onClick={() => onNavigateTab('feedback')}
            className="w-full inline-flex items-center justify-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 hover:bg-slate-100 py-2 text-xs font-medium text-slate-700 transition-colors"
          >
            View Experiments 1–4 Scorecard
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Top Priority Queue Preview */}
      <div className="card overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-200 flex items-center justify-between">
          <h2 className="text-sm font-semibold text-slate-900">Top Prioritised Transactions</h2>
          <button
            type="button"
            onClick={() => onNavigateTab('detect')}
            className="text-xs font-medium text-blue-700 hover:underline inline-flex items-center gap-1"
          >
            Full DETECT queue <ArrowRight className="h-3 w-3" />
          </button>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="bg-slate-50 text-slate-500 border-b border-slate-200">
              <tr>
                <th className="py-2.5 px-4 font-medium">Transaction</th>
                <th className="py-2.5 px-4 font-medium">Flow</th>
                <th className="py-2.5 px-4 font-medium text-right">Amount</th>
                <th className="py-2.5 px-4 font-medium text-right">Tx Risk</th>
                <th className="py-2.5 px-4 font-medium text-right">Net Change (D_i)</th>
                <th className="py-2.5 px-4 font-medium">Quadrant</th>
                <th className="py-2.5 px-4 font-medium text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {data.top_priority_transactions.map((tx) => (
                <tr key={tx.transaction_id} className="hover:bg-slate-50/80">
                  <td className="py-2.5 px-4 font-mono font-medium text-slate-900">
                    {tx.transaction_id}
                    <div className="text-[10px] text-slate-400 font-sans">Day {tx.day_index}</div>
                  </td>
                  <td className="py-2.5 px-4 text-slate-700 font-mono">
                    {tx.sender_account_id} <span className="text-slate-400">→</span> {tx.receiver_id}
                  </td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums">
                    ₹{tx.amount.toLocaleString('en-IN', { maximumFractionDigits: 0 })}
                  </td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums font-semibold text-amber-700">
                    {tx.risk_score.toFixed(2)}
                  </td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums text-blue-800">
                    {tx.network_change_score.toFixed(2)}
                    {tx.drift_report_id && (
                      <div className="text-[10px] font-sans text-red-600">{tx.drift_report_id}</div>
                    )}
                  </td>
                  <td className="py-2.5 px-4">
                    <span
                      className={`inline-flex rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                        tx.quadrant === 'priority_review'
                          ? 'bg-red-100 text-red-800'
                          : 'bg-amber-100 text-amber-800'
                      }`}
                    >
                      {tx.quadrant === 'priority_review' ? 'Priority Review' : 'Review'}
                    </span>
                  </td>
                  <td className="py-2.5 px-4 text-right">
                    <button
                      type="button"
                      onClick={() => onInspectTx(tx.transaction_id)}
                      className="text-blue-700 hover:underline font-medium"
                    >
                      Investigate
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
