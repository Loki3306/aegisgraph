import React, { useEffect, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  GitBranch,
  MessageSquarePlus,
  Network,
} from 'lucide-react';
import { api } from '../api/client';
import type { DriftReport, MonitorCompareResponse, WindowKey } from '../types';
import { PlotlyChart } from './PlotlyChart';

interface MonitorTabProps {
  windowKey: WindowKey;
  onWindowChange: (w: WindowKey) => void;
  onInspectReport: (reportId: string) => void;
  onEscalateReport: (report: DriftReport) => void;
}

export const MonitorTab: React.FC<MonitorTabProps> = ({
  windowKey,
  onWindowChange,
  onInspectReport,
  onEscalateReport,
}) => {
  const [data, setData] = useState<MonitorCompareResponse | null>(null);
  const [selectedFeature, setSelectedFeature] = useState('amount');
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    let active = true;
    setLoading(true);
    api
      .getMonitorCompare(windowKey)
      .then((res) => {
        if (active) setData(res);
      })
      .finally(() => active && setLoading(false));
    return () => {
      active = false;
    };
  }, [windowKey]);

  if (loading || !data) {
    return (
      <div className="card p-12 text-center text-sm text-slate-400">
        Computing PSI/KS distributions and Graph-Aware Drift Attribution…
      </div>
    );
  }

  const activeMetric = data.global_metrics.find((m) => m.feature === selectedFeature) || data.global_metrics[0];
  const isConcentrated = data.regime_classification === 'CONCENTRATED_NETWORK_CHANGE';
  const isBroad = data.regime_classification === 'BROAD_BEHAVIOURAL_CHANGE';

  return (
    <div className="space-y-5">
      {/* Regime Classification Banner */}
      <div
        className={`rounded-xl border p-5 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4 ${
          isConcentrated
            ? 'bg-gradient-to-r from-red-50 via-white to-amber-50/50 border-red-200'
            : isBroad
              ? 'bg-gradient-to-r from-teal-50 via-white to-sky-50/60 border-teal-200'
              : 'bg-white border-slate-200'
        }`}
      >
        <div className="space-y-1.5 max-w-4xl">
          <div className="flex flex-wrap items-center gap-2">
            <span
              className={`inline-flex items-center gap-1.5 rounded-full px-3 py-0.5 text-[11px] font-semibold ${
                isConcentrated
                  ? 'bg-red-600 text-white'
                  : isBroad
                    ? 'bg-teal-700 text-white'
                    : 'bg-slate-600 text-white'
              }`}
            >
              {isConcentrated ? <AlertTriangle className="h-3.5 w-3.5" /> : <CheckCircle2 className="h-3.5 w-3.5" />}
              {data.regime_label}
            </span>
            <span className="text-xs text-slate-500">
              {data.reference_window.label} → <strong>{data.current_window.label}</strong>
            </span>
          </div>
          <p className="text-sm text-slate-700 leading-relaxed">{data.regime_explanation}</p>
        </div>

        <div className="flex flex-wrap gap-2 shrink-0">
          <div className="rounded-lg bg-white border border-slate-200 px-3 py-2 text-center">
            <div className="text-[10px] text-slate-500">Diffusion</div>
            <div className="text-sm font-bold font-mono tabular-nums">
              {(data.diffusion_fraction * 100).toFixed(1)}%
            </div>
          </div>
          <div className="rounded-lg bg-white border border-slate-200 px-3 py-2 text-center">
            <div className="text-[10px] text-slate-500">Top Group Share</div>
            <div className="text-sm font-bold font-mono tabular-nums">
              {(data.top_attributed_share * 100).toFixed(1)}%
            </div>
          </div>
          <div className="rounded-lg bg-white border border-slate-200 px-3 py-2 text-center">
            <div className="text-[10px] text-slate-500">Elevated Accounts</div>
            <div className="text-sm font-bold font-mono tabular-nums">
              {data.elevated_accounts_count}/{data.total_active_accounts}
            </div>
          </div>
        </div>
      </div>

      {/* LEVEL B: Graph-Aware Drift Attribution Reports (Primary Innovation) */}
      <div className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-bold text-slate-900 flex items-center gap-2">
              <Network className="h-4.5 w-4.5 text-red-600" />
              Level B — Graph-Aware Drift Attribution (Network Change Reports)
            </h2>
            <p className="text-xs text-slate-500">
              Identifies connected groups of accounts exhibiting coherent elevated behavioural change D_i, ranked by
              attribution share A_G and disproportionate lift over population share.
            </p>
          </div>
          <div className="flex items-center gap-1.5 text-xs">
            <button
              type="button"
              onClick={() => onWindowChange('scenario_a')}
              className={`px-2.5 py-1 rounded-md border ${
                windowKey === 'scenario_a' ? 'bg-teal-700 text-white border-teal-700' : 'bg-white text-slate-600 border-slate-300'
              }`}
            >
              Compare Scenario A
            </button>
            <button
              type="button"
              onClick={() => onWindowChange('scenario_b')}
              className={`px-2.5 py-1 rounded-md border ${
                windowKey === 'scenario_b' ? 'bg-red-600 text-white border-red-600' : 'bg-white text-slate-600 border-slate-300'
              }`}
            >
              Compare Scenario B
            </button>
          </div>
        </div>

        {data.reports.length === 0 ? (
          <div className="card p-6 text-center space-y-1.5 border-teal-200 bg-teal-50/40">
            <CheckCircle2 className="h-6 w-6 text-teal-700 mx-auto" />
            <div className="text-sm font-semibold text-teal-900">
              No Concentrated Coordinated Network Cluster Detected in {data.current_window.label}
            </div>
            <p className="text-xs text-teal-800 max-w-2xl mx-auto">
              Although global drift metrics moved significantly, elevated changes are spread diffusely across unrelated
              accounts. AegisGraph avoids converting broad legitimate/seasonal shifts into false fraud-ring alerts.
            </p>
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-4">
            {data.reports.map((rep) => {
              const isEscalated = rep.classification === 'CONCENTRATED_NETWORK_CHANGE';
              const featEntries = Object.entries(rep.feature_contributions).sort((a, b) => b[1] - a[1]);
              return (
                <div
                  key={rep.report_id}
                  className={`card p-5 border-l-4 ${isEscalated ? 'border-l-red-600' : 'border-l-teal-600'}`}
                >
                  <div className="flex flex-col lg:flex-row lg:items-start lg:justify-between gap-4">
                    <div className="space-y-1.5">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="text-base font-bold text-slate-900">{rep.title}</span>
                        <span
                          className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                            isEscalated ? 'bg-red-100 text-red-800' : 'bg-teal-100 text-teal-800'
                          }`}
                        >
                          {rep.status}
                        </span>
                        <span className="font-mono text-[11px] text-slate-500 bg-slate-100 px-2 py-0.5 rounded">
                          {rep.report_id}
                        </span>
                      </div>
                      <p className="text-sm text-slate-700">{rep.summary}</p>
                    </div>

                    <div className="flex flex-wrap gap-2 shrink-0">
                      <button
                        type="button"
                        onClick={() => onInspectReport(rep.report_id)}
                        className="inline-flex items-center gap-1.5 rounded-lg bg-aegis-navy text-white px-3 py-2 text-xs font-medium hover:bg-slate-800"
                      >
                        <GitBranch className="h-3.5 w-3.5" />
                        Visualize Group in CONNECT
                      </button>
                      <button
                        type="button"
                        onClick={() => onEscalateReport(rep)}
                        className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white text-slate-800 px-3 py-2 text-xs font-medium hover:bg-slate-50"
                      >
                        <MessageSquarePlus className="h-3.5 w-3.5" />
                        Escalate to Case Review
                      </button>
                    </div>
                  </div>

                  {/* Report #024 Key Metrics Row */}
                  <div className="grid grid-cols-2 sm:grid-cols-6 gap-2.5 my-4">
                    <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5">
                      <div className="text-[10px] text-slate-500">Accounts in group</div>
                      <div className="text-xl font-bold tabular-nums text-slate-900">{rep.accounts_count}</div>
                    </div>
                    <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5">
                      <div className="text-[10px] text-slate-500">Relevant txs</div>
                      <div className="text-xl font-bold tabular-nums text-slate-900">
                        {rep.relevant_transactions_count}
                      </div>
                    </div>
                    <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5">
                      <div className="text-[10px] text-slate-500">New beneficiaries</div>
                      <div className="text-xl font-bold tabular-nums text-teal-800">
                        {rep.new_beneficiaries_count}
                      </div>
                    </div>
                    <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5">
                      <div className="text-[10px] text-slate-500">Connected subgroups</div>
                      <div className="text-xl font-bold tabular-nums text-indigo-800">{rep.subgroups_count}</div>
                    </div>
                    <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5">
                      <div className="text-[10px] text-slate-500">Attribution share (A_G)</div>
                      <div className="text-xl font-bold tabular-nums text-red-700">
                        {(rep.attribution_share * 100).toFixed(1)}%
                      </div>
                    </div>
                    <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5">
                      <div className="text-[10px] text-slate-500">Concentration lift</div>
                      <div className="text-xl font-bold tabular-nums text-red-700">
                        {rep.concentration_lift.toFixed(1)}×
                      </div>
                    </div>
                  </div>

                  {/* Evidence + Feature Attribution Chart */}
                  <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-center">
                    <div className="lg:col-span-7 space-y-2">
                      <h4 className="text-xs font-semibold text-slate-800">Traceable Evidence</h4>
                      <ul className="space-y-1.5 text-xs text-slate-700">
                        {rep.evidence_bullets.map((b, i) => (
                          <li key={i} className="flex items-start gap-2">
                            <span className="h-1.5 w-1.5 rounded-full bg-red-600 mt-1.5 shrink-0" />
                            <span>{b}</span>
                          </li>
                        ))}
                      </ul>
                      <div className="rounded-lg bg-amber-50 border border-amber-200 px-3 py-2 text-[11px] text-amber-900 mt-2">
                        <strong>Interpretation:</strong> {rep.interpretation}
                      </div>
                    </div>

                    <div className="lg:col-span-5">
                      <h4 className="text-xs font-semibold text-slate-800 mb-1">
                        Feature Contribution to Group Change Score (%)
                      </h4>
                      <PlotlyChart
                        height={195}
                        data={[
                          {
                            type: 'bar',
                            orientation: 'h',
                            y: featEntries.map(([k]) => k.replace(/_/g, ' ')).reverse(),
                            x: featEntries.map(([, v]) => v).reverse(),
                            marker: { color: isEscalated ? '#DC2626' : '#0F766E' },
                            hovertemplate: '%{y}: %{x:.1f}%<extra></extra>',
                          },
                        ]}
                        layout={{
                          margin: { t: 4, r: 16, b: 28, l: 145 },
                          xaxis: { title: 'Share (%)', range: [0, Math.max(40, ...featEntries.map(([, v]) => v)) + 5] },
                        }}
                      />
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* LEVEL A: Conventional Global Drift Comparison */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        <div className="card p-5 xl:col-span-7 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-slate-900 flex items-center gap-2">
                <Activity className="h-4 w-4 text-blue-700" />
                Level A — Conventional Window Distribution Comparison (PSI & KS)
              </h2>
              <p className="text-[11px] text-slate-500">
                Tagged as <strong>{activeMetric.signal_type.replace(/_/g, ' ')}</strong> — never proof of concept drift alone.
              </p>
            </div>
            <select
              value={selectedFeature}
              onChange={(e) => setSelectedFeature(e.target.value)}
              className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
            >
              {data.global_metrics.map((m) => (
                <option key={m.feature} value={m.feature}>
                  {m.label}
                </option>
              ))}
            </select>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs">
            <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5">
              <div className="text-[10px] text-slate-500">Ref Mean → Current</div>
              <div className="font-mono font-bold tabular-nums text-slate-900 mt-0.5">
                {activeMetric.reference_mean.toFixed(activeMetric.feature === 'amount' ? 0 : 2)} →{' '}
                {activeMetric.current_mean.toFixed(activeMetric.feature === 'amount' ? 0 : 2)}
              </div>
            </div>
            <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5">
              <div className="text-[10px] text-slate-500">PSI</div>
              <div
                className={`font-mono font-bold tabular-nums mt-0.5 ${
                  activeMetric.severity === 'high'
                    ? 'text-red-700'
                    : activeMetric.severity === 'moderate'
                      ? 'text-amber-700'
                      : 'text-emerald-700'
                }`}
              >
                {activeMetric.psi.toFixed(4)} ({activeMetric.severity})
              </div>
            </div>
            <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5">
              <div className="text-[10px] text-slate-500">KS Statistic</div>
              <div className="font-mono font-bold tabular-nums text-slate-900 mt-0.5">
                {activeMetric.ks_stat.toFixed(4)}
              </div>
            </div>
            <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5">
              <div className="text-[10px] text-slate-500">Shift %</div>
              <div className="font-mono font-bold tabular-nums text-slate-900 mt-0.5">
                {activeMetric.pct_change >= 0 ? '+' : ''}
                {activeMetric.pct_change.toFixed(1)}%
              </div>
            </div>
          </div>

          <PlotlyChart
            height={265}
            data={[
              {
                type: 'bar',
                name: 'Reference (Days 1-30)',
                x: activeMetric.histogram_bins,
                y: activeMetric.reference_density,
                marker: { color: 'rgba(30, 64, 175, 0.55)' },
              },
              {
                type: 'bar',
                name: `Current (${windowKey === 'scenario_a' ? 'Days 31-45' : 'Days 46-60'})`,
                x: activeMetric.histogram_bins,
                y: activeMetric.current_density,
                marker: { color: windowKey === 'scenario_a' ? 'rgba(15, 118, 110, 0.6)' : 'rgba(220, 38, 38, 0.6)' },
              },
            ]}
            layout={{
              barmode: 'overlay',
              margin: { t: 10, r: 16, b: 40, l: 48 },
              xaxis: { title: activeMetric.label },
              yaxis: { title: 'Proportion of observations' },
              legend: { orientation: 'h', y: 1.14 },
            }}
          />

          <p className="text-[11px] text-slate-500 bg-slate-50 border border-slate-200 rounded-lg p-2.5">
            <strong>Limitation:</strong> {activeMetric.limitation_note}
          </p>
        </div>

        {/* Account Change Score Tail + Mature Label Performance */}
        <div className="card p-5 xl:col-span-5 space-y-4">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">Top 20 Account Change Scores (D_i)</h3>
            <p className="text-[11px] text-slate-500">
              Red bars indicate accounts attributed to a Network Change Report; slate bars are ungrouped shifts.
            </p>
          </div>

          <PlotlyChart
            height={235}
            data={[
              {
                type: 'bar',
                x: data.account_change_distribution.slice(0, 20).map((a) => a.account_id),
                y: data.account_change_distribution.slice(0, 20).map((a) => a.change_score),
                marker: {
                  color: data.account_change_distribution
                    .slice(0, 20)
                    .map((a) => (a.in_report ? '#DC2626' : a.is_elevated ? '#D97706' : '#64748B')),
                },
                hovertemplate: '%{x}<br>D_i = %{y:.2f}<extra></extra>',
              },
            ]}
            layout={{
              margin: { t: 10, r: 10, b: 68, l: 42 },
              xaxis: { tickangle: -45, tickfont: { size: 9 } },
              yaxis: { title: 'D_i score' },
              shapes: [
                {
                  type: 'line',
                  x0: -0.5,
                  x1: 19.5,
                  y0: 1.5,
                  y1: 1.5,
                  line: { color: '#1E40AF', width: 1.5, dash: 'dash' },
                },
              ],
            }}
          />

          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs space-y-1.5">
            <div className="font-semibold text-slate-800">Performance Change (Mature Labels Only)</div>
            <div className="grid grid-cols-2 gap-2 text-[11px] tabular-nums">
              <div>
                Reference: P=<strong>{data.performance_comparison.reference_precision.toFixed(2)}</strong>, R=
                <strong>{data.performance_comparison.reference_recall.toFixed(2)}</strong>
              </div>
              <div>
                Current mature: P=
                <strong>
                  {data.performance_comparison.current_mature_precision?.toFixed(2) ?? 'N/A'}
                </strong>
                , R=
                <strong>
                  {data.performance_comparison.current_mature_recall?.toFixed(2) ?? 'N/A'}
                </strong>
              </div>
            </div>
            <div className="text-[10px] text-slate-500">
              {data.performance_comparison.current_mature_count} matured •{' '}
              {data.performance_comparison.current_pending_count} pending labels excluded from denominator.
            </div>
          </div>

          <p className="text-[10px] text-slate-400">{data.disclaimer}</p>
        </div>
      </div>
    </div>
  );
};
