import React, { useEffect, useState } from 'react';
import { GitBranch, MessageSquarePlus, Search, ShieldAlert } from 'lucide-react';
import { api } from '../api/client';
import type { QuadrantType, TransactionAlertItem, TransactionDetail, WindowKey } from '../types';
import { PlotlyChart } from './PlotlyChart';

interface DetectTabProps {
  windowKey: WindowKey;
  initialQuadrant: QuadrantType | '';
  initialTxId: string | null;
  onInspectInGraph: (txId: string) => void;
  onLogCase: (detail: TransactionDetail) => void;
}

export const DetectTab: React.FC<DetectTabProps> = ({
  windowKey,
  initialQuadrant,
  initialTxId,
  onInspectInGraph,
  onLogCase,
}) => {
  const [items, setItems] = useState<TransactionAlertItem[]>([]);
  const [totalMatched, setTotalMatched] = useState(0);
  const [shapBackend, setShapBackend] = useState('');
  const [quadrant, setQuadrant] = useState<QuadrantType | ''>(initialQuadrant);
  const [search, setSearch] = useState('');
  const [selectedId, setSelectedId] = useState<string | null>(initialTxId);
  const [detail, setDetail] = useState<TransactionDetail | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    setQuadrant(initialQuadrant);
  }, [initialQuadrant]);

  useEffect(() => {
    let active = true;
    setLoading(true);
    api
      .getTransactions({
        window: windowKey,
        quadrant,
        search,
        limit: 80,
      })
      .then((res) => {
        if (!active) return;
        setItems(res.items);
        setTotalMatched(res.total_matched);
        setShapBackend(res.shap_backend);
        if (!selectedId && res.items.length > 0) {
          setSelectedId(res.items[0].transaction_id);
        } else if (selectedId && !res.items.some((x) => x.transaction_id === selectedId) && res.items.length > 0 && !initialTxId) {
          setSelectedId(res.items[0].transaction_id);
        }
      })
      .finally(() => active && setLoading(false));
    return () => {
      active = false;
    };
  }, [windowKey, quadrant, search]);

  useEffect(() => {
    if (initialTxId) setSelectedId(initialTxId);
  }, [initialTxId]);

  useEffect(() => {
    if (!selectedId) {
      setDetail(null);
      return;
    }
    let active = true;
    api.getTransactionDetail(selectedId).then((d) => {
      if (active) setDetail(d);
    });
    return () => {
      active = false;
    };
  }, [selectedId]);

  const shapReversed = detail ? [...detail.shap_contributions].reverse() : [];

  return (
    <div className="space-y-4">
      {/* Filter Bar */}
      <div className="card p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <div className="relative">
            <Search className="h-3.5 w-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search TX, account, report..."
              className="pl-8 pr-3 py-1.5 text-xs rounded-lg border border-slate-300 focus:outline-none focus:ring-2 focus:ring-blue-500/30 w-56"
            />
          </div>

          <select
            value={quadrant}
            onChange={(e) => setQuadrant(e.target.value as QuadrantType | '')}
            className="text-xs rounded-lg border border-slate-300 px-3 py-1.5 bg-white focus:outline-none focus:ring-2 focus:ring-blue-500/30"
          >
            <option value="">All quadrants</option>
            <option value="priority_review">Priority Review</option>
            <option value="review">Review (Tx only)</option>
            <option value="monitor">Monitor (Network only)</option>
            <option value="routine">Routine</option>
          </select>
        </div>

        <div className="text-[11px] text-slate-500 flex items-center gap-3">
          <span>
            Showing <strong>{items.length}</strong> of {totalMatched.toLocaleString()} transactions
          </span>
          {shapBackend && (
            <span className="font-mono bg-slate-100 px-2 py-0.5 rounded text-[10px] text-slate-600">
              {shapBackend}
            </span>
          )}
        </div>
      </div>

      {/* Split Table + SHAP Detail */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
        <div className="card overflow-hidden xl:col-span-7">
          <div className="px-4 py-3 border-b border-slate-200 flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-900 flex items-center gap-2">
              <ShieldAlert className="h-4 w-4 text-amber-600" />
              DETECT: Ranked Transaction Risk Queue
            </h2>
            <span className="text-[10px] text-slate-500">Uncalibrated ranking score — not guilt probability</span>
          </div>
          <div className="overflow-x-auto max-h-[600px] overflow-y-auto">
            <table className="w-full text-xs text-left">
              <thead className="bg-slate-50 text-slate-500 border-b border-slate-200 sticky top-0">
                <tr>
                  <th className="py-2.5 px-3 font-medium">TX ID</th>
                  <th className="py-2.5 px-3 font-medium">Sender → Receiver</th>
                  <th className="py-2.5 px-3 font-medium text-right">Amount</th>
                  <th className="py-2.5 px-3 font-medium">Tx Risk</th>
                  <th className="py-2.5 px-3 font-medium">Net D_i</th>
                  <th className="py-2.5 px-3 font-medium">Signals</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {loading && (
                  <tr>
                    <td colSpan={6} className="py-8 text-center text-slate-400">
                      Loading ranked transactions…
                    </td>
                  </tr>
                )}
                {!loading &&
                  items.map((it) => {
                    const active = it.transaction_id === selectedId;
                    return (
                      <tr
                        key={it.transaction_id}
                        onClick={() => setSelectedId(it.transaction_id)}
                        className={`cursor-pointer transition-colors ${
                          active ? 'bg-blue-50/90' : 'hover:bg-slate-50'
                        }`}
                      >
                        <td className="py-2.5 px-3 font-mono font-medium text-slate-900">
                          {it.transaction_id}
                          <div className="text-[10px] text-slate-400 font-sans">Day {it.day_index}</div>
                        </td>
                        <td className="py-2.5 px-3 font-mono text-[11px] text-slate-700">
                          <div>{it.sender_account_id}</div>
                          <div className="text-slate-400">→ {it.receiver_id}</div>
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums">
                          ₹{it.amount.toLocaleString('en-IN', { maximumFractionDigits: 0 })}
                        </td>
                        <td className="py-2.5 px-3">
                          <div className="flex items-center gap-1.5">
                            <div className="w-12 h-1.5 bg-slate-200 rounded-full overflow-hidden">
                              <div
                                className={`h-full ${it.risk_score >= 0.50 ? 'bg-red-600' : 'bg-amber-500'}`}
                                style={{ width: `${Math.min(100, it.risk_score * 100)}%` }}
                              />
                            </div>
                            <span className="font-mono tabular-nums font-semibold text-[11px]">
                              {it.risk_score.toFixed(2)}
                            </span>
                          </div>
                        </td>
                        <td className="py-2.5 px-3 font-mono tabular-nums text-[11px]">
                          <span className={it.network_change_score >= 1.5 ? 'text-red-700 font-semibold' : 'text-slate-600'}>
                            {it.network_change_score.toFixed(2)}
                          </span>
                        </td>
                        <td className="py-2.5 px-3">
                          <div className="flex flex-wrap gap-1">
                            {it.quadrant === 'priority_review' && (
                              <span className="rounded bg-red-100 text-red-800 px-1.5 py-0.5 text-[10px] font-semibold">
                                Priority
                              </span>
                            )}
                            {it.is_rapid_onward && (
                              <span className="rounded bg-orange-100 text-orange-800 px-1.5 py-0.5 text-[10px]">
                                Rapid
                              </span>
                            )}
                            {it.is_new_beneficiary && (
                              <span className="rounded bg-teal-100 text-teal-800 px-1.5 py-0.5 text-[10px]">
                                New ben
                              </span>
                            )}
                            {it.drift_report_id && (
                              <span className="rounded bg-indigo-100 text-indigo-800 px-1.5 py-0.5 text-[10px] font-mono">
                                {it.drift_report_id}
                              </span>
                            )}
                          </div>
                        </td>
                      </tr>
                    );
                  })}
              </tbody>
            </table>
          </div>
        </div>

        {/* Transaction Inspector & SHAP Chart */}
        <div className="card p-5 xl:col-span-5 space-y-4">
          {!detail ? (
            <div className="py-12 text-center text-sm text-slate-400">
              Select a transaction to inspect its risk breakdown and TreeSHAP feature attributions.
            </div>
          ) : (
            <>
              <div className="flex items-start justify-between gap-3">
                <div>
                  <div className="flex items-center gap-2">
                    <span className="font-mono text-base font-bold text-slate-900">{detail.transaction_id}</span>
                    <span
                      className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                        detail.quadrant === 'priority_review'
                          ? 'bg-red-100 text-red-800'
                          : detail.quadrant === 'review'
                            ? 'bg-amber-100 text-amber-800'
                            : detail.quadrant === 'monitor'
                              ? 'bg-blue-100 text-blue-800'
                              : 'bg-slate-100 text-slate-700'
                      }`}
                    >
                      {detail.quadrant.replace('_', ' ')}
                    </span>
                  </div>
                  <p className="text-xs text-slate-500 mt-0.5">
                    {new Date(detail.timestamp).toLocaleString()} • {detail.tx_type} via {detail.channel}
                  </p>
                </div>
                <div className="text-right">
                  <div className="text-lg font-bold font-mono tabular-nums text-slate-900">
                    ₹{detail.amount.toLocaleString('en-IN')}
                  </div>
                  <div className="text-[11px] text-slate-500">Risk {detail.risk_score.toFixed(3)}</div>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2.5 text-xs bg-slate-50 rounded-lg border border-slate-200 p-3">
                <div>
                  <span className="text-[10px] uppercase tracking-wider text-slate-400">Sender</span>
                  <div className="font-mono font-semibold text-slate-900">{detail.sender_account_id}</div>
                  <div className="text-[11px] text-slate-500">{detail.sender_customer_name}</div>
                </div>
                <div>
                  <span className="text-[10px] uppercase tracking-wider text-slate-400">Receiver ({detail.receiver_type})</span>
                  <div className="font-mono font-semibold text-slate-900">{detail.receiver_id}</div>
                  <div className="text-[11px] text-slate-500">{detail.receiver_name}</div>
                </div>
              </div>

              {/* Three Score Comparison */}
              <div className="grid grid-cols-3 gap-2 text-center">
                <div className="rounded-lg border border-slate-200 p-2">
                  <div className="text-[10px] text-slate-500">Rule Score</div>
                  <div className="text-sm font-bold font-mono tabular-nums">{detail.rule_score.toFixed(2)}</div>
                </div>
                <div className="rounded-lg border border-slate-200 p-2">
                  <div className="text-[10px] text-slate-500">XGBoost (Tx)</div>
                  <div className="text-sm font-bold font-mono tabular-nums">{detail.xgb_tx_score.toFixed(2)}</div>
                </div>
                <div className="rounded-lg border border-blue-200 bg-blue-50/50 p-2">
                  <div className="text-[10px] text-blue-700 font-medium">Aegis Hybrid</div>
                  <div className="text-sm font-bold font-mono tabular-nums text-blue-900">
                    {detail.risk_score.toFixed(2)}
                  </div>
                </div>
              </div>

              {detail.triggered_rules.length > 0 && (
                <div className="flex flex-wrap gap-1.5">
                  {detail.triggered_rules.map((r) => (
                    <span
                      key={r}
                      className="rounded-md bg-amber-50 border border-amber-200 text-amber-900 px-2 py-0.5 text-[10px] font-mono"
                    >
                      {r}
                    </span>
                  ))}
                </div>
              )}

              {/* SHAP Chart */}
              <div>
                <h3 className="text-xs font-semibold text-slate-800 mb-1">
                  TreeSHAP Feature Contributions (log-odds impact)
                </h3>
                {shapReversed.length > 0 ? (
                  <PlotlyChart
                    height={230}
                    data={[
                      {
                        type: 'bar',
                        orientation: 'h',
                        y: shapReversed.map((s) => s.label),
                        x: shapReversed.map((s) => s.shap_impact),
                        marker: {
                          color: shapReversed.map((s) => (s.shap_impact >= 0 ? '#DC2626' : '#0F766E')),
                        },
                        hovertemplate: '%{y}<br>SHAP impact: %{x:.4f}<extra></extra>',
                      },
                    ]}
                    layout={{
                      margin: { t: 8, r: 16, b: 32, l: 175 },
                      xaxis: { title: 'Contribution toward risk score', zeroline: true, zerolinecolor: '#94A3B8' },
                      yaxis: { automargin: true },
                    }}
                  />
                ) : (
                  <p className="text-xs text-slate-400 py-4 bg-slate-50 rounded-lg text-center">
                    No elevated SHAP attributions computed for this low-risk baseline record.
                  </p>
                )}
              </div>

              <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5 text-[11px] text-slate-600">
                {detail.network_context_note}
              </div>

              <div className="flex flex-wrap gap-2 pt-1">
                <button
                  type="button"
                  onClick={() => onInspectInGraph(detail.transaction_id)}
                  className="flex-1 inline-flex items-center justify-center gap-1.5 rounded-lg bg-aegis-navy text-white px-3 py-2 text-xs font-medium hover:bg-slate-800 transition-colors"
                >
                  <GitBranch className="h-3.5 w-3.5" />
                  Inspect in Graph (CONNECT)
                </button>
                <button
                  type="button"
                  onClick={() => onLogCase(detail)}
                  className="flex-1 inline-flex items-center justify-center gap-1.5 rounded-lg border border-slate-300 bg-white text-slate-800 px-3 py-2 text-xs font-medium hover:bg-slate-50 transition-colors"
                >
                  <MessageSquarePlus className="h-3.5 w-3.5" />
                  Log Case Outcome
                </button>
              </div>
              <p className="text-[10px] text-slate-400">{detail.score_disclaimer}</p>
            </>
          )}
        </div>
      </div>
    </div>
  );
};
