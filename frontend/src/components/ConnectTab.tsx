import React, { useCallback, useEffect, useState } from 'react';
import { Clock, GitBranch, Info, Search } from 'lucide-react';
import { api } from '../api/client';
import type { GraphEdge, GraphNode, SubgraphResponse, WindowKey } from '../types';
import { NetworkGraphCanvas } from './NetworkGraphCanvas';

interface ConnectTabProps {
  windowKey: WindowKey;
  query: { tx_id?: string; account_id?: string; report_id?: string } | null;
  onQueryChange: (q: { tx_id?: string; account_id?: string; report_id?: string }) => void;
}

export const ConnectTab: React.FC<ConnectTabProps> = ({ windowKey, query, onQueryChange }) => {
  const [hops, setHops] = useState<number>(2);
  const [layoutName, setLayoutName] = useState<'cose' | 'breadthfirst' | 'concentric'>('cose');
  const [manualInput, setManualInput] = useState('');
  const [subgraph, setSubgraph] = useState<SubgraphResponse | null>(null);
  const [selectedNode, setSelectedNode] = useState<GraphNode | null>(null);
  const [selectedEdge, setSelectedEdge] = useState<GraphEdge | null>(null);
  const [loading, setLoading] = useState(false);

  const handleSelectNode = useCallback((node: GraphNode) => {
    setSelectedNode(node);
    setSelectedEdge(null);
  }, []);

  const handleSelectEdge = useCallback((edge: GraphEdge) => {
    setSelectedEdge(edge);
    setSelectedNode(null);
  }, []);

  useEffect(() => {
    let active = true;
    setLoading(true);
    const params = query && (query.tx_id || query.account_id || query.report_id)
      ? { ...query, hops, window: windowKey }
      : { report_id: windowKey === 'scenario_b' ? 'RPT-024' : undefined, hops, window: windowKey };

    api
      .getSubgraph(params)
      .then((res) => {
        if (!active) return;
        setSubgraph(res);
        setSelectedNode(null);
        setSelectedEdge(null);
      })
      .finally(() => active && setLoading(false));
    return () => {
      active = false;
    };
  }, [query, hops, windowKey]);

  const submitManual = (e: React.FormEvent) => {
    e.preventDefault();
    const v = manualInput.trim().toUpperCase();
    if (!v) return;
    if (v.startsWith('TX-')) onQueryChange({ tx_id: v });
    else if (v.startsWith('RPT-')) onQueryChange({ report_id: v });
    else onQueryChange({ account_id: v });
  };

  return (
    <div className="space-y-4">
      {/* Controls Bar */}
      <div className="card p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => onQueryChange({ report_id: 'RPT-024' })}
            className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition-colors ${
              subgraph?.query_id === 'RPT-024'
                ? 'bg-red-600 text-white border-red-600'
                : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-50'
            }`}
          >
            Report #024 (GRP-024)
          </button>
          <button
            type="button"
            onClick={() => onQueryChange({ report_id: 'RPT-025' })}
            className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition-colors ${
              subgraph?.query_id === 'RPT-025'
                ? 'bg-blue-700 text-white border-blue-700'
                : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-50'
            }`}
          >
            Report #025 (GRP-025)
          </button>

          <form onSubmit={submitManual} className="flex items-center gap-1.5">
            <div className="relative">
              <Search className="h-3.5 w-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={manualInput}
                onChange={(e) => setManualInput(e.target.value)}
                placeholder="TX-..., ACC-..., or RPT-..."
                className="pl-8 pr-3 py-1.5 text-xs rounded-lg border border-slate-300 w-44 focus:outline-none focus:ring-2 focus:ring-blue-500/30"
              />
            </div>
            <button
              type="submit"
              className="px-2.5 py-1.5 text-xs font-medium rounded-lg bg-slate-800 text-white hover:bg-slate-700"
            >
              Load
            </button>
          </form>
        </div>

        <div className="flex items-center gap-2 text-xs">
          <span className="text-slate-500">Hops:</span>
          {[1, 2].map((h) => (
            <button
              key={h}
              type="button"
              onClick={() => setHops(h)}
              className={`px-2.5 py-1 rounded-md border font-medium ${
                hops === h ? 'bg-aegis-navy text-white border-aegis-navy' : 'bg-white text-slate-600 border-slate-300'
              }`}
            >
              {h}-hop
            </button>
          ))}
          <select
            value={layoutName}
            onChange={(e) => setLayoutName(e.target.value as 'cose' | 'breadthfirst' | 'concentric')}
            className="ml-2 rounded-md border border-slate-300 bg-white px-2 py-1 text-xs"
          >
            <option value="cose">Force layout</option>
            <option value="breadthfirst">Directed flow</option>
            <option value="concentric">Concentric</option>
          </select>
        </div>
      </div>

      {/* Direct vs Inferred Banner */}
      {subgraph && (
        <div className="rounded-lg bg-amber-50 border border-amber-200 px-4 py-2 flex items-start gap-2 text-xs text-amber-900">
          <Info className="h-4 w-4 text-amber-700 shrink-0 mt-0.5" />
          <span>{subgraph.uncertainty_banner}</span>
        </div>
      )}

      {/* Graph Canvas + Inspector */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
        <div className="card p-4 xl:col-span-8 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-semibold text-slate-900 flex items-center gap-2">
              <GitBranch className="h-4 w-4 text-blue-700" />
              CONNECT: Temporal Investigation Graph ({subgraph?.query_id || 'Loading'})
            </h2>
            {subgraph && (
              <div className="flex flex-wrap gap-3 text-[11px] text-slate-600 tabular-nums">
                <span>
                  <strong>{subgraph.stats.node_count}</strong> nodes
                </span>
                <span>
                  <strong>{subgraph.stats.direct_observed_edges}</strong> direct edges
                </span>
                <span className="text-amber-700">
                  <strong>{subgraph.stats.inferred_association_edges}</strong> inferred edges
                </span>
                <span className="text-red-700">
                  <strong>{subgraph.stats.rapid_onward_events}</strong> rapid onward
                </span>
              </div>
            )}
          </div>

          {loading || !subgraph ? (
            <div className="h-[430px] flex items-center justify-center text-sm text-slate-400">
              Reconstructing temporal financial network…
            </div>
          ) : (
            <NetworkGraphCanvas
              nodes={subgraph.nodes}
              edges={subgraph.edges}
              layoutName={layoutName}
              onSelectNode={handleSelectNode}
              onSelectEdge={handleSelectEdge}
              height={430}
            />
          )}
        </div>

        {/* Selected Node / Edge Evidence Card */}
        <div className="card p-5 xl:col-span-4 space-y-3">
          <h3 className="text-sm font-semibold text-slate-900">Entity / Relationship Inspector</h3>
          {selectedNode && (
            <div className="space-y-3 text-xs">
              <div className="flex items-center justify-between">
                <span className="font-mono font-bold text-sm text-slate-900">{selectedNode.id}</span>
                <span className="rounded-full bg-slate-100 text-slate-700 px-2 py-0.5 text-[10px] font-semibold uppercase">
                  {selectedNode.node_type}
                </span>
              </div>
              <div className="grid grid-cols-2 gap-2">
                <div className="rounded-lg border border-slate-200 p-2">
                  <div className="text-[10px] text-slate-500">Network Change D_i</div>
                  <div className="font-mono font-bold text-sm text-blue-900">
                    {selectedNode.change_score.toFixed(2)}
                  </div>
                </div>
                <div className="rounded-lg border border-slate-200 p-2">
                  <div className="text-[10px] text-slate-500">Max Tx Risk</div>
                  <div className="font-mono font-bold text-sm text-amber-700">
                    {selectedNode.risk_score.toFixed(2)}
                  </div>
                </div>
              </div>
              {selectedNode.subgroup && (
                <div className="rounded-md bg-red-50 border border-red-200 px-2.5 py-1.5 text-red-800 text-[11px]">
                  Subgroup: <strong>{selectedNode.subgroup.replace(/_/g, ' ')}</strong>
                </div>
              )}
              <div className="bg-slate-50 border border-slate-200 rounded-lg p-3 space-y-1">
                {Object.entries(selectedNode.metadata).map(([k, v]) => (
                  <div key={k} className="flex justify-between gap-2 text-[11px]">
                    <span className="text-slate-500">{k.replace(/_/g, ' ')}</span>
                    <span className="font-medium text-slate-800 text-right">{String(v)}</span>
                  </div>
                ))}
              </div>
              {selectedNode.node_type === 'account' && (
                <button
                  type="button"
                  onClick={() => onQueryChange({ account_id: selectedNode.id })}
                  className="w-full rounded-lg border border-slate-300 bg-white hover:bg-slate-50 py-1.5 text-xs font-medium text-slate-700"
                >
                  Re-center graph on {selectedNode.id}
                </button>
              )}
            </div>
          )}

          {selectedEdge && (
            <div className="space-y-3 text-xs">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-slate-900">{selectedEdge.relation_type.replace('_', ' ')}</span>
                <span
                  className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                    selectedEdge.evidence_type === 'direct_observed'
                      ? 'bg-emerald-100 text-emerald-800'
                      : 'bg-amber-100 text-amber-800'
                  }`}
                >
                  {selectedEdge.evidence_type === 'direct_observed' ? 'Direct Observed' : 'Inferred Association'}
                </span>
              </div>
              <div className="font-mono text-[11px] bg-slate-50 border border-slate-200 rounded-lg p-3">
                {selectedEdge.source} → {selectedEdge.target}
                {selectedEdge.tx_id && <div className="text-slate-500 mt-1">Record: {selectedEdge.tx_id}</div>}
                {selectedEdge.amount !== null && (
                  <div className="font-bold text-slate-900 mt-1">
                    ₹{selectedEdge.amount.toLocaleString('en-IN')}
                  </div>
                )}
                {selectedEdge.timestamp && (
                  <div className="text-slate-500 mt-1">{new Date(selectedEdge.timestamp).toLocaleString()}</div>
                )}
              </div>
              {selectedEdge.uncertainty_note && (
                <div className="rounded-lg bg-amber-50 border border-amber-200 p-3 text-[11px] text-amber-900">
                  <strong>Uncertainty caveat:</strong> {selectedEdge.uncertainty_note}
                </div>
              )}
            </div>
          )}

          {!selectedNode && !selectedEdge && (
            <div className="py-8 text-center text-xs text-slate-400">
              Click any node or edge in the Cytoscape network canvas to inspect its source record and evidence status.
            </div>
          )}
        </div>
      </div>

      {/* Synchronized Chronological Event Timeline */}
      {subgraph && (
        <div className="card overflow-hidden">
          <div className="px-5 py-3.5 border-b border-slate-200 flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-2">
              <Clock className="h-4 w-4 text-slate-600" />
              Chronological Event Timeline ({subgraph.timeline.length} events)
            </h3>
            <span className="text-xs text-slate-500 tabular-nums">
              Total volume: ₹{subgraph.stats.total_volume_inr.toLocaleString('en-IN', { maximumFractionDigits: 0 })}
            </span>
          </div>
          <div className="overflow-x-auto max-h-[340px] overflow-y-auto">
            <table className="w-full text-xs text-left">
              <thead className="bg-slate-50 text-slate-500 border-b border-slate-200 sticky top-0">
                <tr>
                  <th className="py-2 px-4 font-medium">Timestamp</th>
                  <th className="py-2 px-4 font-medium">TX ID</th>
                  <th className="py-2 px-4 font-medium">From → To</th>
                  <th className="py-2 px-4 font-medium text-right">Amount</th>
                  <th className="py-2 px-4 font-medium text-right">Tx Risk</th>
                  <th className="py-2 px-4 font-medium">Evidence Note</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {subgraph.timeline.map((ev) => (
                  <tr key={ev.event_id} className="hover:bg-slate-50">
                    <td className="py-2 px-4 whitespace-nowrap text-slate-600 tabular-nums">
                      <span className="font-medium text-slate-800">Day {ev.day_index}</span> •{' '}
                      {new Date(ev.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                    </td>
                    <td className="py-2 px-4 font-mono font-medium text-slate-900">{ev.tx_id}</td>
                    <td className="py-2 px-4 font-mono text-[11px]">
                      {ev.sender_account_id} <span className="text-slate-400">→</span> {ev.receiver_id}
                    </td>
                    <td className="py-2 px-4 text-right font-mono tabular-nums">
                      ₹{ev.amount.toLocaleString('en-IN', { maximumFractionDigits: 0 })}
                    </td>
                    <td className="py-2 px-4 text-right font-mono tabular-nums">
                      <span className={ev.risk_score >= 0.50 ? 'text-red-700 font-semibold' : 'text-slate-600'}>
                        {ev.risk_score.toFixed(2)}
                      </span>
                    </td>
                    <td className="py-2 px-4 text-slate-600">
                      <div className="flex flex-wrap items-center gap-1.5">
                        {ev.is_rapid_onward && (
                          <span className="rounded bg-red-100 text-red-800 px-1.5 py-0.5 text-[10px] font-semibold">
                            Rapid
                          </span>
                        )}
                        {ev.is_new_beneficiary && (
                          <span className="rounded bg-teal-100 text-teal-800 px-1.5 py-0.5 text-[10px] font-semibold">
                            New Ben
                          </span>
                        )}
                        <span>{ev.note}</span>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};
