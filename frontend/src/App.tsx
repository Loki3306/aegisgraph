import React, { useCallback, useEffect, useState } from 'react';
import { api } from './api/client';
import { ConnectTab } from './components/ConnectTab';
import { DetectTab } from './components/DetectTab';
import { FeedbackExperimentsTab, PrefillCaseDraft } from './components/FeedbackExperimentsTab';
import { Layout } from './components/Layout';
import { MonitorTab } from './components/MonitorTab';
import { OverviewTab } from './components/OverviewTab';
import type {
  DriftReport,
  OverviewResponse,
  QuadrantType,
  TabKey,
  TransactionDetail,
  WindowKey,
} from './types';

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<TabKey>('overview');
  const [activeWindow, setActiveWindow] = useState<WindowKey>('scenario_b');
  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Cross-tab navigation context
  const [detectQuadrant, setDetectQuadrant] = useState<QuadrantType | ''>('');
  const [detectTxId, setDetectTxId] = useState<string | null>(null);
  const [connectQuery, setConnectQuery] = useState<{ tx_id?: string; account_id?: string; report_id?: string } | null>(
    null
  );
  const [draftCase, setDraftCase] = useState<PrefillCaseDraft | null>(null);

  const refreshOverview = useCallback((win: WindowKey) => {
    setError(null);
    api
      .getOverview(win)
      .then((res) => setOverview(res))
      .catch((err: Error) => setError(err.message));
  }, []);

  useEffect(() => {
    refreshOverview(activeWindow);
  }, [activeWindow, refreshOverview]);

  const handleWindowChange = (win: WindowKey) => {
    setActiveWindow(win);
    setDetectQuadrant('');
    setDetectTxId(null);
    setConnectQuery(win === 'scenario_b' ? { report_id: 'RPT-024' } : null);
  };

  const handleFilterQuadrant = (q: QuadrantType) => {
    setDetectQuadrant(q);
    setDetectTxId(null);
    setActiveTab('detect');
  };

  const handleInspectTxInDetect = (txId: string) => {
    setDetectTxId(txId);
    setDetectQuadrant('');
    setActiveTab('detect');
  };

  const handleInspectTxInGraph = (txId: string) => {
    setConnectQuery({ tx_id: txId });
    setActiveTab('connect');
  };

  const handleInspectReportInGraph = (reportId: string) => {
    setConnectQuery({ report_id: reportId });
    setActiveTab('connect');
  };

  const handleLogTxCase = (detail: TransactionDetail) => {
    setDraftCase({
      drift_report_id: detail.drift_report_id,
      related_transaction_ids: [detail.transaction_id],
      related_entity_ids: [detail.sender_account_id, detail.receiver_id],
      evidence_references: [`Risk score ${detail.risk_score.toFixed(2)}`, ...detail.triggered_rules],
      notes: `Escalated from DETECT queue for ${detail.transaction_id} (INR ${detail.amount.toLocaleString('en-IN')}).`,
      prioritisation_quadrant: detail.quadrant,
    });
    setActiveTab('feedback');
  };

  const handleEscalateReport = (report: DriftReport) => {
    setDraftCase({
      drift_report_id: report.report_id,
      related_transaction_ids: report.transaction_ids.slice(0, 10),
      related_entity_ids: report.account_ids,
      evidence_references: [report.title, `${report.subgroups_count} connected subgroups`, `${report.new_beneficiaries_count} new beneficiaries`],
      notes: `${report.title}: ${report.summary} Pending human investigation review.`,
      prioritisation_quadrant: 'priority_review',
    });
    setActiveTab('feedback');
  };

  return (
    <Layout
      activeTab={activeTab}
      onTabChange={setActiveTab}
      activeWindow={activeWindow}
      onWindowChange={handleWindowChange}
      openCasesCount={overview?.open_cases_count}
      activeReportsCount={overview?.active_change_reports}
    >
      {error && (
        <div className="mb-4 rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-900">
          <strong>Backend connection error:</strong> {error}. Make sure the FastAPI server is running on port 8000.
        </div>
      )}

      {activeTab === 'overview' && overview && (
        <OverviewTab
          data={overview}
          onNavigateTab={setActiveTab}
          onFilterQuadrant={handleFilterQuadrant}
          onInspectReport={handleInspectReportInGraph}
          onInspectTx={handleInspectTxInDetect}
          onWindowChange={handleWindowChange}
        />
      )}

      {activeTab === 'overview' && !overview && !error && (
        <div className="card p-12 text-center text-sm text-slate-400">
          Loading AegisGraph intelligence snapshot…
        </div>
      )}

      {activeTab === 'detect' && (
        <DetectTab
          windowKey={activeWindow}
          initialQuadrant={detectQuadrant}
          initialTxId={detectTxId}
          onInspectInGraph={handleInspectTxInGraph}
          onLogCase={handleLogTxCase}
        />
      )}

      {activeTab === 'connect' && (
        <ConnectTab windowKey={activeWindow} query={connectQuery} onQueryChange={setConnectQuery} />
      )}

      {activeTab === 'monitor' && (
        <MonitorTab
          windowKey={activeWindow}
          onWindowChange={handleWindowChange}
          onInspectReport={handleInspectReportInGraph}
          onEscalateReport={handleEscalateReport}
        />
      )}

      {activeTab === 'feedback' && (
        <FeedbackExperimentsTab
          draftCase={draftCase}
          onClearDraft={() => setDraftCase(null)}
          onCasesChanged={() => refreshOverview(activeWindow)}
        />
      )}
    </Layout>
  );
};

export default App;
