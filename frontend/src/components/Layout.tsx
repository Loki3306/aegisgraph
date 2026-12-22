import React from 'react';
import {
  Activity,
  ClipboardCheck,
  GitBranch,
  LayoutDashboard,
  ShieldAlert,
  ShieldCheck,
} from 'lucide-react';
import type { TabKey, WindowKey } from '../types';

interface LayoutProps {
  activeTab: TabKey;
  onTabChange: (tab: TabKey) => void;
  activeWindow: WindowKey;
  onWindowChange: (win: WindowKey) => void;
  openCasesCount?: number;
  activeReportsCount?: number;
  children: React.ReactNode;
}

const NAV_ITEMS: Array<{ key: TabKey; label: string; sub: string; icon: React.ComponentType<{ className?: string }> }> = [
  { key: 'overview', label: 'Overview', sub: 'Prioritisation Matrix', icon: LayoutDashboard },
  { key: 'detect', label: 'DETECT', sub: 'Risk & SHAP', icon: ShieldAlert },
  { key: 'connect', label: 'CONNECT', sub: 'Temporal Graph', icon: GitBranch },
  { key: 'monitor', label: 'MONITOR', sub: 'Drift Attribution', icon: Activity },
  { key: 'feedback', label: 'FEEDBACK', sub: 'Cases & Experiments', icon: ClipboardCheck },
];

export const Layout: React.FC<LayoutProps> = ({
  activeTab,
  onTabChange,
  activeWindow,
  onWindowChange,
  openCasesCount = 0,
  activeReportsCount = 0,
  children,
}) => {
  return (
    <div className="min-h-screen flex flex-col bg-aegis-canvas">
      {/* Command Header */}
      <header className="bg-aegis-navy text-white border-b border-slate-800 sticky top-0 z-30">
        <div className="max-w-[1440px] mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <div className="h-9 w-9 rounded-lg bg-gradient-to-br from-blue-500 to-teal-400 flex items-center justify-center shadow-inner shrink-0">
              <ShieldCheck className="h-5 w-5 text-white" />
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <span className="font-semibold tracking-tight text-base">AegisGraph</span>
                <span className="hidden md:inline-flex items-center rounded-full bg-slate-800 border border-slate-700 px-2 py-0.5 text-[10px] font-medium text-teal-300">
                  Graph-Aware Drift Attribution
                </span>
              </div>
              <p className="text-[11px] text-slate-400 truncate">
                Temporal Financial Crime Intelligence • Evidence-Led Investigator Workspace
              </p>
            </div>
          </div>

          {/* Scenario / Window Switcher */}
          <div className="flex items-center bg-slate-900 border border-slate-700 rounded-lg p-1 shrink-0">
            <button
              type="button"
              onClick={() => onWindowChange('scenario_a')}
              className={`px-3 py-1.5 rounded-md text-xs font-medium transition-all ${
                activeWindow === 'scenario_a'
                  ? 'bg-teal-600 text-white shadow'
                  : 'text-slate-300 hover:text-white'
              }`}
            >
              Scenario A: Seasonal
            </button>
            <button
              type="button"
              onClick={() => onWindowChange('scenario_b')}
              className={`px-3 py-1.5 rounded-md text-xs font-medium transition-all ${
                activeWindow === 'scenario_b'
                  ? 'bg-red-600 text-white shadow'
                  : 'text-slate-300 hover:text-white'
              }`}
            >
              Scenario B: Network
            </button>
          </div>
        </div>

        {/* Navigation Strip */}
        <div className="bg-aegis-slate border-t border-slate-800/80">
          <div className="max-w-[1440px] mx-auto px-4 sm:px-6 flex items-center gap-1 overflow-x-auto">
            {NAV_ITEMS.map(({ key, label, sub, icon: Icon }) => {
              const active = activeTab === key;
              return (
                <button
                  key={key}
                  type="button"
                  onClick={() => onTabChange(key)}
                  className={`relative flex items-center gap-2.5 px-4 py-2.5 text-left transition-colors whitespace-nowrap border-b-2 ${
                    active
                      ? 'border-blue-400 text-white bg-white/5'
                      : 'border-transparent text-slate-400 hover:text-slate-200 hover:bg-white/[0.02]'
                  }`}
                >
                  <Icon className="h-4 w-4 shrink-0" />
                  <span className="flex flex-col leading-tight">
                    <span className="text-xs font-semibold tracking-wide flex items-center gap-1.5">
                      {label}
                      {key === 'monitor' && activeReportsCount > 0 && (
                        <span className="inline-flex items-center justify-center rounded-full bg-red-500/90 text-white text-[10px] px-1.5 py-0.2 font-bold">
                          {activeReportsCount}
                        </span>
                      )}
                      {key === 'feedback' && openCasesCount > 0 && (
                        <span className="inline-flex items-center justify-center rounded-full bg-amber-500/90 text-slate-950 text-[10px] px-1.5 py-0.2 font-bold">
                          {openCasesCount}
                        </span>
                      )}
                    </span>
                    <span className="text-[10px] text-slate-400">{sub}</span>
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      </header>

      {/* Non-verdict governance notice */}
      <div className="bg-amber-50 border-b border-amber-200/80">
        <div className="max-w-[1440px] mx-auto px-4 sm:px-6 py-1.5 flex items-center gap-2 text-[11px] text-amber-900">
          <span className="inline-flex h-1.5 w-1.5 rounded-full bg-amber-600 shrink-0" />
          <span>
            <strong>Human-in-the-loop governance:</strong> Anomaly scores, graph links, and drift attribution signals
            prioritise investigator review — they are <em>not</em> proof of financial crime and trigger no automated
            account actions or retraining.
          </span>
        </div>
      </div>

      {/* Main Content */}
      <main className="flex-1 max-w-[1440px] w-full mx-auto px-4 sm:px-6 py-5">
        {children}
      </main>
    </div>
  );
};
