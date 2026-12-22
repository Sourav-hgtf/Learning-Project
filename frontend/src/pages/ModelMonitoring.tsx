import React, { useState } from 'react';
import { useQuery, useMutation } from '@tanstack/react-query';
import {
  getMonitoringStatus,
  getMonitoringHistory,
  runMonitoringScan,
  getPerformanceMonitoring,
  getPerformanceHistory,
  runPerformanceScan,
  getDataQualityReport,
  getModelMetrics,
  getOperationalMetrics,
  getAuditEvents,
  FeatureDriftDetail,
  AuditEvent,
} from '../api/monitoring';
import { getActiveModelInfo } from '../api/monitoring';
import { StatusBadge } from '../components/common/StatusBadge';
import {
  Activity,
  Play,
  CheckCircle2,
  AlertTriangle,
  RefreshCw,
  Sliders,
  BarChart2,
  X,
  Clock,
  ShieldCheck,
  Award,
  Layers,
  HelpCircle,
  Database,
  FileCheck,
  AlertCircle,
  TrendingDown,
  TrendingUp,
  Eye,
  Filter,
  Cpu,
  Zap,
  Server,
} from 'lucide-react';
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, Legend } from 'recharts';

interface ModelMonitoringProps {
  currentRole: string;
}

export const ModelMonitoring: React.FC<ModelMonitoringProps> = ({ currentRole }) => {
  const [activeTab, setActiveTab] = useState<'performance' | 'drift' | 'quality' | 'operations'>('performance');
  const [selectedFeature, setSelectedFeature] = useState<FeatureDriftDetail | null>(null);
  const [auditEventTypeFilter, setAuditEventTypeFilter] = useState<string>('');
  const [auditStatusFilter, setAuditStatusFilter] = useState<string>('');

  // Task 9 Performance Monitoring Queries
  const { data: perfData, isLoading: loadingPerf, refetch: refetchPerf } = useQuery({
    queryKey: ['monitoring-performance'],
    queryFn: getPerformanceMonitoring,
  });

  const { data: perfHistoryData, refetch: refetchPerfHistory } = useQuery({
    queryKey: ['monitoring-performance-history'],
    queryFn: getPerformanceHistory,
  });

  const perfMutation = useMutation({
    mutationFn: runPerformanceScan,
    onSuccess: () => {
      refetchPerf();
      refetchPerfHistory();
    },
  });

  // Task 8 Data Drift Queries
  const { data: driftData, isLoading: loadingDrift, refetch: refetchDrift } = useQuery({
    queryKey: ['monitoring-status'],
    queryFn: getMonitoringStatus,
  });

  const { data: driftHistoryData, refetch: refetchDriftHistory } = useQuery({
    queryKey: ['monitoring-history'],
    queryFn: getMonitoringHistory,
  });

  const driftMutation = useMutation({
    mutationFn: runMonitoringScan,
    onSuccess: () => {
      refetchDrift();
      refetchDriftHistory();
    },
  });

  // Task 11 Data Quality Query
  const { data: qualityData, isLoading: loadingQuality, refetch: refetchQuality } = useQuery({
    queryKey: ['data-quality-report'],
    queryFn: getDataQualityReport,
  });

  const { data: metricsData } = useQuery({
    queryKey: ['model-metrics'],
    queryFn: getModelMetrics,
  });

  // Task 12 Observability Queries (lazy — only loaded when tab is active)
  const { data: opsMetrics, isLoading: loadingOps, refetch: refetchOps } = useQuery({
    queryKey: ['operational-metrics'],
    queryFn: getOperationalMetrics,
    enabled: activeTab === 'operations',
    refetchInterval: activeTab === 'operations' ? 15000 : false,
  });

  const { data: auditData, isLoading: loadingAudit, refetch: refetchAudit } = useQuery({
    queryKey: ['audit-events', auditEventTypeFilter, auditStatusFilter],
    queryFn: () => getAuditEvents({
      limit: 50,
      event_type: auditEventTypeFilter || undefined,
      status: auditStatusFilter || undefined,
    }),
    enabled: activeTab === 'operations',
  });

  const { data: activeModelData } = useQuery({
    queryKey: ['active-model-info'],
    queryFn: getActiveModelInfo,
  });

  if (loadingPerf || loadingDrift || loadingQuality || !perfData || !driftData || !qualityData) {
    return (
      <div className="p-16 text-center text-gray-400 flex flex-col items-center justify-center space-y-4">
        <RefreshCw className="w-8 h-8 text-[#F5A623] animate-spin" />
        <span className="text-sm font-semibold text-gray-300">
          Loading production monitoring, data drift, and data quality intelligence...
        </span>
      </div>
    );
  }

  const canTrigger = ['Admin', 'Analyst'].includes(currentRole);
  const m = perfData.metrics;
  const b = perfData.baseline;
  const cm = perfData.confusion_matrix;
  const d = perfData.deltas;
  const predStats = perfData.prediction_statistics;
  const offlineEval = perfData.offline_evaluation;
  const fmtPct = (v: number | null | undefined, digits = 1) =>
    v != null ? `${(v * 100).toFixed(digits)}%` : 'Not evaluated';

  return (
    <div className="p-8 space-y-8 max-w-7xl mx-auto">
      {/* Header & Sub-Navigation Tabs */}
      <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white flex items-center space-x-2">
            <Activity className="w-6 h-6 text-[#F5A623]" />
            <span>Model Health & Data Intelligence</span>
          </h1>
          <p className="text-xs text-gray-400 mt-1">
            Production classification performance, statistical feature drift, and pre-inference data quality validation.
          </p>
        </div>

        {/* Tab Switcher */}
        <div className="flex items-center space-x-3">
          <div className="flex bg-[#151821] p-1 rounded-xl border border-[#272B36] text-xs font-semibold">
            <button
              onClick={() => setActiveTab('performance')}
              className={`px-4 py-2 rounded-lg transition ${
                activeTab === 'performance' ? 'bg-[#F5A623] text-black font-bold shadow' : 'text-gray-400 hover:text-white'
              }`}
            >
              Model Performance
            </button>
            <button
              onClick={() => setActiveTab('drift')}
              className={`px-4 py-2 rounded-lg transition ${
                activeTab === 'drift' ? 'bg-[#F5A623] text-black font-bold shadow' : 'text-gray-400 hover:text-white'
              }`}
            >
              Data Drift Intelligence
            </button>
            <button
              onClick={() => setActiveTab('quality')}
              className={`px-4 py-2 rounded-lg transition ${
                activeTab === 'quality' ? 'bg-[#F5A623] text-black font-bold shadow' : 'text-gray-400 hover:text-white'
              }`}
            >
              Data Quality & Validation
            </button>
            <button
              onClick={() => setActiveTab('operations')}
              className={`px-4 py-2 rounded-lg transition ${
                activeTab === 'operations' ? 'bg-[#F5A623] text-black font-bold shadow' : 'text-gray-400 hover:text-white'
              }`}
            >
              Operations
            </button>
          </div>

          {canTrigger && (
            <button
              onClick={() => {
                if (activeTab === 'performance') perfMutation.mutate();
                else if (activeTab === 'drift') driftMutation.mutate();
                else if (activeTab === 'quality') refetchQuality();
                else if (activeTab === 'operations') { refetchOps(); refetchAudit(); }
              }}
              disabled={perfMutation.isPending || driftMutation.isPending}
              className="px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white font-bold text-xs flex items-center space-x-2 shadow-lg shadow-emerald-600/20 transition disabled:opacity-50"
            >
              {perfMutation.isPending || driftMutation.isPending ? (
                <RefreshCw className="w-4 h-4 animate-spin" />
              ) : (
                <Play className="w-4 h-4 fill-current" />
              )}
              <span>
                {activeTab === 'performance'
                  ? 'Run Performance Evaluation'
                  : activeTab === 'drift'
                  ? 'Run Drift Scan'
                  : activeTab === 'quality'
                  ? 'Re-audit Data Quality'
                  : 'Refresh Metrics'}
              </span>
            </button>
          )}
        </div>
      </div>

      {/* TAB 1: MODEL PERFORMANCE & QUALITY (TASK 9) */}
      {activeTab === 'performance' && (
        <div className="space-y-8">
          {/* Health Status & 6 KPI Cards Grid */}
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-6 gap-4">
            <div className="dark-card p-5 space-y-2 border-[#272B36]">
              <span className="text-xs font-semibold text-gray-400">Model Health</span>
              <div className="pt-1">
                <StatusBadge status={perfData.status} size="md" />
              </div>
            </div>

            <div className="dark-card p-5 space-y-2 border-[#272B36]">
              <span className="text-xs font-semibold text-gray-400">Precision (Prod)</span>
              <div className="text-2xl font-extrabold text-white">{fmtPct(m?.precision)}</div>
              <span className="text-[10px] text-gray-500">Offline Baseline: {fmtPct(b?.precision)}</span>
            </div>

            <div className="dark-card p-5 space-y-2 border-[#272B36]">
              <span className="text-xs font-semibold text-gray-400">Recall (Prod)</span>
              <div className="text-2xl font-extrabold text-emerald-400">{fmtPct(m?.recall)}</div>
              <span className="text-[10px] text-gray-500">Offline Baseline: {fmtPct(b?.recall)}</span>
            </div>

            <div className="dark-card p-5 space-y-2 border-[#272B36]">
              <span className="text-xs font-semibold text-gray-400">F1 Score (Prod)</span>
              <div className="text-2xl font-extrabold text-[#F5A623]">{fmtPct(m?.f1)}</div>
              <span className="text-[10px] text-gray-500">Offline Baseline: {fmtPct(b?.f1)}</span>
            </div>

            <div className="dark-card p-5 space-y-2 border-[#272B36]">
              <span className="text-xs font-semibold text-gray-400">ROC-AUC (Prod)</span>
              <div className="text-2xl font-extrabold text-blue-400">{fmtPct(m?.roc_auc)}</div>
              <span className="text-[10px] text-gray-500">Offline Baseline: {fmtPct(b?.roc_auc)}</span>
            </div>

            <div className="dark-card p-5 space-y-2 border-[#272B36]">
              <span className="text-xs font-semibold text-gray-400">Decision Threshold</span>
              <div className="text-2xl font-extrabold text-white">{((perfData.threshold ?? 0.5) * 100).toFixed(0)}%</div>
              <span className="text-[10px] text-gray-500">Configured Cutoff</span>
            </div>
          </div>

          {/* Actionable Performance Alert Banner */}
          <div className="dark-card p-6 border-[#F5A623]/30 bg-[#151821] space-y-3">
            <div className="flex items-center space-x-2">
              <AlertTriangle className={`w-5 h-5 ${perfData.status === 'CRITICAL' ? 'text-red-400' : perfData.status === 'WARNING' ? 'text-amber-400' : 'text-emerald-400'}`} />
              <h3 className="text-sm font-bold text-white uppercase tracking-wider">Performance Recommendation</h3>
            </div>
            <p className="text-xs text-gray-300 font-medium">{perfData.recommended_action}</p>
            <div className="text-[11px] text-gray-500 pt-2 border-t border-[#272B36] flex flex-wrap items-center justify-between gap-2">
              <span>
                Active Model: <strong className="font-mono text-gray-300">{perfData.model_name ?? 'Unavailable'}</strong>{' '}
                (<strong className="font-mono text-[#F5A623]">{perfData.model_version ?? 'Unavailable'}</strong>) |{' '}
                Ground-Truth Sample: <strong className="font-mono text-gray-300">{perfData.sample_count} subscribers</strong>
                {predStats ? (
                  <>
                    {' '}| Production Scored: <strong className="font-mono text-gray-300">{predStats.total_scored_subscribers}</strong>
                    {predStats.predicted_churn_rate_pct != null ? ` (${predStats.predicted_churn_rate_pct}% predicted churn)` : ''}
                  </>
                ) : null}
                {offlineEval ? ` | Offline Status: ${offlineEval.evaluation_status}` : ''}
              </span>
              <span>{new Date(perfData.timestamp).toLocaleString()}</span>
            </div>
          </div>

          {/* Grid: Confusion Matrix & Baseline Comparison */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
            {/* Confusion Matrix Card */}
            <div className="dark-card p-6 space-y-4">
              <div>
                <h3 className="text-sm font-bold text-white uppercase tracking-wider">Production Confusion Matrix</h3>
                <p className="text-xs text-gray-400 mt-0.5">Real classification outcomes against ground-truth customer records.</p>
              </div>

              {cm ? (
                <div className="grid grid-cols-2 gap-4 pt-2">
                  <div className="bg-[#1A1D24] p-4 rounded-xl border border-[#272B36] text-center space-y-1">
                    <span className="text-xs text-gray-400 font-semibold">True Negatives (TN)</span>
                    <div className="text-2xl font-extrabold text-gray-200">{cm.tn}</div>
                    <p className="text-[10px] text-gray-500">Correct Non-Churn Predictions</p>
                  </div>
                  <div className="bg-[#1A1D24] p-4 rounded-xl border border-[#272B36] text-center space-y-1">
                    <span className="text-xs text-gray-400 font-semibold">False Positives (FP)</span>
                    <div className="text-2xl font-extrabold text-amber-400">{cm.fp}</div>
                    <p className="text-[10px] text-gray-500">False Alarm / Over-retention</p>
                  </div>
                  <div className="bg-[#1A1D24] p-4 rounded-xl border border-[#272B36] text-center space-y-1">
                    <span className="text-xs text-gray-400 font-semibold">False Negatives (FN)</span>
                    <div className="text-2xl font-extrabold text-red-400">{cm.fn}</div>
                    <p className="text-[10px] text-gray-500">Missed Churn Risk Subscriber</p>
                  </div>
                  <div className="bg-[#1A1D24] p-4 rounded-xl border border-[#272B36] text-center space-y-1">
                    <span className="text-xs text-gray-400 font-semibold">True Positives (TP)</span>
                    <div className="text-2xl font-extrabold text-emerald-400">{cm.tp}</div>
                    <p className="text-[10px] text-gray-500">Saved At-Risk Subscriber</p>
                  </div>
                </div>
              ) : (
                <div className="p-8 text-center text-gray-500 text-xs">
                  Ground-truth labels unavailable for confusion matrix computation.
                </div>
              )}
            </div>

            {/* Baseline vs Current Metrics Comparison Table */}
            <div className="dark-card p-6 space-y-4">
              <div>
                <h3 className="text-sm font-bold text-white uppercase tracking-wider">Baseline vs Production Metrics</h3>
                <p className="text-xs text-gray-400 mt-0.5">Model Registry baseline evaluation comparison.</p>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-[#1A1D24] text-gray-400 uppercase text-[10px]">
                    <tr>
                      <th className="p-3">Metric</th>
                      <th className="p-3">Baseline</th>
                      <th className="p-3">Production</th>
                      <th className="p-3">Delta</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#272B36]">
                    {[
                      { name: 'Precision', base: b?.precision, curr: m?.precision, delta: d?.precision_delta },
                      { name: 'Recall', base: b?.recall, curr: m?.recall, delta: d?.recall_delta },
                      { name: 'F1 Score', base: b?.f1, curr: m?.f1, delta: d?.f1_delta },
                      { name: 'ROC-AUC', base: b?.roc_auc, curr: m?.roc_auc, delta: d?.roc_auc_delta },
                      { name: 'PR-AUC', base: b?.pr_auc, curr: m?.pr_auc, delta: d?.pr_auc_delta },
                    ].map((row) => (
                      <tr key={row.name}>
                        <td className="p-3 font-semibold text-white">{row.name}</td>
                        <td className="p-3 font-mono text-gray-400">{fmtPct(row.base, 2)}</td>
                        <td className="p-3 font-mono text-white">{fmtPct(row.curr, 2)}</td>
                        <td className="p-3 font-mono font-bold">
                          {row.delta != null ? (
                            <span className={row.delta >= 0 ? 'text-emerald-400' : 'text-red-400'}>
                              {row.delta >= 0 ? `+${(row.delta * 100).toFixed(2)}%` : `${(row.delta * 100).toFixed(2)}%`}
                            </span>
                          ) : (
                            'Not evaluated'
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          {/* Performance Audit History */}
          <div className="dark-card p-6 space-y-4">
            <h3 className="text-sm font-bold text-white uppercase tracking-wider flex items-center space-x-2">
              <Clock className="w-4 h-4 text-[#F5A623]" />
              <span>Performance Evaluation Audit Log</span>
            </h3>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-[#1A1D24] text-gray-400 uppercase text-[10px]">
                  <tr>
                    <th className="p-3">Run ID</th>
                    <th className="p-3">Timestamp</th>
                    <th className="p-3">Model Version</th>
                    <th className="p-3">Health Status</th>
                    <th className="p-3">Precision</th>
                    <th className="p-3">Recall</th>
                    <th className="p-3">F1 Score</th>
                    <th className="p-3">ROC-AUC</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#272B36]">
                  {(perfHistoryData || []).map((h) => (
                    <tr key={h.performance_id} className="hover:bg-[#1A1D24]/50 transition">
                      <td className="p-3 font-mono font-bold text-white">{h.performance_id}</td>
                      <td className="p-3 text-gray-400">{new Date(h.timestamp).toLocaleString()}</td>
                      <td className="p-3 font-mono text-[#F5A623]">{h.model_version}</td>
                      <td className="p-3">
                        <StatusBadge status={h.status} size="sm" />
                      </td>
                      <td className="p-3 font-mono text-gray-300">{fmtPct(h.precision)}</td>
                      <td className="p-3 font-mono text-gray-300">{fmtPct(h.recall)}</td>
                      <td className="p-3 font-mono font-bold text-white">{fmtPct(h.f1)}</td>
                      <td className="p-3 font-mono text-blue-400">{fmtPct(h.roc_auc)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* TAB 2: DATA DRIFT INTELLIGENCE (TASK 8) */}
      {activeTab === 'drift' && (
        <div className="space-y-8">
          {/* 5 KPI Cards Grid */}
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-5 gap-4">
            <div className="dark-card p-5 space-y-2 border-[#272B36]">
              <span className="text-xs font-semibold text-gray-400">Drift Status</span>
              <div className="pt-1">
                <StatusBadge status={driftData.status} size="md" />
              </div>
            </div>

            <div className="dark-card p-5 space-y-2 border-[#272B36]">
              <span className="text-xs font-semibold text-gray-400">Features Monitored</span>
              <div className="text-2xl font-extrabold text-white">{driftData.features_checked}</div>
              <span className="text-[10px] text-gray-500">Numerical & Categorical</span>
            </div>

            <div className="dark-card p-5 space-y-2 border-[#272B36]">
              <span className="text-xs font-semibold text-gray-400">Features Drifted</span>
              <div className={`text-2xl font-extrabold ${driftData.features_drifted > 0 ? 'text-red-400' : 'text-emerald-400'}`}>
                {driftData.features_drifted}
              </div>
              <span className="text-[10px] text-gray-500">PSI Threshold ≥ 0.10</span>
            </div>

            <div className="dark-card p-5 space-y-2 border-[#272B36]">
              <span className="text-xs font-semibold text-gray-400">Overall Drift Score</span>
              <div className="text-2xl font-extrabold text-[#F5A623]">{driftData.overall_score.toFixed(4)}</div>
              <span className="text-[10px] text-gray-500">Population Stability Index</span>
            </div>

            <div className="dark-card p-5 space-y-2 border-[#272B36]">
              <span className="text-xs font-semibold text-gray-400">Active Model Version</span>
              <div className="text-sm font-mono font-bold text-white truncate">{driftData.model_version ?? 'Unavailable'}</div>
              <span className={`text-[10px] flex items-center mt-1 ${activeModelData?.integrity_verified ? 'text-emerald-400' : 'text-amber-400'}`}>
                <ShieldCheck className="w-3 h-3 mr-1" /> {activeModelData?.integrity_verified ? 'Verified SHA-256' : 'Integrity Unverified'}
              </span>
            </div>
          </div>

          {/* AI Recommendation & Alert Card */}
          <div className="dark-card p-6 border-[#F5A623]/30 bg-[#151821] space-y-3">
            <div className="flex items-center space-x-2">
              <AlertTriangle className={`w-5 h-5 ${driftData.status === 'CRITICAL' ? 'text-red-400' : driftData.status === 'WARNING' ? 'text-amber-400' : 'text-emerald-400'}`} />
              <h3 className="text-sm font-bold text-white uppercase tracking-wider">Actionable Recommendation</h3>
            </div>
            <p className="text-xs text-gray-300 font-medium">{driftData.recommended_action}</p>
            <div className="text-[11px] text-gray-500 pt-2 border-t border-[#272B36] flex items-center justify-between">
              <span>Last Statistical Run ID: <strong className="font-mono text-gray-300">{driftData.monitoring_id}</strong></span>
              <span>{new Date(driftData.timestamp).toLocaleString()}</span>
            </div>
          </div>

          {/* Feature Drift Analysis Table */}
          <div className="dark-card p-6 space-y-4">
            <div className="flex items-center justify-between">
              <div>
                <h2 className="text-sm font-bold text-white uppercase tracking-wider">Feature Drift Statistical Analysis</h2>
                <p className="text-xs text-gray-400 mt-0.5">Real-time baseline vs production inference population distribution metrics.</p>
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-[#1A1D24] text-gray-400 uppercase text-[10px]">
                  <tr>
                    <th className="p-3">Feature Name</th>
                    <th className="p-3">Type</th>
                    <th className="p-3">Baseline Mean</th>
                    <th className="p-3">Current Mean</th>
                    <th className="p-3">PSI Score</th>
                    <th className="p-3">Severity</th>
                    <th className="p-3">Status</th>
                    <th className="p-3 text-right">Inspect</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#272B36]">
                  {driftData.features.map((feat) => (
                    <tr key={feat.name} className="hover:bg-[#1A1D24]/50 transition">
                      <td className="p-3 font-mono font-bold text-white">{feat.name}</td>
                      <td className="p-3 text-gray-400 capitalize">{feat.type}</td>
                      <td className="p-3 font-mono text-gray-300">{feat.baseline_stats.mean ?? 'N/A'}</td>
                      <td className="p-3 font-mono text-gray-300">{feat.current_stats.mean ?? 'N/A'}</td>
                      <td className="p-3 font-mono font-bold text-[#F5A623]">{feat.drift_score.toFixed(4)}</td>
                      <td className="p-3">
                        <span
                          className={`px-2 py-0.5 rounded text-[10px] font-bold ${
                            feat.severity === 'CRITICAL'
                              ? 'bg-red-950 text-red-400 border border-red-500/40'
                              : feat.severity === 'WARNING'
                              ? 'bg-amber-950 text-amber-400 border border-amber-500/40'
                              : 'bg-emerald-950 text-emerald-400 border border-emerald-500/40'
                          }`}
                        >
                          {feat.severity}
                        </span>
                      </td>
                      <td className="p-3">
                        <StatusBadge status={feat.status === 'DRIFTING' ? 'High' : 'Low'} size="sm" />
                      </td>
                      <td className="p-3 text-right">
                        <button
                          onClick={() => setSelectedFeature(feat)}
                          className="px-3 py-1 bg-[#1A1D24] hover:bg-[#272B36] text-gray-300 hover:text-white rounded border border-[#272B36] text-[11px] font-semibold transition"
                        >
                          Inspect Details
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* TAB 3: DATA QUALITY & VALIDATION (TASK 11) */}
      {activeTab === 'quality' && (
        <div className="space-y-8">
          {/* 5 KPI Cards Grid */}
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-5 gap-4">
            <div className="dark-card p-5 space-y-2 border-[#272B36]">
              <span className="text-xs font-semibold text-gray-400">Quality Score</span>
              <div className="text-2xl font-extrabold text-[#F5A623]">{qualityData.overall_quality_score.toFixed(1)}/100</div>
              <div className="pt-0.5">
                <StatusBadge status={qualityData.quality_status} size="sm" />
              </div>
            </div>

            <div className="dark-card p-5 space-y-2 border-[#272B36]">
              <span className="text-xs font-semibold text-gray-400">Audited Records</span>
              <div className="text-2xl font-extrabold text-white">{qualityData.total_records}</div>
              <span className="text-[10px] text-gray-500">Database Population</span>
            </div>

            <div className="dark-card p-5 space-y-2 border-[#272B36]">
              <span className="text-xs font-semibold text-gray-400">Valid Records</span>
              <div className="text-2xl font-extrabold text-emerald-400">{qualityData.valid_records}</div>
              <span className="text-[10px] text-gray-500">Ready for ML Inference</span>
            </div>

            <div className="dark-card p-5 space-y-2 border-[#272B36]">
              <span className="text-xs font-semibold text-gray-400">Invalid Records</span>
              <div className={`text-2xl font-extrabold ${qualityData.invalid_records > 0 ? 'text-red-400' : 'text-gray-400'}`}>
                {qualityData.invalid_records}
              </div>
              <span className="text-[10px] text-gray-500">Critical Validation Errors</span>
            </div>

            <div className="dark-card p-5 space-y-2 border-[#272B36]">
              <span className="text-xs font-semibold text-gray-400">Duplicate IDs</span>
              <div className="text-2xl font-extrabold text-white">{qualityData.duplicate_count}</div>
              <span className="text-[10px] text-gray-500">Primary Key Duplication</span>
            </div>
          </div>

          {/* Quality Alerts Banner */}
          <div className="dark-card p-6 border-[#F5A623]/30 bg-[#151821] space-y-3">
            <div className="flex items-center space-x-2">
              <FileCheck className="w-5 h-5 text-emerald-400" />
              <h3 className="text-sm font-bold text-white uppercase tracking-wider">Data Quality Diagnostic Summary</h3>
            </div>
            {qualityData.alerts.map((al, idx) => (
              <p key={idx} className="text-xs text-gray-300 font-medium">
                {al.message}
              </p>
            ))}
            <div className="text-[11px] text-gray-500 pt-2 border-t border-[#272B36] flex items-center justify-between">
              <span>Audited Database: <strong className="font-mono text-gray-300">telecom_churn (PostgreSQL)</strong></span>
              <span>{new Date(qualityData.timestamp).toLocaleString()}</span>
            </div>
          </div>

          {/* Field-level Data Quality Diagnostic Table */}
          <div className="dark-card p-6 space-y-4">
            <div>
              <h2 className="text-sm font-bold text-white uppercase tracking-wider">Field-Level Data Quality Diagnostics</h2>
              <p className="text-xs text-gray-400 mt-0.5">Pre-inference schema and range integrity checks across features.</p>
            </div>

            {qualityData.field_issues.length > 0 ? (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-[#1A1D24] text-gray-400 uppercase text-[10px]">
                    <tr>
                      <th className="p-3">Feature Field</th>
                      <th className="p-3">Issue Type</th>
                      <th className="p-3">Severity</th>
                      <th className="p-3">Affected Records</th>
                      <th className="p-3">Diagnostic Message</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#272B36]">
                    {qualityData.field_issues.map((iss) => (
                      <tr key={iss.field} className="hover:bg-[#1A1D24]/50 transition">
                        <td className="p-3 font-mono font-bold text-white">{iss.field}</td>
                        <td className="p-3 text-gray-300 capitalize">{iss.issue_type.replace(/_/g, ' ')}</td>
                        <td className="p-3">
                          <span
                            className={`px-2 py-0.5 rounded text-[10px] font-bold ${
                              iss.severity === 'CRITICAL'
                                ? 'bg-red-950 text-red-400 border border-red-500/40'
                                : iss.severity === 'ERROR'
                                ? 'bg-orange-950 text-orange-400 border border-orange-500/40'
                                : 'bg-amber-950 text-amber-400 border border-amber-500/40'
                            }`}
                          >
                            {iss.severity}
                          </span>
                        </td>
                        <td className="p-3 font-mono font-bold text-white">{iss.affected_count}</td>
                        <td className="p-3 text-gray-400">{iss.sample_message}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="p-8 text-center text-emerald-400 text-xs flex flex-col items-center justify-center space-y-2">
                <CheckCircle2 className="w-8 h-8 text-emerald-400" />
                <span className="font-semibold text-sm">100% Clean Data — No field-level anomalies or type violations detected.</span>
              </div>
            )}
          </div>
        </div>
      )}

      {/* TAB 4: OPERATIONS / OBSERVABILITY (TASK 12) */}
      {activeTab === 'operations' && (
        <div className="space-y-8">
          {/* Loading state */}
          {loadingOps && (
            <div className="p-12 text-center text-gray-400 flex flex-col items-center space-y-3">
              <RefreshCw className="w-7 h-7 text-[#F5A623] animate-spin" />
              <span className="text-sm">Loading operational metrics...</span>
            </div>
          )}

          {opsMetrics && (
            <>
              {/* API HEALTH PANEL */}
              <div className="dark-card p-6 space-y-4">
                <h3 className="text-xs font-bold text-gray-400 uppercase tracking-widest flex items-center space-x-2">
                  <Server className="w-4 h-4 text-emerald-400" />
                  <span>API Health</span>
                </h3>
                <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                  <div className="bg-[#1A1D24] p-4 rounded-xl border border-[#272B36] space-y-1">
                    <span className="text-[10px] text-gray-400 font-semibold">Service Status</span>
                    <div className="flex items-center space-x-2 pt-1">
                      <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                      <span className="text-sm font-bold text-emerald-400">{opsMetrics.status.toUpperCase()}</span>
                    </div>
                  </div>
                  <div className="bg-[#1A1D24] p-4 rounded-xl border border-[#272B36] space-y-1">
                    <span className="text-[10px] text-gray-400 font-semibold">Version</span>
                    <p className="text-sm font-bold text-white font-mono pt-1">{opsMetrics.version}</p>
                  </div>
                  <div className="bg-[#1A1D24] p-4 rounded-xl border border-[#272B36] space-y-1">
                    <span className="text-[10px] text-gray-400 font-semibold">Environment</span>
                    <p className="text-sm font-bold text-[#F5A623] pt-1 capitalize">{opsMetrics.environment}</p>
                  </div>
                  <div className="bg-[#1A1D24] p-4 rounded-xl border border-[#272B36] space-y-1">
                    <span className="text-[10px] text-gray-400 font-semibold">Uptime</span>
                    <p className="text-sm font-bold text-white pt-1">
                      {Math.floor(opsMetrics.metrics.uptime_seconds / 3600)}h {Math.floor((opsMetrics.metrics.uptime_seconds % 3600) / 60)}m
                    </p>
                  </div>
                </div>
              </div>

              {/* PERFORMANCE KPIs */}
              <div className="dark-card p-6 space-y-4">
                <h3 className="text-xs font-bold text-gray-400 uppercase tracking-widest flex items-center space-x-2">
                  <Zap className="w-4 h-4 text-[#F5A623]" />
                  <span>API Performance</span>
                </h3>
                <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-4">
                  <div className="bg-[#1A1D24] p-4 rounded-xl border border-[#272B36] space-y-1">
                    <span className="text-[10px] text-gray-400 font-semibold">Total Requests</span>
                    <p className="text-2xl font-extrabold text-white">{opsMetrics.metrics.api.requests_total.toLocaleString()}</p>
                  </div>
                  <div className="bg-[#1A1D24] p-4 rounded-xl border border-[#272B36] space-y-1">
                    <span className="text-[10px] text-gray-400 font-semibold">API Errors</span>
                    <p className="text-2xl font-extrabold text-red-400">{opsMetrics.metrics.api.errors_total}</p>
                  </div>
                  <div className="bg-[#1A1D24] p-4 rounded-xl border border-[#272B36] space-y-1">
                    <span className="text-[10px] text-gray-400 font-semibold">Error Rate</span>
                    <p className="text-2xl font-extrabold text-amber-400">{(opsMetrics.metrics.api.error_rate * 100).toFixed(1)}%</p>
                  </div>
                  <div className="bg-[#1A1D24] p-4 rounded-xl border border-[#272B36] space-y-1">
                    <span className="text-[10px] text-gray-400 font-semibold">Avg Latency</span>
                    <p className="text-2xl font-extrabold text-white">{opsMetrics.metrics.api.latency.avg_ms.toFixed(0)}<span className="text-xs text-gray-400">ms</span></p>
                  </div>
                  <div className="bg-[#1A1D24] p-4 rounded-xl border border-[#272B36] space-y-1">
                    <span className="text-[10px] text-gray-400 font-semibold">Predictions</span>
                    <p className="text-2xl font-extrabold text-emerald-400">{opsMetrics.metrics.predictions.requests_total}</p>
                  </div>
                  <div className="bg-[#1A1D24] p-4 rounded-xl border border-[#272B36] space-y-1">
                    <span className="text-[10px] text-gray-400 font-semibold">Pred Latency</span>
                    <p className="text-2xl font-extrabold text-white">{opsMetrics.metrics.predictions.latency.avg_ms.toFixed(0)}<span className="text-xs text-gray-400">ms</span></p>
                  </div>
                </div>
              </div>

              {/* MODEL OPERATIONS SUMMARY */}
              <div className="dark-card p-6 space-y-4">
                <h3 className="text-xs font-bold text-gray-400 uppercase tracking-widest flex items-center space-x-2">
                  <Cpu className="w-4 h-4 text-violet-400" />
                  <span>Model Operations</span>
                </h3>
                <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                  <div className="bg-[#1A1D24] p-4 rounded-xl border border-[#272B36] space-y-1">
                    <span className="text-[10px] text-gray-400 font-semibold">Active Model</span>
                    <p className="text-sm font-bold text-white truncate pt-1">
                      {activeModelData?.model_name ?? '—'}
                    </p>
                  </div>
                  <div className="bg-[#1A1D24] p-4 rounded-xl border border-[#272B36] space-y-1">
                    <span className="text-[10px] text-gray-400 font-semibold">Model Version</span>
                    <p className="text-sm font-mono font-bold text-[#F5A623] pt-1">
                      {activeModelData?.model_version ?? '—'}
                    </p>
                  </div>
                  <div className="bg-[#1A1D24] p-4 rounded-xl border border-[#272B36] space-y-1">
                    <span className="text-[10px] text-gray-400 font-semibold">DQ Failures</span>
                    <p className="text-2xl font-extrabold text-red-400">{opsMetrics.metrics.data_quality.failures_total}</p>
                  </div>
                  <div className="bg-[#1A1D24] p-4 rounded-xl border border-[#272B36] space-y-1">
                    <span className="text-[10px] text-gray-400 font-semibold">Drift Alerts</span>
                    <p className="text-2xl font-extrabold text-amber-400">{opsMetrics.metrics.monitoring.drift_alerts_total}</p>
                  </div>
                </div>
              </div>
            </>
          )}

          {/* AUDIT EVENTS TABLE */}
          <div className="dark-card p-6 space-y-4">
            <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3">
              <h3 className="text-xs font-bold text-gray-400 uppercase tracking-widest flex items-center space-x-2">
                <Eye className="w-4 h-4 text-blue-400" />
                <span>Audit Events</span>
              </h3>
              {/* Filters */}
              <div className="flex items-center space-x-2">
                <Filter className="w-3.5 h-3.5 text-gray-500" />
                <select
                  id="audit-event-type-filter"
                  value={auditEventTypeFilter}
                  onChange={e => setAuditEventTypeFilter(e.target.value)}
                  className="text-xs bg-[#1A1D24] border border-[#272B36] text-gray-300 rounded-lg px-2 py-1.5 focus:outline-none focus:border-[#F5A623]"
                >
                  <option value="">All Event Types</option>
                  <option value="PREDICTION_COMPLETED">Prediction Completed</option>
                  <option value="PREDICTION_REJECTED_DATA_QUALITY">Prediction Rejected (DQ)</option>
                  <option value="MONITORING_RUN">Monitoring Run</option>
                  <option value="PERFORMANCE_EVALUATION">Performance Evaluation</option>
                  <option value="MODEL_PROMOTION">Model Promotion</option>
                  <option value="SCORING_JOB_TRIGGERED">Scoring Job</option>
                  <option value="DRIFT_ALERT_TRIGGERED">Drift Alert</option>
                </select>
                <select
                  id="audit-status-filter"
                  value={auditStatusFilter}
                  onChange={e => setAuditStatusFilter(e.target.value)}
                  className="text-xs bg-[#1A1D24] border border-[#272B36] text-gray-300 rounded-lg px-2 py-1.5 focus:outline-none focus:border-[#F5A623]"
                >
                  <option value="">All Statuses</option>
                  <option value="SUCCESS">SUCCESS</option>
                  <option value="FAILURE">FAILURE</option>
                  <option value="WARNING">WARNING</option>
                </select>
                <button
                  onClick={() => refetchAudit()}
                  className="p-1.5 rounded-lg bg-[#1A1D24] border border-[#272B36] text-gray-400 hover:text-white transition"
                  title="Refresh audit events"
                >
                  <RefreshCw className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>

            {loadingAudit ? (
              <div className="py-8 text-center text-gray-500 text-xs">Loading audit events...</div>
            ) : !auditData || auditData.events.length === 0 ? (
              <div className="py-8 text-center text-gray-500 text-xs">No audit events found for the selected filters.</div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-xs">
                  <thead>
                    <tr className="border-b border-[#272B36] text-gray-500 text-left">
                      <th className="pb-2 pr-4 font-semibold">Timestamp</th>
                      <th className="pb-2 pr-4 font-semibold">Event Type</th>
                      <th className="pb-2 pr-4 font-semibold">Status</th>
                      <th className="pb-2 pr-4 font-semibold">Model Version</th>
                      <th className="pb-2 pr-4 font-semibold">Actor</th>
                      <th className="pb-2 font-semibold">Request ID</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#1A1D24]">
                    {auditData.events.map((ev: AuditEvent) => (
                      <tr key={ev.id} className="hover:bg-[#1A1D24] transition group">
                        <td className="py-2 pr-4 text-gray-400 font-mono whitespace-nowrap">
                          {new Date(ev.timestamp).toLocaleString(undefined, { dateStyle: 'short', timeStyle: 'medium' })}
                        </td>
                        <td className="py-2 pr-4">
                          <span className="font-semibold text-gray-200">{ev.event_type ?? ev.action}</span>
                        </td>
                        <td className="py-2 pr-4">
                          <span className={`px-2 py-0.5 rounded-full text-[10px] font-bold ${
                            ev.status === 'SUCCESS' ? 'bg-emerald-900/50 text-emerald-400'
                            : ev.status === 'FAILURE' ? 'bg-red-900/50 text-red-400'
                            : ev.status === 'WARNING' ? 'bg-amber-900/50 text-amber-400'
                            : 'bg-gray-800 text-gray-400'
                          }`}>
                            {ev.status}
                          </span>
                        </td>
                        <td className="py-2 pr-4 font-mono text-[#F5A623]">{ev.model_version ?? '—'}</td>
                        <td className="py-2 pr-4 text-gray-400">{ev.actor_email}</td>
                        <td className="py-2 font-mono text-gray-600 text-[10px]">{ev.request_id ?? '—'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <p className="mt-3 text-[10px] text-gray-600 text-right">
                  Showing {auditData.events.length} of {auditData.total} events (newest first)
                </p>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Feature Inspection Modal Drawer */}
      {selectedFeature && (
        <div className="fixed inset-0 z-50 bg-black/70 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="dark-card max-w-lg w-full p-6 space-y-5 border-[#F5A623]/40 shadow-2xl relative animate-in fade-in zoom-in duration-200">
            <button
              onClick={() => setSelectedFeature(null)}
              className="absolute top-4 right-4 text-gray-400 hover:text-white p-1 rounded-lg hover:bg-[#1A1D24] transition"
            >
              <X className="w-5 h-5" />
            </button>

            <div>
              <div className="flex items-center space-x-2">
                <Sliders className="w-5 h-5 text-[#F5A623]" />
                <h3 className="text-base font-bold text-white font-mono">{selectedFeature.name}</h3>
              </div>
              <p className="text-xs text-gray-400 mt-1">Detailed statistical drift distribution comparison.</p>
            </div>

            <div className="grid grid-cols-2 gap-3 text-xs">
              <div className="bg-[#1A1D24] p-3 rounded-lg border border-[#272B36] space-y-1">
                <span className="text-gray-400 text-[10px]">Feature Type</span>
                <p className="font-semibold text-white capitalize">{selectedFeature.type}</p>
              </div>
              <div className="bg-[#1A1D24] p-3 rounded-lg border border-[#272B36] space-y-1">
                <span className="text-gray-400 text-[10px]">PSI Drift Score</span>
                <p className="font-mono font-bold text-[#F5A623]">{selectedFeature.drift_score.toFixed(4)}</p>
              </div>
              <div className="bg-[#1A1D24] p-3 rounded-lg border border-[#272B36] space-y-1">
                <span className="text-gray-400 text-[10px]">Statistical P-Value</span>
                <p className="font-mono font-semibold text-gray-200">{selectedFeature.p_value.toFixed(4)}</p>
              </div>
              <div className="bg-[#1A1D24] p-3 rounded-lg border border-[#272B36] space-y-1">
                <span className="text-gray-400 text-[10px]">Severity Classification</span>
                <p className="font-bold text-amber-400">{selectedFeature.severity}</p>
              </div>
            </div>

            {selectedFeature.type === 'numerical' && (
              <div className="bg-[#1A1D24] p-4 rounded-xl border border-[#272B36] space-y-3">
                <h4 className="text-xs font-bold text-white uppercase tracking-wider">Baseline vs Production Statistics</h4>
                <div className="grid grid-cols-2 gap-4 text-xs">
                  <div>
                    <span className="text-gray-400 text-[10px] block font-semibold">Baseline Distribution</span>
                    <p className="text-gray-300">Mean: <strong className="text-white font-mono">{selectedFeature.baseline_stats.mean}</strong></p>
                    <p className="text-gray-300">Std: <strong className="text-white font-mono">{selectedFeature.baseline_stats.std}</strong></p>
                    <p className="text-gray-300">Min: <strong className="text-white font-mono">{selectedFeature.baseline_stats.min}</strong></p>
                    <p className="text-gray-300">Max: <strong className="text-white font-mono">{selectedFeature.baseline_stats.max}</strong></p>
                  </div>

                  <div>
                    <span className="text-gray-400 text-[10px] block font-semibold">Production Distribution</span>
                    <p className="text-gray-300">Mean: <strong className="text-[#F5A623] font-mono">{selectedFeature.current_stats.mean}</strong></p>
                    <p className="text-gray-300">Std: <strong className="text-white font-mono">{selectedFeature.current_stats.std}</strong></p>
                    <p className="text-gray-300">Min: <strong className="text-white font-mono">{selectedFeature.current_stats.min}</strong></p>
                    <p className="text-gray-300">Max: <strong className="text-white font-mono">{selectedFeature.current_stats.max}</strong></p>
                  </div>
                </div>
              </div>
            )}

            <div className="pt-2 flex justify-end">
              <button
                onClick={() => setSelectedFeature(null)}
                className="px-4 py-2 bg-[#F5A623] hover:bg-[#E0951C] text-black font-bold text-xs rounded-lg transition"
              >
                Close Inspection
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
