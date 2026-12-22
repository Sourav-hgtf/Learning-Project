import React, { useState } from 'react';
import { useQuery, useMutation } from '@tanstack/react-query';
import { ScoringJobResponse, triggerDataRefresh } from '../api/data';
import { getDataQualityReport } from '../api/monitoring';
import { getScoringRuns } from '../api/predictions';
import { StatusBadge } from '../components/common/StatusBadge';
import { Database, RefreshCw, CheckCircle2, AlertTriangle, Layers } from 'lucide-react';

export const DataManagement: React.FC = () => {
  const [lastJobResult, setLastJobResult] = useState<ScoringJobResponse | null>(null);

  const dqQuery = useQuery({
    queryKey: ['data-quality-report'],
    queryFn: () => getDataQualityReport(),
    retry: false,
  });

  const runsQuery = useQuery({
    queryKey: ['data-mgmt-scoring-runs'],
    queryFn: () => getScoringRuns({ page: 1, pageSize: 5 }),
    retry: false,
  });

  const mutation = useMutation({
    mutationFn: () => triggerDataRefresh(),
    onSuccess: (res) => {
      setLastJobResult(res);
      dqQuery.refetch();
      runsQuery.refetch();
    },
  });

  return (
    <div className="p-8 space-y-8 max-w-7xl mx-auto">
      <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white flex items-center space-x-2">
            <Database className="w-6 h-6 text-primary" />
            <span>Data Quality Validation &amp; Batch Scoring</span>
          </h1>
          <p className="text-xs text-gray-400 mt-1">
            Backend-verified data quality metrics (<span className="font-mono">/data-quality</span>) and versioned batch scoring execution (<span className="font-mono">/scoring-jobs</span>).
          </p>
        </div>

        <div className="flex items-center space-x-3">
          <button
            onClick={() => mutation.mutate()}
            disabled={mutation.isPending}
            className="px-4 py-2 rounded-lg bg-primary hover:bg-primaryHover text-white text-xs font-semibold flex items-center space-x-1.5 shadow-md shadow-primary/20 transition disabled:opacity-50"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${mutation.isPending ? 'animate-spin' : ''}`} />
            <span>{mutation.isPending ? 'Running Batch Scoring...' : 'Run Ingestion & Batch Scoring'}</span>
          </button>
          <span
            title="File upload is not supported by the current backend API."
            className="px-3 py-2 rounded-lg bg-surface border border-border text-[11px] text-gray-500 cursor-not-allowed"
          >
            Parquet Upload Unavailable
          </span>
        </div>
      </div>

      {/* Scoring Job Execution Confirmation (POST /scoring-jobs -> ScoringJobResponse) */}
      {mutation.isError && (
        <div className="bg-red-950/40 border border-red-500/40 p-4 rounded-xl text-xs text-red-300 flex items-start space-x-2">
          <AlertTriangle className="w-4 h-4 text-red-400 shrink-0 mt-0.5" />
          <div>
            <div className="font-bold">Batch Scoring Job Failed</div>
            <div className="font-mono text-gray-300 mt-0.5">
              {mutation.error instanceof Error ? mutation.error.message : 'Unable to execute scoring job.'}
            </div>
          </div>
        </div>
      )}

      {lastJobResult && !mutation.isError && (
        <div className="bg-emerald-950/50 border border-emerald-800/80 p-4 rounded-xl text-xs text-emerald-200 space-y-2">
          <div className="flex items-center justify-between flex-wrap gap-2">
            <div className="flex items-center space-x-2 font-bold text-emerald-300">
              <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
              <span>
                Scoring Job {lastJobResult.job_id} — {lastJobResult.status}
              </span>
            </div>
            <span className="text-[10px] font-mono text-emerald-300/80">POST /scoring-jobs (ScoringJobResponse)</span>
          </div>
          <p className="text-gray-300">{lastJobResult.message}</p>
          <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 pt-1 font-mono text-[11px]">
            <div className="bg-black/30 p-2 rounded">Processed: <strong className="text-white">{lastJobResult.records_processed ?? 0}</strong></div>
            <div className="bg-black/30 p-2 rounded">Succeeded: <strong className="text-emerald-400">{lastJobResult.records_succeeded ?? 0}</strong></div>
            <div className="bg-black/30 p-2 rounded">Failed: <strong className="text-red-400">{lastJobResult.records_failed ?? 0}</strong></div>
            <div className="bg-black/30 p-2 rounded truncate">Run ID: <strong className="text-blue-400">{lastJobResult.scoring_run_id ?? 'N/A'}</strong></div>
            <div className="bg-black/30 p-2 rounded truncate">Model: <strong className="text-amber-400">{lastJobResult.model_version ?? 'N/A'}</strong></div>
          </div>
        </div>
      )}

      {/* Section 1: Data Quality Validation */}
      <div className="space-y-4">
        <div className="flex items-center justify-between">
          <h2 className="text-sm font-bold text-white uppercase tracking-wider">Data Quality Validation Report</h2>
          {dqQuery.data && (
            <span className="text-[11px] font-mono text-gray-400">
              Status: {dqQuery.data.quality_status} • Evaluated {new Date(dqQuery.data.timestamp).toLocaleString()}
            </span>
          )}
        </div>

        {dqQuery.isLoading ? (
          <div className="dark-card p-10 text-center text-gray-400 text-xs">Loading backend data quality metrics...</div>
        ) : dqQuery.isError ? (
          <div className="dark-card p-8 text-center border-red-500/40 space-y-2">
            <AlertTriangle className="w-7 h-7 text-red-400 mx-auto" />
            <p className="text-sm font-semibold text-red-300">Failed to Load Data Quality Report</p>
            <p className="text-xs font-mono text-gray-400">
              {dqQuery.error instanceof Error ? dqQuery.error.message : 'Backend error'}
            </p>
          </div>
        ) : !dqQuery.data || dqQuery.data.total_records === 0 ? (
          <div className="dark-card p-10 text-center text-gray-400 text-xs">
            No evaluated customer records found in the data quality report.
          </div>
        ) : (
          <>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
              <div className="dark-card p-4 space-y-1">
                <span className="text-[10px] uppercase font-bold text-gray-400">Total Records</span>
                <p className="text-xl font-extrabold text-white">{dqQuery.data.total_records.toLocaleString()}</p>
              </div>
              <div className="dark-card p-4 space-y-1">
                <span className="text-[10px] uppercase font-bold text-gray-400">Valid Records</span>
                <p className="text-xl font-extrabold text-emerald-400">{dqQuery.data.valid_records.toLocaleString()}</p>
              </div>
              <div className="dark-card p-4 space-y-1">
                <span className="text-[10px] uppercase font-bold text-gray-400">Invalid Records</span>
                <p className="text-xl font-extrabold text-red-400">{dqQuery.data.invalid_records.toLocaleString()}</p>
              </div>
              <div className="dark-card p-4 space-y-1">
                <span className="text-[10px] uppercase font-bold text-gray-400">Missing / Duplicates</span>
                <p className="text-xl font-extrabold text-amber-400">
                  {dqQuery.data.missing_values_count} / {dqQuery.data.duplicate_count}
                </p>
              </div>
              <div className="dark-card p-4 space-y-1">
                <span className="text-[10px] uppercase font-bold text-gray-400">Quality Score</span>
                <p className="text-xl font-extrabold text-white">{dqQuery.data.overall_quality_score.toFixed(1)}/100</p>
              </div>
            </div>

            <div className="dark-card p-6 space-y-4">
              <h3 className="text-sm font-bold text-white uppercase tracking-wider">Field Validation Issues</h3>
              {dqQuery.data.field_issues.length === 0 ? (
                <div className="text-xs text-emerald-400">No field-level data quality issues detected.</div>
              ) : (
                <div className="table-responsive border border-border/80 rounded-lg overflow-hidden">
                  <table className="w-full text-left text-xs text-gray-300">
                    <thead className="bg-[#0e1422] text-gray-400 font-semibold border-b border-border uppercase tracking-wider text-[10px]">
                      <tr>
                        <th className="py-3 px-4">Field</th>
                        <th className="py-3 px-4">Issue Type</th>
                        <th className="py-3 px-4">Severity</th>
                        <th className="py-3 px-4">Affected Count</th>
                        <th className="py-3 px-4">Sample Message</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-border/60 bg-surface">
                      {dqQuery.data.field_issues.map((issue, idx) => (
                        <tr key={`${issue.field}-${idx}`} className="hover:bg-surfaceHover transition">
                          <td className="py-3 px-4 font-mono font-bold text-white">{issue.field}</td>
                          <td className="py-3 px-4 font-mono">{issue.issue_type}</td>
                          <td className="py-3 px-4">
                            <StatusBadge status={issue.severity} size="sm" />
                          </td>
                          <td className="py-3 px-4">{issue.affected_count}</td>
                          <td className="py-3 px-4 text-gray-400">{issue.sample_message}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </>
        )}
      </div>

      {/* Section 2: Recent Batch Scoring Runs (GET /scoring-runs -> ScoringRunListResponse) */}
      <div className="dark-card p-6 space-y-4">
        <div className="flex items-center justify-between flex-wrap gap-2">
          <div className="flex items-center space-x-2">
            <Layers className="w-4 h-4 text-amber-400" />
            <h2 className="text-sm font-bold text-white uppercase tracking-wider">Recent Batch Scoring Runs</h2>
          </div>
          <span className="text-[10px] font-mono text-gray-400">GET /scoring-runs (ScoringRunSummary)</span>
        </div>
        {runsQuery.isLoading ? (
          <div className="text-xs text-gray-400">Loading recent scoring runs...</div>
        ) : runsQuery.isError ? (
          <div className="text-xs text-red-300 font-mono">
            {runsQuery.error instanceof Error ? runsQuery.error.message : 'Failed to load scoring runs.'}
          </div>
        ) : !runsQuery.data || runsQuery.data.items.length === 0 ? (
          <div className="text-xs text-gray-400">No batch scoring runs recorded yet.</div>
        ) : (
          <div className="overflow-x-auto border border-border rounded-lg">
            <table className="w-full text-left text-xs text-gray-300">
              <thead className="bg-[#0e1422] text-gray-400 uppercase text-[10px]">
                <tr>
                  <th className="py-2.5 px-4">Run ID</th>
                  <th className="py-2.5 px-4">Status</th>
                  <th className="py-2.5 px-4">Model &amp; Version</th>
                  <th className="py-2.5 px-4">Started</th>
                  <th className="py-2.5 px-4">Completed</th>
                  <th className="py-2.5 px-4">Total Records</th>
                  <th className="py-2.5 px-4">Successful</th>
                  <th className="py-2.5 px-4">Failed</th>
                  <th className="py-2.5 px-4">Error Summary</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border font-mono">
                {runsQuery.data.items.map((run) => (
                  <tr key={run.run_id}>
                    <td className="py-2.5 px-4 text-blue-400">{run.run_id}</td>
                    <td className="py-2.5 px-4 font-sans font-semibold">{run.status}</td>
                    <td className="py-2.5 px-4 font-sans">
                      {run.model_name} (<span className="font-mono text-amber-400">{run.model_version}</span>)
                    </td>
                    <td className="py-2.5 px-4 text-gray-400">
                      {run.started_at ? new Date(run.started_at).toLocaleString() : '—'}
                    </td>
                    <td className="py-2.5 px-4 text-gray-400">
                      {run.completed_at ? new Date(run.completed_at).toLocaleString() : '—'}
                    </td>
                    <td className="py-2.5 px-4">{run.total_records ?? 0}</td>
                    <td className="py-2.5 px-4 text-emerald-400">{run.successful_records ?? 0}</td>
                    <td className="py-2.5 px-4 text-red-400">{run.failed_records ?? 0}</td>
                    <td className="py-2.5 px-4 font-sans text-gray-400 max-w-xs truncate" title={run.error_summary || ''}>
                      {run.error_summary || '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};
