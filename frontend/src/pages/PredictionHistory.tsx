import React, { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  getCustomerLatestPredictionSnapshot,
  getCustomerPredictionSnapshots,
  getPredictionHistory,
  getScoringRunDetails,
  getScoringRuns,
} from '../api/predictions';
import {
  AlertTriangle,
  Cpu,
  Database,
  Filter,
  History,
  Layers,
  Search,
} from 'lucide-react';

interface PredictionHistoryProps {
  currentRole: string;
}

type HistoryTab = 'runs' | 'snapshots' | 'lookups';

export const PredictionHistoryPage: React.FC<PredictionHistoryProps> = ({ currentRole: _currentRole }) => {
  const [activeTab, setActiveTab] = useState<HistoryTab>('runs');

  // Tab A: Batch Scoring Runs state
  const [runPage, setRunPage] = useState(1);
  const [runStatusFilter, setRunStatusFilter] = useState('');
  const [runModelFilter, setRunModelFilter] = useState('');
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);

  // Tab B: Customer Prediction Snapshots state
  const [snapCustomerInput, setSnapCustomerInput] = useState('');
  const [activeSnapCustomerId, setActiveSnapCustomerId] = useState('');
  const [snapModelFilter, setSnapModelFilter] = useState('');
  const [snapPage, setSnapPage] = useState(1);

  // Tab C: Prediction Lookup History state
  const [lookupPage, setLookupPage] = useState(1);
  const [lookupPageSize] = useState(15);
  const [riskTier, setRiskTier] = useState<string>('');
  const [searchId, setSearchId] = useState<string>('');

  // Query A: Scoring Runs list & selected detail
  const runsQuery = useQuery({
    queryKey: ['scoring-runs', runPage, runStatusFilter, runModelFilter],
    queryFn: () =>
      getScoringRuns({
        page: runPage,
        pageSize: 15,
        status: runStatusFilter || undefined,
        modelVersion: runModelFilter || undefined,
      }),
    enabled: activeTab === 'runs',
  });

  const runDetailQuery = useQuery({
    queryKey: ['scoring-run-detail', selectedRunId],
    queryFn: () => getScoringRunDetails(selectedRunId!),
    enabled: activeTab === 'runs' && !!selectedRunId,
  });

  // Query B: Customer Prediction Snapshots & Latest Snapshot
  const snapshotsQuery = useQuery({
    queryKey: ['customer-snapshots', activeSnapCustomerId, snapPage, snapModelFilter],
    queryFn: () =>
      getCustomerPredictionSnapshots(activeSnapCustomerId, {
        page: snapPage,
        pageSize: 15,
        modelVersion: snapModelFilter || undefined,
      }),
    enabled: activeTab === 'snapshots' && !!activeSnapCustomerId,
    retry: false,
  });

  const latestSnapshotQuery = useQuery({
    queryKey: ['customer-latest-snapshot', activeSnapCustomerId],
    queryFn: () => getCustomerLatestPredictionSnapshot(activeSnapCustomerId),
    enabled: activeTab === 'snapshots' && !!activeSnapCustomerId,
    retry: false,
  });

  // Query C: Lookup Audit History
  const lookupQuery = useQuery({
    queryKey: ['prediction-history', lookupPage, lookupPageSize, riskTier, searchId],
    queryFn: () => getPredictionHistory(lookupPage, lookupPageSize, riskTier || undefined, searchId || undefined),
    enabled: activeTab === 'lookups',
  });

  const handleSearchSnapshots = (e: React.FormEvent) => {
    e.preventDefault();
    const clean = snapCustomerInput.trim();
    if (clean) {
      setActiveSnapCustomerId(clean);
      setSnapPage(1);
    }
  };

  const renderRiskBadge = (tier?: string | null) => {
    const label = tier || 'Unknown';
    const cls =
      label === 'Critical' || label === 'High'
        ? 'bg-red-500/20 text-red-400 border border-red-500/30'
        : label === 'Medium'
        ? 'bg-amber-500/20 text-amber-400 border border-amber-500/30'
        : 'bg-emerald-500/20 text-emerald-400 border border-emerald-500/30';
    return <span className={`px-2.5 py-1 rounded-full text-xs font-bold font-sans ${cls}`}>{label}</span>;
  };

  return (
    <div className="p-8 space-y-6 max-w-7xl mx-auto">
      <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white flex items-center space-x-2">
            <History className="w-6 h-6 text-amber-400" />
            <span>Versioned Scoring Runs &amp; Prediction History</span>
          </h1>
          <p className="text-sm text-gray-400 mt-1">
            Inspect batch scoring runs, immutable customer prediction snapshots, and separate lookup audit events.
          </p>
        </div>

        {/* Distinct View Tabs */}
        <div className="flex bg-surface border border-border rounded-xl p-1 text-xs font-semibold">
          <button
            onClick={() => setActiveTab('runs')}
            className={`px-3.5 py-2 rounded-lg flex items-center space-x-1.5 transition ${
              activeTab === 'runs' ? 'bg-amber-500 text-black font-bold' : 'text-gray-400 hover:text-white'
            }`}
          >
            <Layers className="w-3.5 h-3.5" />
            <span>Batch Scoring Runs</span>
          </button>
          <button
            onClick={() => setActiveTab('snapshots')}
            className={`px-3.5 py-2 rounded-lg flex items-center space-x-1.5 transition ${
              activeTab === 'snapshots' ? 'bg-amber-500 text-black font-bold' : 'text-gray-400 hover:text-white'
            }`}
          >
            <Database className="w-3.5 h-3.5" />
            <span>Customer Snapshots</span>
          </button>
          <button
            onClick={() => setActiveTab('lookups')}
            className={`px-3.5 py-2 rounded-lg flex items-center space-x-1.5 transition ${
              activeTab === 'lookups' ? 'bg-amber-500 text-black font-bold' : 'text-gray-400 hover:text-white'
            }`}
          >
            <History className="w-3.5 h-3.5" />
            <span>Lookup History</span>
          </button>
        </div>
      </div>

      {/* TAB A: BATCH SCORING RUNS */}
      {activeTab === 'runs' && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center gap-3">
            <select
              value={runStatusFilter}
              onChange={(e) => {
                setRunStatusFilter(e.target.value);
                setRunPage(1);
              }}
              className="bg-surface border border-border rounded-xl px-4 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
            >
              <option value="">All Run Statuses</option>
              <option value="SUCCEEDED">SUCCEEDED</option>
              <option value="PARTIALLY_SUCCEEDED">PARTIALLY_SUCCEEDED</option>
              <option value="RUNNING">RUNNING</option>
              <option value="PENDING">PENDING</option>
              <option value="FAILED">FAILED</option>
            </select>

            <input
              type="text"
              placeholder="Filter by model version..."
              value={runModelFilter}
              onChange={(e) => {
                setRunModelFilter(e.target.value);
                setRunPage(1);
              }}
              className="bg-surface border border-border rounded-xl px-4 py-2 text-sm text-white focus:outline-none focus:border-blue-500 w-64"
            />
          </div>

          {selectedRunId && runDetailQuery.data && (
            <div className="bg-surface border border-amber-500/30 rounded-xl p-5 space-y-2 text-xs">
              <div className="flex items-center justify-between">
                <span className="font-bold text-amber-400 uppercase tracking-wider">
                  Scoring Run Detail: <span className="font-mono text-white">{runDetailQuery.data.run_id}</span>
                </span>
                <button onClick={() => setSelectedRunId(null)} className="text-gray-400 hover:text-white">
                  Close
                </button>
              </div>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-gray-300">
                <div>Status: <strong className="text-white">{runDetailQuery.data.status}</strong></div>
                <div>Model: <strong className="text-amber-300">{runDetailQuery.data.model_name} ({runDetailQuery.data.model_version})</strong></div>
                <div>Schema: <strong className="font-mono">{runDetailQuery.data.schema_version || 'N/A'}</strong></div>
                <div>Contract: <strong className="font-mono">{runDetailQuery.data.feature_contract_version || 'N/A'}</strong></div>
              </div>
              {runDetailQuery.data.error_summary && (
                <p className="text-red-300 font-mono bg-red-950/30 p-2 rounded border border-red-500/20">
                  {runDetailQuery.data.error_summary}
                </p>
              )}
            </div>
          )}

          <div className="bg-surface border border-border rounded-xl shadow-lg overflow-hidden">
            {runsQuery.isLoading ? (
              <div className="p-12 text-center text-gray-400">Loading batch scoring runs...</div>
            ) : runsQuery.isError ? (
              <div className="p-10 text-center space-y-2 text-red-300">
                <AlertTriangle className="w-7 h-7 text-red-400 mx-auto" />
                <p className="text-sm font-semibold">Failed to load scoring runs</p>
                <p className="text-xs font-mono text-gray-400">
                  {runsQuery.error instanceof Error ? runsQuery.error.message : 'Unknown error'}
                </p>
              </div>
            ) : !runsQuery.data || runsQuery.data.items.length === 0 ? (
              <div className="p-12 text-center space-y-2">
                <Layers className="w-10 h-10 text-gray-600 mx-auto" />
                <p className="text-gray-300 font-semibold">No batch scoring runs found.</p>
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-sm text-gray-300">
                  <thead className="bg-background text-gray-400 uppercase text-xs">
                    <tr>
                      <th className="p-4">Run ID</th>
                      <th className="p-4">Status</th>
                      <th className="p-4">Model &amp; Version</th>
                      <th className="p-4">Started</th>
                      <th className="p-4">Completed</th>
                      <th className="p-4">Processed</th>
                      <th className="p-4">Succeeded</th>
                      <th className="p-4">Failed</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border font-mono text-xs">
                    {runsQuery.data.items.map((run) => (
                      <tr
                        key={run.run_id}
                        onClick={() => setSelectedRunId(run.run_id)}
                        className="hover:bg-gray-800/40 transition cursor-pointer"
                      >
                        <td className="p-4 font-bold text-blue-400">{run.run_id}</td>
                        <td className="p-4 font-sans font-bold">{run.status}</td>
                        <td className="p-4 font-sans">{run.model_name} ({run.model_version})</td>
                        <td className="p-4 text-gray-400">{run.started_at ? new Date(run.started_at).toLocaleString() : '—'}</td>
                        <td className="p-4 text-gray-400">{run.completed_at ? new Date(run.completed_at).toLocaleString() : '—'}</td>
                        <td className="p-4">{run.total_records}</td>
                        <td className="p-4 text-emerald-400">{run.successful_records}</td>
                        <td className="p-4 text-red-400">{run.failed_records}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>

                <div className="p-4 bg-background border-t border-border flex items-center justify-between text-xs text-gray-400">
                  <div>
                    Page <span className="font-bold text-white">{runsQuery.data.page}</span> of{' '}
                    <span className="font-bold text-white">{runsQuery.data.total_pages}</span> ({runsQuery.data.total} runs)
                  </div>
                  <div className="flex items-center space-x-2">
                    <button
                      onClick={() => setRunPage((p) => Math.max(1, p - 1))}
                      disabled={runsQuery.data.page <= 1}
                      className="px-3 py-1.5 bg-surface border border-border rounded-lg disabled:opacity-40"
                    >
                      Previous
                    </button>
                    <button
                      onClick={() => setRunPage((p) => Math.min(runsQuery.data.total_pages, p + 1))}
                      disabled={runsQuery.data.page >= runsQuery.data.total_pages}
                      className="px-3 py-1.5 bg-surface border border-border rounded-lg disabled:opacity-40"
                    >
                      Next
                    </button>
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* TAB B: CUSTOMER PREDICTION SNAPSHOTS */}
      {activeTab === 'snapshots' && (
        <div className="space-y-4">
          <form onSubmit={handleSearchSnapshots} className="flex flex-wrap items-center gap-3">
            <div className="relative">
              <Search className="w-4 h-4 text-gray-400 absolute left-3 top-3" />
              <input
                type="text"
                placeholder="Enter Customer ID (e.g. C2C-000001)..."
                value={snapCustomerInput}
                onChange={(e) => setSnapCustomerInput(e.target.value)}
                className="bg-surface border border-border rounded-xl pl-9 pr-4 py-2 text-sm text-white focus:outline-none focus:border-blue-500 w-72 font-mono"
              />
            </div>
            <input
              type="text"
              placeholder="Filter model version (optional)"
              value={snapModelFilter}
              onChange={(e) => {
                setSnapModelFilter(e.target.value);
                setSnapPage(1);
              }}
              className="bg-surface border border-border rounded-xl px-4 py-2 text-sm text-white focus:outline-none focus:border-blue-500 w-56"
            />
            <button
              type="submit"
              className="px-4 py-2 rounded-xl bg-amber-500 hover:bg-amber-400 text-black font-bold text-xs"
            >
              Load Snapshots
            </button>
          </form>

          {activeSnapCustomerId && latestSnapshotQuery.data && (
            <div className="bg-surface border border-emerald-500/30 rounded-xl p-4 text-xs flex flex-wrap items-center justify-between gap-3">
              <div className="space-y-0.5">
                <span className="text-emerald-400 font-bold uppercase tracking-wider">Latest Completed Snapshot</span>
                <p className="text-gray-300 font-mono">
                  {latestSnapshotQuery.data.customer_id} — Run {latestSnapshotQuery.data.scoring_run_id} —{' '}
                  {latestSnapshotQuery.data.model_name} ({latestSnapshotQuery.data.model_version})
                </p>
              </div>
              <div className="flex items-center space-x-3">
                <span className="font-bold text-white text-sm">
                  {latestSnapshotQuery.data.churn_probability !== null && latestSnapshotQuery.data.churn_probability !== undefined
                    ? `${(latestSnapshotQuery.data.churn_probability * 100).toFixed(1)}%`
                    : 'N/A'}
                </span>
                {renderRiskBadge(latestSnapshotQuery.data.risk_tier)}
              </div>
            </div>
          )}

          <div className="bg-surface border border-border rounded-xl shadow-lg overflow-hidden">
            {!activeSnapCustomerId ? (
              <div className="p-12 text-center text-gray-400 text-sm">
                Enter a Customer ID above to inspect immutable versioned prediction snapshots across scoring runs.
              </div>
            ) : snapshotsQuery.isLoading ? (
              <div className="p-12 text-center text-gray-400">Loading customer prediction snapshots...</div>
            ) : snapshotsQuery.isError ? (
              <div className="p-10 text-center space-y-2 text-red-300">
                <AlertTriangle className="w-7 h-7 text-red-400 mx-auto" />
                <p className="text-sm font-semibold">Failed to load customer snapshots</p>
                <p className="text-xs font-mono text-gray-400">
                  {snapshotsQuery.error instanceof Error ? snapshotsQuery.error.message : 'Unknown error'}
                </p>
              </div>
            ) : !snapshotsQuery.data || snapshotsQuery.data.items.length === 0 ? (
              <div className="p-12 text-center space-y-2">
                <Database className="w-10 h-10 text-gray-600 mx-auto" />
                <p className="text-gray-300 font-semibold">No completed prediction snapshots found for {activeSnapCustomerId}.</p>
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-sm text-gray-300">
                  <thead className="bg-background text-gray-400 uppercase text-xs">
                    <tr>
                      <th className="p-4">Customer ID</th>
                      <th className="p-4">Scoring Run ID</th>
                      <th className="p-4">Probability</th>
                      <th className="p-4">Risk Tier</th>
                      <th className="p-4">Model &amp; Version</th>
                      <th className="p-4">Snapshot Timestamp</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border font-mono text-xs">
                    {snapshotsQuery.data.items.map((snap) => (
                      <tr key={snap.snapshot_id} className="hover:bg-gray-800/40 transition">
                        <td className="p-4 font-bold text-white">{snap.customer_id}</td>
                        <td className="p-4 text-blue-400">{snap.scoring_run_id}</td>
                        <td className="p-4 font-bold text-white">
                          {snap.churn_probability !== null && snap.churn_probability !== undefined
                            ? `${(snap.churn_probability * 100).toFixed(1)}%`
                            : 'N/A'}
                        </td>
                        <td className="p-4">{renderRiskBadge(snap.risk_tier)}</td>
                        <td className="p-4 font-sans">{snap.model_name} ({snap.model_version})</td>
                        <td className="p-4 text-gray-400">{new Date(snap.prediction_timestamp).toLocaleString()}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>

                <div className="p-4 bg-background border-t border-border flex items-center justify-between text-xs text-gray-400">
                  <div>
                    Page <span className="font-bold text-white">{snapshotsQuery.data.page}</span> of{' '}
                    <span className="font-bold text-white">{snapshotsQuery.data.total_pages}</span> ({snapshotsQuery.data.total} snapshots)
                  </div>
                  <div className="flex items-center space-x-2">
                    <button
                      onClick={() => setSnapPage((p) => Math.max(1, p - 1))}
                      disabled={snapshotsQuery.data.page <= 1}
                      className="px-3 py-1.5 bg-surface border border-border rounded-lg disabled:opacity-40"
                    >
                      Previous
                    </button>
                    <button
                      onClick={() => setSnapPage((p) => Math.min(snapshotsQuery.data.total_pages, p + 1))}
                      disabled={snapshotsQuery.data.page >= snapshotsQuery.data.total_pages}
                      className="px-3 py-1.5 bg-surface border border-border rounded-lg disabled:opacity-40"
                    >
                      Next
                    </button>
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* TAB C: PREDICTION LOOKUP HISTORY (SEPARATE AUDIT LOG) */}
      {activeTab === 'lookups' && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <p className="text-xs text-gray-400">
              Audit log of individual <span className="font-mono text-gray-300">POST /predict</span> snapshot lookups (distinct from batch scoring runs).
            </p>
            <div className="flex items-center space-x-3">
              <div className="relative">
                <Search className="w-4 h-4 text-gray-400 absolute left-3 top-3" />
                <input
                  type="text"
                  placeholder="Search Customer ID..."
                  value={searchId}
                  onChange={(e) => {
                    setSearchId(e.target.value);
                    setLookupPage(1);
                  }}
                  className="bg-surface border border-border rounded-xl pl-9 pr-4 py-2 text-sm text-white focus:outline-none focus:border-blue-500 w-64"
                />
              </div>

              <div className="relative">
                <Filter className="w-4 h-4 text-gray-400 absolute left-3 top-3" />
                <select
                  value={riskTier}
                  onChange={(e) => {
                    setRiskTier(e.target.value);
                    setLookupPage(1);
                  }}
                  className="bg-surface border border-border rounded-xl pl-9 pr-4 py-2 text-sm text-white focus:outline-none focus:border-blue-500 appearance-none"
                >
                  <option value="">All Risk Tiers</option>
                  <option value="Critical">Critical Risk</option>
                  <option value="High">High Risk</option>
                  <option value="Medium">Medium Risk</option>
                  <option value="Low">Low Risk</option>
                </select>
              </div>
            </div>
          </div>

          <div className="bg-surface border border-border rounded-xl shadow-lg overflow-hidden">
            {lookupQuery.isLoading ? (
              <div className="p-12 text-center text-gray-400">Loading prediction lookup history...</div>
            ) : lookupQuery.isError ? (
              <div className="p-10 text-center space-y-2 text-red-300">
                <AlertTriangle className="w-7 h-7 text-red-400 mx-auto" />
                <p className="text-sm font-semibold">Failed to load lookup history</p>
                <p className="text-xs font-mono text-gray-400">
                  {lookupQuery.error instanceof Error ? lookupQuery.error.message : 'Unknown error'}
                </p>
              </div>
            ) : !lookupQuery.data || lookupQuery.data.items.length === 0 ? (
              <div className="p-12 text-center space-y-3">
                <History className="w-10 h-10 text-gray-600 mx-auto" />
                <p className="text-gray-300 font-semibold">No prediction lookup records found.</p>
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-sm text-gray-300">
                  <thead className="bg-background text-gray-400 uppercase text-xs">
                    <tr>
                      <th className="p-4">Lookup ID</th>
                      <th className="p-4">Customer ID</th>
                      <th className="p-4">Timestamp</th>
                      <th className="p-4">Probability</th>
                      <th className="p-4">Risk Tier</th>
                      <th className="p-4">Certainty</th>
                      <th className="p-4">Model &amp; Version</th>
                      <th className="p-4">Recommendation</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border font-mono text-xs">
                    {lookupQuery.data.items.map((item) => (
                      <tr key={item.prediction_id} className="hover:bg-gray-800/40 transition">
                        <td className="p-4 font-bold text-blue-400">{item.prediction_id}</td>
                        <td className="p-4 font-bold text-white">{item.customer_id}</td>
                        <td className="p-4 text-gray-400">
                          {new Date(item.prediction_timestamp).toLocaleString()}
                        </td>
                        <td className="p-4 font-extrabold text-white">
                          {(item.churn_probability * 100).toFixed(1)}%
                        </td>
                        <td className="p-4">{renderRiskBadge(item.risk_tier)}</td>
                        <td className="p-4 font-bold text-gray-200 font-sans">
                          {(item.confidence_score * 100).toFixed(0)}%
                        </td>
                        <td className="p-4 text-gray-400 font-sans flex items-center space-x-1 mt-1">
                          <Cpu className="w-3.5 h-3.5 text-amber-400" />
                          <span>{item.model_name} ({item.model_version})</span>
                        </td>
                        <td className="p-4 text-gray-300 font-sans">
                          {item.recommended_action || 'Standard Retention'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>

                <div className="p-4 bg-background border-t border-border flex items-center justify-between text-xs text-gray-400 font-sans">
                  <div>
                    Showing page <span className="font-bold text-white">{lookupQuery.data.page}</span> of{' '}
                    <span className="font-bold text-white">{lookupQuery.data.total_pages}</span> ({lookupQuery.data.total} total records)
                  </div>

                  <div className="flex items-center space-x-2">
                    <button
                      onClick={() => setLookupPage((p) => Math.max(1, p - 1))}
                      disabled={lookupQuery.data.page <= 1}
                      className="px-3 py-1.5 bg-surface border border-border rounded-lg hover:bg-gray-800 disabled:opacity-40 transition font-semibold"
                    >
                      Previous
                    </button>
                    <button
                      onClick={() => setLookupPage((p) => Math.min(lookupQuery.data.total_pages, p + 1))}
                      disabled={lookupQuery.data.page >= lookupQuery.data.total_pages}
                      className="px-3 py-1.5 bg-surface border border-border rounded-lg hover:bg-gray-800 disabled:opacity-40 transition font-semibold"
                    >
                      Next
                    </button>
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
