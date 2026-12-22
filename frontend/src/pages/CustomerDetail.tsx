import React, { useEffect, useState } from 'react';
import { useParams, Link } from 'react-router-dom';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { getCustomerDetail, markCustomerActioned } from '../api/customers';
import { getCustomerLatestPredictionSnapshot } from '../api/predictions';
import { getCustomerDataQuality } from '../api/monitoring';
import { StatusBadge } from '../components/common/StatusBadge';
import {
  classifyCustomerDetailError,
  getActionErrorMessage,
  isCustomerDetailMatchingId,
  normalizeRiskTierLabel,
} from '../utils/customerHelpers';
import {
  Eye,
  CheckCircle,
  ArrowLeft,
  AlertTriangle,
  Phone,
  Mail,
  Award,
  RefreshCw,
  ShieldCheck,
  Info,
  Cpu,
} from 'lucide-react';
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell } from 'recharts';

interface CustomerDetailProps {
  currentRole: string;
}

export const CustomerDetail: React.FC<CustomerDetailProps> = ({ currentRole }) => {
  const { id } = useParams<{ id: string }>();
  const customerId = id || '';
  const [revealPII, setRevealPII] = useState(false);
  const [actionConfirmedAt, setActionConfirmedAt] = useState<string | null>(null);
  const queryClient = useQueryClient();

  // Reset per-customer UI state on route parameter change to prevent stale bleed-over
  useEffect(() => {
    setRevealPII(false);
    setActionConfirmedAt(null);
  }, [customerId]);

  const detailQuery = useQuery({
    queryKey: ['customer-detail', customerId, revealPII],
    queryFn: () => getCustomerDetail(customerId, revealPII),
    enabled: !!customerId,
    retry: false,
  });

  const latestSnapshotQuery = useQuery({
    queryKey: ['customer-latest-snapshot', customerId],
    queryFn: () => getCustomerLatestPredictionSnapshot(customerId),
    enabled: !!customerId,
    retry: false,
  });

  const dqQuery = useQuery({
    queryKey: ['customer-data-quality', customerId],
    queryFn: () => getCustomerDataQuality(customerId),
    enabled: !!customerId,
    retry: false,
  });

  const actionMutation = useMutation({
    mutationFn: () => markCustomerActioned(customerId),
    onSuccess: (res) => {
      setActionConfirmedAt(res.actioned_at);
      queryClient.invalidateQueries({ queryKey: ['customer-detail', customerId] });
    },
  });

  if (detailQuery.isLoading) {
    return (
      <div className="p-12 text-center text-gray-400 flex flex-col items-center space-y-3">
        <RefreshCw className="w-6 h-6 text-[#F5A623] animate-spin" />
        <span className="text-sm">Loading customer profile for <strong className="font-mono text-white">{customerId}</strong>...</span>
      </div>
    );
  }

  if (detailQuery.isError) {
    const classified = classifyCustomerDetailError(detailQuery.error, customerId);
    return (
      <div className="p-8 max-w-2xl mx-auto my-8 space-y-6">
        <Link to="/customers" className="inline-flex items-center space-x-2 text-sm text-gray-400 hover:text-white">
          <ArrowLeft className="w-4 h-4" />
          <span>Back to Customer List</span>
        </Link>
        <div className="bg-surface border border-red-500/40 rounded-xl p-8 text-center space-y-4">
          <AlertTriangle className="w-10 h-10 text-red-400 mx-auto" />
          <h2 className="text-lg font-bold text-red-300">{classified.title}</h2>
          <p className="text-xs text-gray-300 font-mono bg-black/30 p-3 rounded border border-red-500/20">
            {classified.detail}
          </p>
          {classified.retryable && (
            <button
              onClick={() => detailQuery.refetch()}
              className="px-4 py-2 rounded-lg bg-red-900/60 hover:bg-red-900 border border-red-500/50 text-xs font-semibold text-white inline-flex items-center space-x-2"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              <span>Retry</span>
            </button>
          )}
        </div>
      </div>
    );
  }

  const data = detailQuery.data;
  if (!data || !isCustomerDetailMatchingId(data, customerId)) {
    return (
      <div className="p-12 text-center text-gray-400">
        Customer record unavailable.
      </div>
    );
  }

  const canReveal = ['RetentionManager', 'Admin'].includes(currentRole);
  const canAction = ['RetentionManager', 'Admin'].includes(currentRole);

  const snapshot =
    latestSnapshotQuery.data &&
    latestSnapshotQuery.data.customer_id.trim().toLowerCase() === customerId.trim().toLowerCase()
      ? latestSnapshotQuery.data
      : null;

  const displayProbability =
    snapshot?.churn_probability !== null && snapshot?.churn_probability !== undefined
      ? snapshot.churn_probability
      : data.churn_probability;

  const displayRiskTier = normalizeRiskTierLabel(snapshot?.risk_tier || data.risk_tier);

  const shapChartData = (data.top_shap_features || []).map((f) => ({
    feature: f.feature,
    importance: f.importance,
    color: f.importance > 0 ? '#ef4444' : '#10b981',
  }));

  const isActioned = Boolean(data.recommendation?.actioned || actionConfirmedAt);
  const actionedTimestamp = actionConfirmedAt || data.recommendation?.actioned_at || '';

  return (
    <div className="p-8 space-y-8 max-w-7xl mx-auto">
      <Link to="/customers" className="inline-flex items-center space-x-2 text-sm text-gray-400 hover:text-white mb-2">
        <ArrowLeft className="w-4 h-4" />
        <span>Back to Customer List</span>
      </Link>

      {/* Customer Profile Header (Customer Identity & Attributes) */}
      <div className="bg-surface border border-border rounded-xl p-6 shadow-lg flex flex-col md:flex-row items-start md:items-center justify-between gap-6">
        <div className="space-y-2">
          <div className="flex flex-wrap items-center gap-3">
            <h1 className="text-2xl font-bold font-mono text-blue-400">{data.customer_id}</h1>
            <StatusBadge status={displayRiskTier} size="md" />
            <span className="text-xs font-mono text-gray-300">
              Churn Prob: <strong>{(displayProbability * 100).toFixed(1)}%</strong>
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-4 text-sm text-gray-300">
            <span className="font-semibold text-white">{data.name || 'Name unavailable'}</span>
            <span>•</span>
            <div className="flex items-center space-x-1 text-gray-400">
              <Phone className="w-3.5 h-3.5" />
              <span>{data.phone || 'Phone unavailable'}</span>
            </div>
            <span>•</span>
            <div className="flex items-center space-x-1 text-gray-400">
              <Mail className="w-3.5 h-3.5" />
              <span>{data.email || 'Email unavailable'}</span>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3 text-xs text-gray-400 pt-1">
            <span>Plan: <strong className="text-gray-200">{data.plan_tier || 'Unavailable'}</strong></span>
            <span>•</span>
            <span>Contract: <strong className="text-gray-200">{data.contract_type || 'Unavailable'}</strong></span>
            <span>•</span>
            <span>Tenure: <strong className="text-gray-200">{data.tenure_months} mos</strong></span>
            <span>•</span>
            <span>Monthly: <strong className="text-gray-200">₹{data.monthly_charges}</strong></span>
            {dqQuery.data && (
              <>
                <span>•</span>
                <span className="inline-flex items-center space-x-1 text-emerald-400">
                  <ShieldCheck className="w-3.5 h-3.5" />
                  <span>DQ: {dqQuery.data.quality_score.toFixed(0)}/100 ({dqQuery.data.quality_status})</span>
                </span>
              </>
            )}
          </div>
        </div>

        <div className="flex items-center space-x-4">
          {!data.is_pii_revealed && canReveal && (
            <button
              onClick={() => setRevealPII(true)}
              className="flex items-center space-x-2 bg-gray-800 hover:bg-gray-700 text-gray-200 text-sm font-semibold px-4 py-2 rounded-lg border border-border shadow-md transition"
            >
              <Eye className="w-4 h-4 text-blue-400" />
              <span>Reveal Unmasked PII</span>
            </button>
          )}

          <div className="bg-background border border-border px-4 py-2 rounded-lg text-right">
            <div className="text-xs text-gray-400 font-semibold uppercase">Composite Priority</div>
            <div className="text-2xl font-extrabold text-white">{data.priority_score}</div>
          </div>
        </div>
      </div>

      {/* Stored Prediction Attribution Banner (Distinct from Customer Info) */}
      <div className="bg-surface border border-border rounded-xl p-5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-bold text-white uppercase tracking-wider flex items-center space-x-2">
            <Cpu className="w-4 h-4 text-amber-400" />
            <span>Stored Prediction Attribution</span>
          </h2>
          <span className="text-[11px] font-mono text-gray-400">
            {snapshot ? 'Latest Completed Scoring Snapshot' : 'Customer Score Record (No Versioned Snapshot Metadata)'}
          </span>
        </div>

        {snapshot ? (
          <div className="grid grid-cols-2 md:grid-cols-5 gap-3 text-xs">
            <div className="bg-background p-3 rounded-lg border border-border">
              <div className="text-[10px] text-gray-400">Model Name</div>
              <div className="font-semibold text-white truncate">{snapshot.model_name}</div>
            </div>
            <div className="bg-background p-3 rounded-lg border border-border">
              <div className="text-[10px] text-gray-400">Model Version</div>
              <div className="font-mono font-semibold text-amber-400 truncate">{snapshot.model_version}</div>
            </div>
            <div className="bg-background p-3 rounded-lg border border-border">
              <div className="text-[10px] text-gray-400">Scoring Run ID</div>
              <div className="font-mono text-blue-400 truncate" title={snapshot.scoring_run_id}>{snapshot.scoring_run_id}</div>
            </div>
            <div className="bg-background p-3 rounded-lg border border-border">
              <div className="text-[10px] text-gray-400">Prediction Timestamp</div>
              <div className="text-gray-200">{new Date(snapshot.prediction_timestamp).toLocaleString()}</div>
            </div>
            <div className="bg-background p-3 rounded-lg border border-border">
              <div className="text-[10px] text-gray-400">Threshold</div>
              <div className="font-mono text-gray-200">{(snapshot.threshold * 100).toFixed(0)}%</div>
            </div>
          </div>
        ) : (
          <div className="p-3 rounded-lg bg-background border border-border text-xs text-gray-400 flex items-center space-x-2">
            <Info className="w-4 h-4 text-gray-500 shrink-0" />
            <span>
              Versioned snapshot attribution (model version, scoring run ID, timestamp) is unavailable for this customer.
            </span>
          </div>
        )}
      </div>

      {/* Grid Specs */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
        {/* SHAP Explanation Card */}
        <div className="bg-surface border border-border rounded-xl p-6 shadow-lg space-y-4">
          <div>
            <h2 className="text-lg font-bold text-white">Model Prediction Explanation (SHAP)</h2>
            <p className="text-xs text-gray-400">Top feature attributions driving churn prediction for this subscriber.</p>
          </div>

          {shapChartData.length > 0 ? (
            <>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart layout="vertical" data={shapChartData} margin={{ left: 40, right: 20 }}>
                    <XAxis type="number" stroke="#9ca3af" fontSize={11} />
                    <YAxis dataKey="feature" type="category" stroke="#9ca3af" fontSize={11} width={130} />
                    <Tooltip contentStyle={{ backgroundColor: '#111827', borderColor: '#374151' }} />
                    <Bar dataKey="importance" radius={[0, 4, 4, 0]}>
                      {shapChartData.map((entry, idx) => (
                        <Cell key={idx} fill={entry.color} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <div className="flex items-center space-x-4 text-xs text-gray-400 pt-2">
                <span className="flex items-center space-x-1">
                  <span className="w-3 h-3 rounded-full bg-red-500"></span>
                  <span>Pushes toward Churn</span>
                </span>
                <span className="flex items-center space-x-1">
                  <span className="w-3 h-3 rounded-full bg-emerald-500"></span>
                  <span>Pushes toward Retention</span>
                </span>
              </div>
            </>
          ) : (
            <div className="p-8 rounded-lg bg-background border border-border text-center space-y-2">
              <Info className="w-6 h-6 text-gray-500 mx-auto" />
              <p className="text-sm font-semibold text-gray-300">SHAP Explanation Unavailable</p>
              <p className="text-xs text-gray-500">
                No feature attribution values were stored for this customer&apos;s prediction.
              </p>
            </div>
          )}
        </div>

        {/* Recommendation & ROI Action Card */}
        <div className="bg-surface border border-border rounded-xl p-6 shadow-lg flex flex-col justify-between space-y-6">
          <div>
            <div className="flex items-center space-x-2 mb-2">
              <Award className="w-5 h-5 text-amber-400" />
              <h2 className="text-lg font-bold text-white">Recommended Retention Strategy</h2>
            </div>
            <p className="text-xs text-gray-400">Generated by Business Decision Engine based on risk &amp; CLV profile.</p>

            {data.recommendation?.action_name ? (
              <>
                <div className="mt-4 p-4 bg-background border border-border rounded-xl space-y-3">
                  <div className="text-base font-bold text-blue-400">{data.recommendation.action_name}</div>
                  <p className="text-sm text-gray-300">{data.recommendation.description || 'No description provided.'}</p>
                </div>

                {data.recommendation.roi_details && (
                  <div className="grid grid-cols-3 gap-3 mt-4 text-center">
                    <div className="p-3 bg-background border border-border rounded-lg">
                      <div className="text-xs text-gray-400 font-medium">Action Cost</div>
                      <div className="text-sm font-bold text-gray-200 mt-1">₹{data.recommendation.roi_details.action_cost}</div>
                    </div>
                    <div className="p-3 bg-background border border-border rounded-lg">
                      <div className="text-xs text-gray-400 font-medium">Exp. Saved Revenue</div>
                      <div className="text-sm font-bold text-emerald-400 mt-1">₹{data.recommendation.roi_details.expected_saved_revenue}</div>
                    </div>
                    <div className="p-3 bg-background border border-border rounded-lg">
                      <div className="text-xs text-gray-400 font-medium">Est. Net ROI</div>
                      <div className="text-sm font-bold text-amber-400 mt-1">{data.recommendation.roi_details.roi_pct}%</div>
                    </div>
                  </div>
                )}
              </>
            ) : (
              <div className="mt-4 p-4 bg-background border border-border rounded-xl text-xs text-gray-400">
                No retention recommendation available for this customer.
              </div>
            )}
          </div>

          <div className="space-y-3">
            {actionMutation.isError && (
              <div className="p-3 rounded-lg bg-red-950/30 border border-red-500/40 text-xs text-red-300 font-mono">
                {getActionErrorMessage(actionMutation.error)}
              </div>
            )}

            {isActioned ? (
              <div className="flex items-center justify-center space-x-2 p-3 bg-emerald-500/10 border border-emerald-500/30 rounded-xl text-emerald-400 font-semibold text-sm">
                <CheckCircle className="w-5 h-5" />
                <span>
                  Retention Action Recorded{' '}
                  {actionedTimestamp ? `(${new Date(actionedTimestamp).toLocaleString()})` : ''}
                </span>
              </div>
            ) : (
              <button
                onClick={() => {
                  if (!actionMutation.isPending && !isActioned) {
                    actionMutation.mutate();
                  }
                }}
                disabled={actionMutation.isPending || isActioned || !canAction}
                className="w-full bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-white font-bold py-3 rounded-xl shadow-lg shadow-emerald-600/20 transition flex items-center justify-center space-x-2"
              >
                <CheckCircle className="w-5 h-5" />
                <span>{actionMutation.isPending ? 'Recording Action...' : 'Mark Action as Taken'}</span>
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
