import React, { useEffect, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { getCustomers, getCustomerDetail } from '../api/customers';
import { StatusBadge } from '../components/common/StatusBadge';
import { BarChart3, Info, Scale, ShieldCheck, AlertTriangle, Search } from 'lucide-react';
import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, CartesianGrid, Cell, ReferenceLine } from 'recharts';

export const Explainability: React.FC = () => {
  const [selectedCustomerId, setSelectedCustomerId] = useState('');

  const customersQuery = useQuery({
    queryKey: ['explainability-customers'],
    queryFn: () => getCustomers({ page: 1, page_size: 20, sort_by: 'churn_probability', sort_order: 'desc' }),
    retry: false,
  });

  const customerItems = customersQuery.data?.items ?? [];

  useEffect(() => {
    if (!selectedCustomerId && customerItems.length > 0) {
      setSelectedCustomerId(customerItems[0].customer_id);
    }
  }, [customerItems, selectedCustomerId]);

  const detailQuery = useQuery({
    queryKey: ['explainability-customer-detail', selectedCustomerId],
    queryFn: () => getCustomerDetail(selectedCustomerId, false),
    enabled: !!selectedCustomerId,
    retry: false,
  });

  const shapDrivers = (detailQuery.data?.top_shap_features || []).map((f) => ({
    feature: f.feature,
    importance: f.importance,
  }));

  return (
    <div className="p-8 space-y-8 max-w-7xl mx-auto">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-white flex items-center space-x-2">
          <BarChart3 className="w-6 h-6 text-[#F5A623]" />
          <span>SHAP Explainable AI &amp; Decision Intelligence</span>
        </h1>
        <p className="text-xs text-gray-400 mt-1">
          Distinguishes population-level global explainability from individual customer-level SHAP attributions returned by the backend.
        </p>
      </div>

      {/* Section 1: Global Model Explainability (Explicit Unavailable State) */}
      <div className="dark-card p-6 border-amber-500/30 space-y-3">
        <div className="flex items-center justify-between flex-wrap gap-2">
          <div className="flex items-center space-x-2 text-[#F5A623] font-bold text-sm">
            <Scale className="w-4 h-4" />
            <span>Global Model Explainability (Population-Wide)</span>
          </div>
          <span className="text-[11px] font-mono px-2.5 py-0.5 rounded bg-amber-500/15 text-amber-300 border border-amber-500/30">
            GLOBAL_SHAP_UNAVAILABLE
          </span>
        </div>
        <p className="text-xs text-gray-300 leading-relaxed">
          Global population-wide SHAP feature importance is currently <strong>unavailable</strong> because no global SHAP aggregation endpoint is exposed by the backend. Individual customer SHAP values below explain a single subscriber&apos;s prediction and must not be interpreted as global model importance.
        </p>
      </div>

      {/* Section 2: Genuine Customer-Level SHAP Explanations */}
      <div className="dark-card p-6 space-y-5">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div>
            <h2 className="text-sm font-bold text-white uppercase tracking-wider">
              Customer-Level SHAP Attributions (Live Backend Data)
            </h2>
            <p className="text-xs text-gray-400 mt-0.5">
              Select a subscriber from the database to inspect stored per-customer SHAP feature contributions.
            </p>
          </div>

          <div className="flex items-center space-x-2">
            <Search className="w-4 h-4 text-gray-400" />
            <select
              value={selectedCustomerId}
              onChange={(e) => setSelectedCustomerId(e.target.value)}
              disabled={customersQuery.isLoading || customerItems.length === 0}
              className="bg-[#1A1D24] border border-[#272B36] rounded-lg px-3 py-2 text-xs text-white font-mono focus:outline-none focus:border-[#F5A623]"
            >
              {customerItems.length === 0 ? (
                <option value="">No customers available</option>
              ) : (
                customerItems.map((c) => (
                  <option key={c.customer_id} value={c.customer_id}>
                    {c.customer_id} ({c.risk_tier} — {(c.churn_probability * 100).toFixed(1)}%)
                  </option>
                ))
              )}
            </select>
          </div>
        </div>

        {customersQuery.isError ? (
          <div className="p-6 bg-red-950/30 border border-red-500/30 rounded-lg text-xs text-red-300 flex items-center space-x-2">
            <AlertTriangle className="w-4 h-4 text-red-400 shrink-0" />
            <span>
              Failed to load customers: {customersQuery.error instanceof Error ? customersQuery.error.message : 'Backend error'}
            </span>
          </div>
        ) : detailQuery.isLoading ? (
          <div className="p-10 text-center text-gray-400 text-xs">Loading customer-level SHAP attributions...</div>
        ) : detailQuery.isError ? (
          <div className="p-6 bg-red-950/30 border border-red-500/30 rounded-lg text-xs text-red-300 flex items-center space-x-2">
            <AlertTriangle className="w-4 h-4 text-red-400 shrink-0" />
            <span>
              Failed to load customer explanation: {detailQuery.error instanceof Error ? detailQuery.error.message : 'Backend error'}
            </span>
          </div>
        ) : !detailQuery.data ? (
          <div className="p-10 text-center text-gray-400 text-xs">Select a customer to view stored SHAP attributions.</div>
        ) : (
          <div className="space-y-4">
            <div className="flex flex-wrap items-center gap-3 text-xs bg-[#1A1D24] p-3 rounded-lg border border-[#272B36]">
              <span className="font-mono font-bold text-blue-400">{detailQuery.data.customer_id}</span>
              <StatusBadge status={detailQuery.data.risk_tier} size="sm" />
              <span className="text-gray-300">
                Churn Probability: <strong>{(detailQuery.data.churn_probability * 100).toFixed(1)}%</strong>
              </span>
            </div>

            {shapDrivers.length > 0 ? (
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart layout="vertical" data={shapDrivers} margin={{ top: 10, right: 30, left: 160, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1f2d47" />
                    <XAxis type="number" stroke="#6b7280" fontSize={11} />
                    <YAxis dataKey="feature" type="category" stroke="#9ca3af" fontSize={11} tickLine={false} width={150} />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#111726', borderColor: '#1f2d47', borderRadius: '8px', color: '#fff' }}
                    />
                    <ReferenceLine x={0} stroke="#4b5563" />
                    <Bar dataKey="importance" radius={[0, 4, 4, 0]}>
                      {shapDrivers.map((entry, index) => (
                        <Cell key={`cell-${index}`} fill={entry.importance > 0 ? '#ef4444' : '#10b981'} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="p-8 text-center bg-[#151821] border border-[#272B36] rounded-lg space-y-1">
                <p className="text-sm font-semibold text-gray-300">Customer SHAP Explanation Unavailable</p>
                <p className="text-xs text-gray-500">
                  No stored SHAP feature contributions were returned for {detailQuery.data.customer_id}.
                </p>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Methodology Note */}
      <div className="dark-card p-6 space-y-3 border-border">
        <div className="flex items-center space-x-2 text-white font-bold text-sm">
          <ShieldCheck className="w-4 h-4 text-emerald-400" />
          <span>Decision Transparency &amp; Methodology</span>
        </div>
        <div className="p-3 bg-[#151821] rounded-lg border border-[#272B36] flex items-center space-x-2 text-xs text-gray-400">
          <Info className="w-4 h-4 text-gray-500 shrink-0" />
          <span>
            <strong>Methodology Note:</strong> Feature contributions explain an individual prediction&apos;s mathematical drivers; they do not prove causation or represent global feature importance.
          </span>
        </div>
      </div>
    </div>
  );
};
