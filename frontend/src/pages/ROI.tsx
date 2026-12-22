import React, { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { DollarSign, Award, ShieldCheck, Sliders, TrendingUp, Info, AlertTriangle } from 'lucide-react';
import { getRetentionStrategies, RetentionStrategyGroup } from '../api/retention';
import { calculateScenarioROI, ScenarioROIInputs } from '../utils/roiCalculator';
import { MetricCard } from '../components/common/MetricCard';
import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, CartesianGrid, Cell } from 'recharts';

export const ROI: React.FC = () => {
  const retentionQuery = useQuery({
    queryKey: ['roi-retention-exposure'],
    queryFn: () => getRetentionStrategies(),
    retry: false,
  });

  // Explicit user-editable what-if scenario assumptions (never presented as measured business results)
  const [inputs, setInputs] = useState<ScenarioROIInputs>({
    target_customers: 200,
    offer_cost_per_customer: 50,
    campaign_cost: 5000,
    expected_success_rate: 0.25,
    avg_customer_clv: 1000,
    clv_capture_ratio: 0.4,
  });

  const results = calculateScenarioROI(inputs);

  const waterfallData = [
    { stage: 'Campaign Cost', amount: -inputs.campaign_cost },
    { stage: 'Retention Offers', amount: -(inputs.target_customers * inputs.offer_cost_per_customer) },
    { stage: 'Simulated Revenue Saved', amount: results.expected_revenue_saved },
    { stage: 'Simulated Net Value', amount: results.net_benefit },
  ];

  const tierGroups: RetentionStrategyGroup[] = retentionQuery.data ?? [];
  const totalExposureAtRisk = tierGroups.reduce((sum: number, g: RetentionStrategyGroup) => sum + g.revenue_at_risk, 0);
  const totalCustomers = tierGroups.reduce((sum: number, g: RetentionStrategyGroup) => sum + g.customer_count, 0);

  return (
    <div className="p-8 space-y-8 max-w-7xl mx-auto">
      <div>
        <div className="flex flex-wrap items-center gap-3">
          <h1 className="text-2xl font-bold tracking-tight text-white flex items-center space-x-2">
            <DollarSign className="w-6 h-6 text-emerald-400" />
            <span>Retention Exposure &amp; What-If ROI Scenario Simulator</span>
          </h1>
          <span className="text-[11px] font-mono px-2.5 py-0.5 rounded-full bg-amber-500/15 text-amber-300 border border-amber-500/30">
            Client-Side Scenario Simulation
          </span>
        </div>
        <p className="text-xs text-gray-400 mt-1">
          Separates backend-persisted customer revenue exposure (<span className="font-mono">/retention/recommendations</span>) from client-side what-if scenario projections.
        </p>
      </div>

      {/* Section 1: Backend-Persisted Retention Exposure & Rule-Based Estimates */}
      <div className="dark-card p-6 space-y-4 border-border">
        <div className="flex items-center justify-between flex-wrap gap-2">
          <div>
            <h2 className="text-sm font-bold text-white uppercase tracking-wider">
              Persisted Exposure &amp; Backend Rule Estimates
            </h2>
            <p className="text-[11px] text-gray-400 mt-0.5">
              Subscriber counts &amp; annualized revenue at risk reflect scored database rows (with tier config fallback if empty); estimated cost, expected saves, and expected ROI are rule-based projections—not measured historical outcomes.
            </p>
          </div>
          <span className="text-xs font-mono text-gray-400">
            Source: GET /api/v1/retention/recommendations
          </span>
        </div>

        {retentionQuery.isLoading ? (
          <div className="text-xs text-gray-400">Loading persisted retention exposure...</div>
        ) : retentionQuery.isError ? (
          <div className="p-4 rounded-lg bg-red-950/30 border border-red-500/30 text-xs text-red-300 flex items-center space-x-2">
            <AlertTriangle className="w-4 h-4 text-red-400 shrink-0" />
            <span>
              Failed to load backend retention exposure: {retentionQuery.error instanceof Error ? retentionQuery.error.message : 'Backend error'}
            </span>
          </div>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
            <div className="bg-[#1A1D24] p-4 rounded-lg border border-[#272B36]">
              <span className="text-[10px] uppercase font-bold text-gray-400">Scored Subscribers</span>
              <p className="text-xl font-extrabold text-white mt-1">{totalCustomers.toLocaleString()}</p>
              <span className="text-[10px] text-gray-500">Observed DB count</span>
            </div>
            <div className="bg-[#1A1D24] p-4 rounded-lg border border-[#272B36]">
              <span className="text-[10px] uppercase font-bold text-gray-400">Annualized Exposure</span>
              <p className="text-xl font-extrabold text-amber-400 mt-1">₹{totalExposureAtRisk.toLocaleString()}</p>
              <span className="text-[10px] text-gray-500">12× monthly charges</span>
            </div>
            {tierGroups.slice(0, 3).map((g: RetentionStrategyGroup) => (
              <div key={g.risk_tier} className="bg-[#1A1D24] p-4 rounded-lg border border-[#272B36] space-y-1">
                <span className="text-[10px] uppercase font-bold text-gray-400">{g.risk_tier} Tier Exposure</span>
                <p className="text-lg font-extrabold text-white">₹{g.revenue_at_risk.toLocaleString()}</p>
                <div className="text-[10px] text-gray-400">
                  {g.customer_count} subscribers • Est. ROI: <strong className="text-amber-300">{g.expected_roi}</strong> (backend estimate)
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Section 2: Explicit Scenario Simulation Disclaimer */}
      <div className="p-4 rounded-xl bg-amber-950/20 border border-amber-500/30 flex items-start space-x-3 text-xs text-amber-200">
        <Info className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
        <div>
          <strong>Scenario Simulation Disclosure:</strong> The metrics below are <strong>not measured historical ROI</strong>. They are client-side scenario calculations computed strictly from your slider assumptions using:{' '}
          <span className="font-mono text-[11px]">
            Saved Revenue = round(Target Customers × Success Rate) × Avg CLV × {(inputs.clv_capture_ratio * 100).toFixed(0)}% CLV Capture
          </span>.
        </div>
      </div>

      {/* Top Simulated Metric Cards (no fake change deltas) */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard
          label="Simulated Outlay"
          value={`₹${results.total_investment.toLocaleString()}`}
          description="Campaign + Offer Assumption"
          icon={DollarSign}
          variant="warning"
        />
        <MetricCard
          label="Simulated Revenue Saved"
          value={`₹${results.expected_revenue_saved.toLocaleString()}`}
          description="Scenario projection only"
          icon={ShieldCheck}
          variant="success"
        />
        <MetricCard
          label="Simulated Customers Saved"
          value={results.expected_saves.toLocaleString()}
          description={`At ${(inputs.expected_success_rate * 100).toFixed(0)}% assumed save rate`}
          icon={Award}
          variant="secondary"
        />
        <MetricCard
          label="Simulated ROI"
          value={`${results.roi_pct}%`}
          description={`Ratio: ${results.roi_ratio}x (simulated)`}
          icon={TrendingUp}
          variant="primary"
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Interactive Scenario Assumptions Form */}
        <div className="dark-card p-6 space-y-5 border-primary/30">
          <div className="flex items-center space-x-2 text-primary font-bold text-sm">
            <Sliders className="w-4 h-4" />
            <span>Scenario Assumptions (User-Provided)</span>
          </div>

          <div className="space-y-4 text-xs">
            <div>
              <div className="flex justify-between text-gray-300 font-semibold mb-1">
                <span>Targeted Customers</span>
                <span className="text-primary font-bold">{inputs.target_customers.toLocaleString()}</span>
              </div>
              <input
                type="range"
                min="50"
                max="5000"
                step="50"
                value={inputs.target_customers}
                onChange={(e) => setInputs({ ...inputs, target_customers: Number(e.target.value) })}
                className="w-full accent-primary"
              />
            </div>

            <div>
              <div className="flex justify-between text-gray-300 font-semibold mb-1">
                <span>Offer Cost / Customer</span>
                <span className="text-primary font-bold">₹{inputs.offer_cost_per_customer}</span>
              </div>
              <input
                type="range"
                min="10"
                max="500"
                step="10"
                value={inputs.offer_cost_per_customer}
                onChange={(e) => setInputs({ ...inputs, offer_cost_per_customer: Number(e.target.value) })}
                className="w-full accent-primary"
              />
            </div>

            <div>
              <div className="flex justify-between text-gray-300 font-semibold mb-1">
                <span>Fixed Campaign Overhead</span>
                <span className="text-primary font-bold">₹{inputs.campaign_cost.toLocaleString()}</span>
              </div>
              <input
                type="range"
                min="0"
                max="150000"
                step="5000"
                value={inputs.campaign_cost}
                onChange={(e) => setInputs({ ...inputs, campaign_cost: Number(e.target.value) })}
                className="w-full accent-primary"
              />
            </div>

            <div>
              <div className="flex justify-between text-gray-300 font-semibold mb-1">
                <span>Assumed Save Rate</span>
                <span className="text-emerald-400 font-bold">{(inputs.expected_success_rate * 100).toFixed(0)}%</span>
              </div>
              <input
                type="range"
                min="0.05"
                max="0.70"
                step="0.05"
                value={inputs.expected_success_rate}
                onChange={(e) => setInputs({ ...inputs, expected_success_rate: Number(e.target.value) })}
                className="w-full accent-emerald-400"
              />
            </div>

            <div>
              <div className="flex justify-between text-gray-300 font-semibold mb-1">
                <span>Assumed Avg Customer CLV</span>
                <span className="text-primary font-bold">₹{inputs.avg_customer_clv.toLocaleString()}</span>
              </div>
              <input
                type="range"
                min="200"
                max="5000"
                step="100"
                value={inputs.avg_customer_clv}
                onChange={(e) => setInputs({ ...inputs, avg_customer_clv: Number(e.target.value) })}
                className="w-full accent-primary"
              />
            </div>
          </div>

          <div className="pt-3 border-t border-border bg-surfaceElevated p-3 rounded-lg space-y-1">
            <span className="text-[10px] text-gray-400 block">Simulated Net Scenario Value</span>
            <div className="text-lg font-extrabold text-emerald-400">₹{results.net_benefit.toLocaleString()}</div>
          </div>
        </div>

        {/* Scenario Financial Waterfall Chart */}
        <div className="dark-card p-6 space-y-4 lg:col-span-2">
          <h2 className="text-sm font-bold text-white uppercase tracking-wider">
            Simulated Scenario Financial Breakdown (Not Actuals)
          </h2>

          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={waterfallData} margin={{ top: 20, right: 30, left: 20, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1f2d47" />
                <XAxis dataKey="stage" stroke="#9ca3af" fontSize={11} />
                <YAxis stroke="#6b7280" fontSize={11} tickFormatter={(val) => `₹${(val / 1000).toFixed(0)}k`} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#111726', borderColor: '#1f2d47', borderRadius: '8px', color: '#fff' }}
                  formatter={(val: any) => [`₹${Number(val).toLocaleString()}`, 'Simulated Amount']}
                />
                <Bar dataKey="amount" radius={[4, 4, 0, 0]}>
                  {waterfallData.map((entry, index) => (
                    <Cell key={`cell-${index}`} fill={entry.amount >= 0 ? '#10b981' : '#ef4444'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
};
