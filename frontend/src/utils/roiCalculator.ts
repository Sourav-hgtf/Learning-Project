export interface ScenarioROIInputs {
  target_customers: number;
  offer_cost_per_customer: number;
  campaign_cost: number;
  expected_success_rate: number;
  avg_customer_clv: number;
  clv_capture_ratio: number;
}

export interface ScenarioROIResults {
  total_investment: number;
  expected_saves: number;
  expected_revenue_saved: number;
  net_benefit: number;
  roi_ratio: number;
  roi_pct: number;
}

/**
 * Pure client-side what-if scenario calculator.
 * All outputs are deterministic projections derived solely from user-supplied assumptions.
 */
export function calculateScenarioROI(inputs: ScenarioROIInputs): ScenarioROIResults {
  const totalOfferCost = inputs.target_customers * inputs.offer_cost_per_customer;
  const total_investment = totalOfferCost + inputs.campaign_cost;
  const expected_saves = Math.round(inputs.target_customers * inputs.expected_success_rate);
  const expected_revenue_saved = Math.round(
    expected_saves * inputs.avg_customer_clv * inputs.clv_capture_ratio
  );
  const net_benefit = expected_revenue_saved - total_investment;
  const roi_ratio =
    total_investment > 0 ? Number((expected_revenue_saved / total_investment).toFixed(2)) : 0;
  const roi_pct =
    total_investment > 0 ? Number(((net_benefit / total_investment) * 100).toFixed(1)) : 0;

  return {
    total_investment,
    expected_saves,
    expected_revenue_saved,
    net_benefit,
    roi_ratio,
    roi_pct,
  };
}
