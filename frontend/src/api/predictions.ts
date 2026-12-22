import { fetchApi } from './client';

export interface FeatureAttribution {
  feature_name: string;
  display_name?: string;
  feature_value: string | number;
  contribution: number;
  impact: 'Increase' | 'Decrease';
  direction?: 'INCREASES_CHURN' | 'DECREASES_CHURN';
  effect?: string;
  category?: string;
  importance?: number;
}

export interface DetailedExplanation {
  explanation_status: 'AVAILABLE' | 'UNAVAILABLE';
  base_value: number;
  top_positive_drivers: FeatureAttribution[];
  top_negative_drivers: FeatureAttribution[];
  all_drivers: FeatureAttribution[];
  summary: string;
  disclaimer: string;
}

export interface ChurnPredictionResult {
  prediction_id?: string;
  customer_id: string;
  churn_probability: number;
  risk_tier: 'Low' | 'Medium' | 'High' | 'Critical';
  confidence_score: number;
  threshold?: number;
  decision?: string;
  decision_reason?: string;
  model_name: string;
  model_version: string;
  scoring_run_id?: string | null;
  prediction_source?: string;
  prediction_timestamp: string;
  top_features: FeatureAttribution[];
  recommended_action?: string;
  explanation?: DetailedExplanation;
}

export interface PredictionHistoryItem extends ChurnPredictionResult {
  prediction_id: string;
  prediction: number;
  threshold: number;
}

export interface PredictionHistoryPaginatedResponse {
  items: PredictionHistoryItem[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}

export interface ScoringRunSummary {
  run_id: string;
  status: string;
  model_name: string;
  model_version: string;
  schema_version?: string | null;
  feature_contract_version?: string | null;
  total_records: number;
  successful_records: number;
  failed_records: number;
  error_summary?: string | null;
  triggered_by_user_id?: string | null;
  started_at?: string | null;
  completed_at?: string | null;
}

export interface ScoringRunListResponse {
  items: ScoringRunSummary[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}

export interface CustomerPredictionSnapshotItem {
  snapshot_id: string;
  scoring_run_id: string;
  customer_id: string;
  model_name: string;
  model_version: string;
  churn_probability?: number | null;
  risk_tier?: string | null;
  priority_score?: number | null;
  clv?: number | null;
  cluster_id?: number | null;
  threshold: number;
  status: string;
  error_reason?: string | null;
  prediction_timestamp: string;
  metadata?: Record<string, any> | null;
  shap_explanation?: any[] | Record<string, any> | null;
  recommendation?: Record<string, any> | null;
}

export interface CustomerPredictionHistoryResponse {
  customer_id: string;
  items: CustomerPredictionSnapshotItem[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}

export const predictCustomerChurn = async (customerId: string): Promise<ChurnPredictionResult> => {
  return fetchApi<ChurnPredictionResult>(`/predict`, {
    method: 'POST',
    body: JSON.stringify({ customer_id: customerId }),
  });
};

export const getPredictionHistory = async (
  page: number = 1,
  pageSize: number = 20,
  riskTier?: string,
  customerId?: string
): Promise<PredictionHistoryPaginatedResponse> => {
  let url = `/predictions/history?page=${page}&page_size=${pageSize}`;
  if (riskTier) url += `&risk_tier=${encodeURIComponent(riskTier)}`;
  if (customerId) url += `&customer_id=${encodeURIComponent(customerId)}`;
  return fetchApi<PredictionHistoryPaginatedResponse>(url);
};

export const getCustomerPredictionHistory = async (
  customerId: string
): Promise<PredictionHistoryItem[]> => {
  return fetchApi<PredictionHistoryItem[]>(`/customers/${encodeURIComponent(customerId)}/predictions`);
};

export const getScoringRuns = async (params: {
  page?: number;
  pageSize?: number;
  status?: string;
  modelVersion?: string;
} = {}): Promise<ScoringRunListResponse> => {
  const query = new URLSearchParams();
  query.append('page', String(params.page ?? 1));
  query.append('page_size', String(params.pageSize ?? 20));
  if (params.status) query.append('status', params.status);
  if (params.modelVersion) query.append('model_version', params.modelVersion);
  return fetchApi<ScoringRunListResponse>(`/scoring-runs?${query.toString()}`);
};

export const getScoringRunDetails = async (runId: string): Promise<ScoringRunSummary> => {
  return fetchApi<ScoringRunSummary>(`/scoring-runs/${encodeURIComponent(runId)}`);
};

export const getCustomerPredictionSnapshots = async (
  customerId: string,
  params: {
    page?: number;
    pageSize?: number;
    modelVersion?: string;
    startDate?: string;
    endDate?: string;
  } = {}
): Promise<CustomerPredictionHistoryResponse> => {
  const query = new URLSearchParams();
  query.append('page', String(params.page ?? 1));
  query.append('page_size', String(params.pageSize ?? 20));
  if (params.modelVersion) query.append('model_version', params.modelVersion);
  if (params.startDate) query.append('start_date', params.startDate);
  if (params.endDate) query.append('end_date', params.endDate);
  return fetchApi<CustomerPredictionHistoryResponse>(
    `/customers/${encodeURIComponent(customerId)}/prediction-snapshots?${query.toString()}`
  );
};

export const getCustomerLatestPredictionSnapshot = async (
  customerId: string
): Promise<CustomerPredictionSnapshotItem> => {
  return fetchApi<CustomerPredictionSnapshotItem>(
    `/customers/${encodeURIComponent(customerId)}/prediction-snapshots/latest`
  );
};
