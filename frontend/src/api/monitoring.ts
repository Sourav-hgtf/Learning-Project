import { fetchApi } from './client';
import type { ModelMetricsResponse } from '../types';

export interface ActiveModelInfo {
  status: string;
  model_ready?: boolean;
  model_name: string;
  model_version: string;
  registered_at: string | null;
  model_status: string;
  evaluation_status?: 'EVALUATED' | 'NOT_EVALUATED' | string;
  evaluation_run_id?: string | null;
  metrics: {
    precision?: number | null;
    recall?: number | null;
    f1?: number | null;
    roc_auc?: number | null;
    pr_auc?: number | null;
  } | null;
  feature_count: number;
  hyperparameters: Record<string, any>;
  sha256: string | null;
  integrity_verified: boolean;
  threshold: number | null;
}

export interface FeatureDriftDetail {
  name: string;
  type: string;
  drift_score: number;
  p_value: number;
  drift_detected: boolean;
  severity: 'STABLE' | 'WARNING' | 'CRITICAL';
  status: 'STABLE' | 'DRIFTING';
  baseline_stats: {
    mean?: number;
    std?: number;
    min?: number;
    max?: number;
    sample_count?: number;
  };
  current_stats: {
    mean?: number;
    std?: number;
    min?: number;
    max?: number;
    sample_count?: number;
  };
}

export interface MonitoringAlert {
  severity: string;
  title: string;
  message: string;
  affected_features?: string[];
  timestamp: string;
}

export interface DriftStatusResponse {
  monitoring_id: string;
  status: 'STABLE' | 'WARNING' | 'CRITICAL' | 'INSUFFICIENT_DATA';
  overall_score: number;
  features_checked: number;
  features_drifted: number;
  model_name: string;
  model_version: string;
  timestamp: string;
  recommended_action: string;
  alerts: MonitoringAlert[];
  features: FeatureDriftDetail[];
}

export interface MonitoringHistoryItem {
  monitoring_id: string;
  timestamp: string;
  model_name: string;
  model_version: string;
  overall_status: string;
  overall_score: number;
  features_checked: number;
  features_drifted: number;
}

export interface PerformanceMetrics {
  accuracy: number | null;
  precision: number | null;
  recall: number | null;
  f1: number | null;
  roc_auc: number | null;
  pr_auc: number | null;
  log_loss?: number | null;
}

export interface OfflineEvaluationSummary {
  model_name: string | null;
  model_version: string | null;
  evaluation_run_id: string | null;
  registered_at: string | null;
  evaluation_status: 'EVALUATED' | 'NOT_EVALUATED' | string;
  precision: number | null;
  recall: number | null;
  f1: number | null;
  roc_auc: number | null;
  pr_auc: number | null;
  confusion_matrix: {
    tn: number;
    fp: number;
    fn: number;
    tp: number;
  } | null;
}

export interface PredictionStatistics {
  total_scored_subscribers: number;
  predicted_churn_rate_pct: number | null;
  probability_distribution: {
    min: number;
    max: number;
    mean: number;
    median: number;
    std: number;
  } | null;
  threshold: number;
}

export interface PerformanceMonitoringResponse {
  performance_id: string;
  status: 'HEALTHY' | 'WARNING' | 'CRITICAL' | 'UNAVAILABLE';
  evaluation_status?: 'EVALUATED' | 'NOT_EVALUATED' | string;
  registry_status?: string;
  integrity_verified?: boolean;
  model_name: string | null;
  model_version: string | null;
  threshold: number;
  timestamp: string;
  ground_truth_available: boolean;
  sample_count: number;
  offline_evaluation?: OfflineEvaluationSummary | null;
  prediction_statistics?: PredictionStatistics | null;
  metrics: PerformanceMetrics | null;
  baseline: {
    precision: number | null;
    recall: number | null;
    f1: number | null;
    roc_auc: number | null;
    pr_auc: number | null;
  } | null;
  deltas?: {
    precision_delta?: number | null;
    recall_delta?: number | null;
    f1_delta?: number | null;
    roc_auc_delta?: number | null;
    pr_auc_delta?: number | null;
  } | null;
  confusion_matrix?: {
    tn: number;
    fp: number;
    fn: number;
    tp: number;
  } | null;
  churn_rate_analysis?: {
    actual_churn_rate_pct: number;
    predicted_churn_rate_pct: number;
    churn_rate_diff_pct: number;
  };
  probability_distribution?: {
    min: number;
    max: number;
    mean: number;
    median: number;
    std: number;
  } | null;
  alerts: MonitoringAlert[];
  recommended_action: string;
}

export interface PerformanceHistoryItem {
  performance_id: string;
  timestamp: string;
  model_name: string;
  model_version: string;
  status: string;
  precision: number | null;
  recall: number | null;
  f1: number | null;
  roc_auc: number | null;
  pr_auc: number | null;
}

// Data Quality Interfaces (TASK 11)
export interface DataQualityIssueItem {
  field: string;
  issue_type: string;
  severity: 'CRITICAL' | 'ERROR' | 'WARNING' | 'INFO';
  message: string;
  value?: any;
}

export interface CustomerValidationResponse {
  customer_id: string;
  is_valid: boolean;
  has_critical_errors: boolean;
  can_proceed_to_inference: boolean;
  quality_score: number;
  quality_status: 'EXCELLENT' | 'GOOD' | 'WARNING' | 'CRITICAL';
  issues: DataQualityIssueItem[];
  issue_count: number;
  timestamp: string;
}

export interface FieldIssueSummary {
  field: string;
  issue_type: string;
  severity: string;
  affected_count: number;
  sample_message: string;
}

export interface DataQualityReportResponse {
  overall_quality_score: number;
  quality_status: 'EXCELLENT' | 'GOOD' | 'WARNING' | 'CRITICAL';
  total_records: number;
  valid_records: number;
  invalid_records: number;
  duplicate_count: number;
  missing_values_count: number;
  field_issues: FieldIssueSummary[];
  timestamp: string;
  alerts: { severity: string; title: string; message: string; timestamp: string }[];
}

export const getModelMetrics = async (): Promise<ModelMetricsResponse> => {
  return fetchApi<ModelMetricsResponse>(`/models/metrics`);
};

export const getActiveModelInfo = async (): Promise<ActiveModelInfo> => {
  return fetchApi<ActiveModelInfo>(`/model-info`);
};

export const getMonitoringStatus = async (): Promise<DriftStatusResponse> => {
  return fetchApi<DriftStatusResponse>(`/monitoring/status`);
};

export const getMonitoringHistory = async (): Promise<MonitoringHistoryItem[]> => {
  return fetchApi<MonitoringHistoryItem[]>(`/monitoring/history`);
};

export const runMonitoringScan = async (): Promise<{ status: string; run: DriftStatusResponse }> => {
  return fetchApi<{ status: string; run: DriftStatusResponse }>(`/monitoring/run`, {
    method: 'POST',
  });
};

export const getPerformanceMonitoring = async (): Promise<PerformanceMonitoringResponse> => {
  return fetchApi<PerformanceMonitoringResponse>(`/monitoring/performance`);
};

export const getPerformanceHistory = async (): Promise<PerformanceHistoryItem[]> => {
  return fetchApi<PerformanceHistoryItem[]>(`/monitoring/performance/history`);
};

export const runPerformanceScan = async (): Promise<{ status: string; run: PerformanceMonitoringResponse }> => {
  return fetchApi<{ status: string; run: PerformanceMonitoringResponse }>(`/monitoring/performance/run`, {
    method: 'POST',
  });
};

export const getDataQualityReport = async (): Promise<DataQualityReportResponse> => {
  return fetchApi<DataQualityReportResponse>(`/data-quality`);
};

export const getCustomerDataQuality = async (customerId: string): Promise<CustomerValidationResponse> => {
  return fetchApi<CustomerValidationResponse>(`/data-quality/customer/${customerId}`);
};

export const validateCustomerData = async (payload: Record<string, any>): Promise<CustomerValidationResponse> => {
  return fetchApi<CustomerValidationResponse>(`/data-quality/validate`, {
    method: 'POST',
    body: JSON.stringify(payload),
  });
};

export interface PromotedModelInfo {
  model_name: string;
  version: string;
  status?: string;
  lifecycle_stage?: string;
  registered_at?: string;
  schema_version?: string | null;
  feature_contract_version?: string | null;
  preprocessing_version?: string | null;
  [key: string]: any;
}

export interface PromoteModelResponse {
  status: string;
  promoted: PromotedModelInfo;
}

export const promoteCandidateModel = async (version: string): Promise<PromoteModelResponse> => {
  return fetchApi<PromoteModelResponse>(`/models/promote/${encodeURIComponent(version)}`, {
    method: 'POST',
  });
};

export const promoteModel = promoteCandidateModel;

// ── Observability / Operational Metrics (TASK 12) ───────────────────────────

export interface LatencyStats {
  avg_ms: number;
  min_ms: number;
  max_ms: number;
  count: number;
}

export interface OperationalMetrics {
  collected_at: string;
  uptime_seconds: number;
  api: {
    requests_total: number;
    errors_total: number;
    error_rate: number;
    latency: LatencyStats;
  };
  predictions: {
    requests_total: number;
    errors_total: number;
    latency: LatencyStats;
  };
  data_quality: {
    failures_total: number;
  };
  model: {
    load_total: number;
    integrity_failures_total: number;
  };
  monitoring: {
    drift_alerts_total: number;
  };
  endpoints: Record<string, { total: number; errors: number }>;
}

export interface OperationalMetricsResponse {
  status: string;
  service: string;
  version: string;
  environment: string;
  metrics: OperationalMetrics;
}

export interface AuditEvent {
  id: number;
  timestamp: string;
  actor_email: string;
  actor_role: string;
  action: string;
  target_resource: string;
  details: string | null;
  request_id: string | null;
  model_version: string | null;
  event_type: string | null;
  status: string;
}

export interface AuditEventsResponse {
  total: number;
  limit: number;
  filters: {
    event_type: string | null;
    status: string | null;
    model_version: string | null;
    since: string | null;
    until: string | null;
  };
  events: AuditEvent[];
}

export const getOperationalMetrics = async (): Promise<OperationalMetricsResponse> => {
  return fetchApi<OperationalMetricsResponse>(`/metrics`);
};

export const getAuditEvents = async (params?: {
  limit?: number;
  event_type?: string;
  status?: string;
  model_version?: string;
  since?: string;
  until?: string;
}): Promise<AuditEventsResponse> => {
  const query = new URLSearchParams();
  if (params?.limit) query.set('limit', String(params.limit));
  if (params?.event_type) query.set('event_type', params.event_type);
  if (params?.status) query.set('status', params.status);
  if (params?.model_version) query.set('model_version', params.model_version);
  if (params?.since) query.set('since', params.since);
  if (params?.until) query.set('until', params.until);
  const qs = query.toString() ? `?${query.toString()}` : '';
  return fetchApi<AuditEventsResponse>(`/audit/events${qs}`);
};

