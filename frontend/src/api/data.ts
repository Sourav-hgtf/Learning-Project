import { fetchApi } from './client';
import type { DataOverviewMetrics } from '../types';

export interface ScoringJobResponse {
  job_id: string;
  job_type: string;
  status: string;
  started_at: string;
  completed_at?: string | null;
  records_processed: number;
  records_succeeded: number;
  records_failed: number;
  scoring_run_id?: string | null;
  model_version?: string | null;
  message: string;
}

export const getDataOverview = async (): Promise<DataOverviewMetrics> => {
  return fetchApi<DataOverviewMetrics>(`/data/overview`);
};

export const triggerDataRefresh = async (): Promise<ScoringJobResponse> => {
  return fetchApi<ScoringJobResponse>(`/scoring-jobs`, {
    method: 'POST',
    body: JSON.stringify({ job_type: 'BATCH_SCORING', force_ingestion: true }),
  });
};
