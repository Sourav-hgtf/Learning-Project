import type { ChurnPredictionResult } from '../api/predictions';

export function getRiskTierDialColor(riskTier?: string | null): string {
  switch ((riskTier || '').trim().toLowerCase()) {
    case 'critical':
      return '#ef4444';
    case 'high':
      return '#f97316';
    case 'medium':
      return '#f59e0b';
    case 'low':
      return '#10b981';
    default:
      return '#6b7280';
  }
}

export interface ClassifiedPredictionError {
  kind: 'NOT_FOUND' | 'VALIDATION' | 'AUTH' | 'SERVER';
  title: string;
  detail: string;
}

export function classifyPredictionError(error: unknown, customerId: string): ClassifiedPredictionError {
  const status = typeof (error as any)?.status === 'number' ? (error as any).status : undefined;
  const rawMessage = error instanceof Error && error.message ? error.message : 'Unable to retrieve stored prediction snapshot.';

  if (status === 404) {
    return {
      kind: 'NOT_FOUND',
      title: 'No Completed Prediction Snapshot Found (404)',
      detail: rawMessage || `No completed prediction snapshot exists for subscriber '${customerId}'.`,
    };
  }
  if (status === 422) {
    return {
      kind: 'VALIDATION',
      title: 'Data Quality Validation Blocked (422)',
      detail: rawMessage,
    };
  }
  if (status === 401 || status === 403) {
    return {
      kind: 'AUTH',
      title: `Authorization Error (${status})`,
      detail: rawMessage,
    };
  }
  return {
    kind: 'SERVER',
    title: status ? `Backend Service Error (${status})` : 'Backend Service Unavailable',
    detail: rawMessage,
  };
}

export function isPredictionResultMatchingCustomer(
  result: ChurnPredictionResult | null,
  activeSearchId: string
): boolean {
  if (!result || !activeSearchId) return false;
  return result.customer_id.trim().toLowerCase() === activeSearchId.trim().toLowerCase();
}
