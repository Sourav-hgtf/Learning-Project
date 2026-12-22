import type { CustomerDetailResponse } from '../types/api';

export interface ClassifiedCustomerError {
  kind: 'NOT_FOUND' | 'AUTH' | 'FORBIDDEN' | 'VALIDATION' | 'SERVER';
  title: string;
  detail: string;
  retryable: boolean;
}

export function classifyCustomerDetailError(error: unknown, customerId: string): ClassifiedCustomerError {
  const status = typeof (error as any)?.status === 'number' ? (error as any).status : undefined;
  const rawMessage =
    error instanceof Error && error.message ? error.message : `Unable to load customer '${customerId}'.`;

  if (status === 404) {
    return {
      kind: 'NOT_FOUND',
      title: 'Customer Not Found (404)',
      detail: rawMessage || `Customer '${customerId}' does not exist in the database.`,
      retryable: false,
    };
  }
  if (status === 401) {
    return {
      kind: 'AUTH',
      title: 'Authentication Required (401)',
      detail: rawMessage,
      retryable: false,
    };
  }
  if (status === 403) {
    return {
      kind: 'FORBIDDEN',
      title: 'Access Forbidden (403)',
      detail: rawMessage,
      retryable: false,
    };
  }
  if (status === 422) {
    return {
      kind: 'VALIDATION',
      title: 'Validation Failure (422)',
      detail: rawMessage,
      retryable: false,
    };
  }
  return {
    kind: 'SERVER',
    title: status ? `Server Error (${status})` : 'Network or Server Error',
    detail: rawMessage,
    retryable: true,
  };
}

export function isCustomerDetailMatchingId(
  data: Pick<CustomerDetailResponse, 'customer_id'> | undefined | null,
  routeCustomerId: string | undefined
): boolean {
  if (!data || !routeCustomerId) return false;
  return data.customer_id.trim().toLowerCase() === routeCustomerId.trim().toLowerCase();
}

const VALID_RISK_TIERS = new Set(['CRITICAL', 'HIGH', 'MEDIUM', 'LOW']);

export function normalizeRiskTierLabel(riskTier?: string | null): string {
  if (!riskTier || typeof riskTier !== 'string') return 'Unavailable';
  const trimmed = riskTier.trim();
  if (!trimmed) return 'Unavailable';
  const upper = trimmed.toUpperCase();
  if (!VALID_RISK_TIERS.has(upper)) return 'Unavailable';
  return trimmed;
}

export function getActionErrorMessage(error: unknown): string {
  const status = typeof (error as any)?.status === 'number' ? (error as any).status : undefined;
  const msg = error instanceof Error && error.message ? error.message : 'Failed to record retention action.';
  if (status === 401 || status === 403) {
    return `Authorization error (${status}): ${msg}`;
  }
  return msg;
}
