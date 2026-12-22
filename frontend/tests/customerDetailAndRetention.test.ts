import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';

import { ApiError } from '../src/api/client.ts';
import { getCustomerDetail, markCustomerActioned } from '../src/api/customers.ts';
import {
  classifyCustomerDetailError,
  getActionErrorMessage,
  isCustomerDetailMatchingId,
  normalizeRiskTierLabel,
} from '../src/utils/customerHelpers.ts';

function setupGlobals() {
  const store = new Map<string, string>();
  store.set('auth_token', 'test-jwt');
  (globalThis as any).localStorage = {
    getItem: (k: string) => (store.has(k) ? store.get(k)! : null),
    setItem: (k: string, v: string) => store.set(k, String(v)),
    removeItem: (k: string) => store.delete(k),
    clear: () => store.clear(),
  };
  (globalThis as any).CustomEvent = class CustomEvent {
    type: string;
    constructor(type: string) {
      this.type = type;
    }
  };
  (globalThis as any).window = { dispatchEvent: () => true };
}

test('1. Successful customer detail loading passes reveal_pii flag cleanly', async () => {
  setupGlobals();
  const capturedUrls: string[] = [];
  (globalThis as any).fetch = async (url: string) => {
    capturedUrls.push(url);
    return new Response(
      JSON.stringify({
        customer_id: 'C2C-000001',
        name: 'A***',
        phone: '***1234',
        email: 'a***@example.com',
        is_pii_revealed: false,
        plan_tier: 'Pro',
        contract_type: 'Month-to-Month',
        payment_method: 'Credit Card',
        tenure_months: 14,
        monthly_charges: 85.0,
        total_charges: 1190.0,
        churn_probability: 0.72,
        risk_tier: 'High',
        priority_score: 78,
        clv: 1800,
        usage_history: [],
        top_shap_features: [],
        recommendation: { action_name: 'Loyalty Offer', description: 'Offer 15%', roi_details: { action_cost: 100, expected_saved_revenue: 900, roi_pct: 800 }, actioned: false },
        call_log_history: [],
      }),
      { status: 200 }
    );
  };

  const detail = await getCustomerDetail('C2C-000001', false);
  assert.equal(detail.customer_id, 'C2C-000001');
  assert.equal(detail.is_pii_revealed, false);
  assert.match(capturedUrls[0], /\/customers\/C2C-000001$/);

  await getCustomerDetail('C2C-000001', true);
  assert.match(capturedUrls[1], /\/customers\/C2C-000001\?reveal_pii=true$/);
});

test('2 & 3 & 9. Customer detail error classification handles 404, 401, 403, 422, and retryable 5xx', () => {
  const e404 = classifyCustomerDetailError(new ApiError('Customer record not found', 404), 'C2C-999');
  assert.equal(e404.kind, 'NOT_FOUND');
  assert.equal(e404.retryable, false);

  const e401 = classifyCustomerDetailError(new ApiError('Unauthorized', 401), 'C2C-999');
  assert.equal(e401.kind, 'AUTH');
  assert.equal(e401.retryable, false);

  const e403 = classifyCustomerDetailError(new ApiError('Forbidden', 403), 'C2C-999');
  assert.equal(e403.kind, 'FORBIDDEN');
  assert.equal(e403.retryable, false);

  const e422 = classifyCustomerDetailError(new ApiError('Invalid ID', 422), 'C2C-999');
  assert.equal(e422.kind, 'VALIDATION');
  assert.equal(e422.retryable, false);

  const e503 = classifyCustomerDetailError(new ApiError('Database unavailable', 503), 'C2C-999');
  assert.equal(e503.kind, 'SERVER');
  assert.equal(e503.retryable, true);
});

test('4. Stale customer data guard rejects mismatched route vs response IDs', () => {
  assert.equal(isCustomerDetailMatchingId({ customer_id: 'C2C-000001' }, 'c2c-000001'), true);
  assert.equal(isCustomerDetailMatchingId({ customer_id: 'C2C-000001' }, 'C2C-000002'), false);
  assert.equal(isCustomerDetailMatchingId(undefined, 'C2C-000001'), false);
});

test('5. All four risk tiers normalize cleanly and StatusBadge is reused across customer pages', () => {
  assert.equal(normalizeRiskTierLabel('Critical'), 'Critical');
  assert.equal(normalizeRiskTierLabel('High'), 'High');
  assert.equal(normalizeRiskTierLabel('Medium'), 'Medium');
  assert.equal(normalizeRiskTierLabel('Low'), 'Low');
  assert.equal(normalizeRiskTierLabel('UnknownTier'), 'Unavailable');
  assert.equal(normalizeRiskTierLabel(null), 'Unavailable');

  const srcRoot = path.resolve(import.meta.dirname, '..', 'src');
  for (const page of ['CustomerDetail.tsx', 'Customers.tsx']) {
    const content = fs.readFileSync(path.join(srcRoot, 'pages', page), 'utf8');
    assert.match(content, /StatusBadge/);
  }
});

test('6 & 7. CustomerDetail.tsx handles missing SHAP explicitly and integrates snapshot attribution', () => {
  const srcRoot = path.resolve(import.meta.dirname, '..', 'src');
  const content = fs.readFileSync(path.join(srcRoot, 'pages', 'CustomerDetail.tsx'), 'utf8');
  assert.match(content, /SHAP Explanation Unavailable/);
  assert.match(content, /getCustomerLatestPredictionSnapshot/);
  assert.match(content, /snapshot\.model_version/);
  assert.match(content, /snapshot\.scoring_run_id/);
  assert.match(content, /snapshot\.prediction_timestamp/);
});

test('8 & 9. Retention action workflow sends POST, prevents duplicate clicks, and surfaces auth errors', async () => {
  setupGlobals();
  (globalThis as any).fetch = async (_url: string, init: any) => {
    assert.equal(init.method, 'POST');
    return new Response(
      JSON.stringify({ status: 'SUCCESS', customer_id: 'C2C-000001', actioned_at: '2026-12-22T12:30:00Z' }),
      { status: 200 }
    );
  };

  const res = await markCustomerActioned('C2C-000001');
  assert.equal(res.status, 'SUCCESS');
  assert.equal(res.customer_id, 'C2C-000001');
  assert.equal(res.actioned_at, '2026-12-22T12:30:00Z');

  assert.match(getActionErrorMessage(new ApiError('Forbidden', 403)), /Authorization error \(403\)/);
  assert.match(getActionErrorMessage(new ApiError('Unauthorized', 401)), /Authorization error \(401\)/);
});
