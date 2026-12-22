import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';

import { fetchApi } from '../src/api/client.ts';
import { triggerDataRefresh } from '../src/api/data.ts';
import { promoteCandidateModel, promoteModel } from '../src/api/monitoring.ts';
import { predictCustomerChurn } from '../src/api/predictions.ts';

function setupBrowserGlobals() {
  const store = new Map<string, string>();
  const events: string[] = [];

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

  (globalThis as any).window = {
    dispatchEvent: (ev: { type: string }) => {
      events.push(ev.type);
      return true;
    },
  };

  return { store, events };
}

test('1. Centralized API client migration: no lib/apiClient.ts or direct fetch bypasses', () => {
  const srcRoot = path.resolve(import.meta.dirname, '..', 'src');
  assert.equal(fs.existsSync(path.join(srcRoot, 'lib', 'apiClient.ts')), false);

  const migratedPages = ['Dashboard.tsx', 'Customers.tsx', 'CustomerDetail.tsx', 'Segments.tsx'];
  for (const page of migratedPages) {
    const content = fs.readFileSync(path.join(srcRoot, 'pages', page), 'utf8');
    assert.match(content, /from ['"]\.\.\/api\/(client|customers|predictions|monitoring)['"]/);
    assert.doesNotMatch(content, /lib\/apiClient/);
    assert.doesNotMatch(content, /\bfetch\(/);
  }
});

test('2. Bearer token attachment when auth_token is present', async () => {
  const { store } = setupBrowserGlobals();
  store.set('auth_token', 'jwt-test-token-123');

  let capturedHeaders: Record<string, string> = {};
  (globalThis as any).fetch = async (_url: string, init: any) => {
    capturedHeaders = init.headers;
    return new Response(JSON.stringify({ ok: true }), { status: 200 });
  };

  const res = await fetchApi<{ ok: boolean }>('/health');
  assert.equal(res.ok, true);
  assert.equal(capturedHeaders.Authorization, 'Bearer jwt-test-token-123');
});

test('3. 401 unauthorized handling clears session and avoids refresh loop', async () => {
  const { store, events } = setupBrowserGlobals();
  store.set('auth_token', 'expired-jwt');
  store.set('refresh_token', 'refresh-jwt');
  store.set('auth_user', JSON.stringify({ email: 'a@b.com' }));

  (globalThis as any).fetch = async () =>
    new Response(JSON.stringify({ detail: 'Token expired' }), { status: 401 });

  await assert.rejects(() => fetchApi('/customers'), /Token expired/);
  assert.equal(store.has('auth_token'), false);
  assert.equal(store.has('refresh_token'), false);
  assert.equal(store.has('auth_user'), false);
  assert.deepEqual(events, ['auth:unauthorized']);

  // /auth/refresh and /auth/me 401 must not emit auth:unauthorized or wipe refresh_token before AuthContext refresh fallback
  events.length = 0;
  store.set('refresh_token', 'refresh-jwt-2');
  await assert.rejects(() => fetchApi('/auth/me'), /Token expired/);
  assert.equal(store.get('refresh_token'), 'refresh-jwt-2');
  assert.deepEqual(events, []);

  await assert.rejects(() => fetchApi('/auth/refresh', { method: 'POST' }), /Token expired/);
  assert.deepEqual(events, []);
});

test('4. Structured backend error parsing handles object and array details', async () => {
  setupBrowserGlobals();

  (globalThis as any).fetch = async () =>
    new Response(
      JSON.stringify({
        detail: {
          error_code: 'DATA_QUALITY_VALIDATION_FAILED',
          message: 'Critical data quality validation failed.',
        },
      }),
      { status: 422 }
    );
  await assert.rejects(() => fetchApi('/predict', { method: 'POST' }), /Critical data quality validation failed/);

  (globalThis as any).fetch = async () =>
    new Response(JSON.stringify({ detail: [{ msg: 'Field required' }] }), { status: 422 });
  await assert.rejects(() => fetchApi('/predict', { method: 'POST' }), /Field required/);
});

test('5. Prediction response contract includes scoring_run_id and prediction_source', async () => {
  setupBrowserGlobals();
  const payload = {
    prediction_id: 'pred-abc123',
    customer_id: 'C2C-000001',
    churn_probability: 0.78,
    risk_tier: 'Critical',
    confidence_score: 0.78,
    model_name: 'Candidate_GradientBoosting',
    model_version: 'v1788203728',
    scoring_run_id: 'run-uuid-001',
    prediction_source: 'STORED_SNAPSHOT',
    prediction_timestamp: '2026-12-22T12:00:00Z',
    top_features: [],
  };

  (globalThis as any).fetch = async () => new Response(JSON.stringify(payload), { status: 200 });
  const result = await predictCustomerChurn('C2C-000001');
  assert.equal(result.scoring_run_id, 'run-uuid-001');
  assert.equal(result.prediction_source, 'STORED_SNAPSHOT');
  assert.equal(result.model_version, 'v1788203728');
  assert.equal(result.risk_tier, 'Critical');
});

test('6. Model promotion response aligns with { status, promoted: { version, ... } }', async () => {
  setupBrowserGlobals();
  assert.equal(promoteModel, promoteCandidateModel);

  const backendResp = {
    status: 'SUCCESS',
    promoted: {
      model_name: 'ChurnXGBoost',
      version: 'v2_0_0',
      lifecycle_stage: 'PRODUCTION',
    },
  };
  (globalThis as any).fetch = async () => new Response(JSON.stringify(backendResp), { status: 200 });

  const res = await promoteModel('v2_0_0');
  assert.equal(res.status, 'SUCCESS');
  assert.equal(res.promoted.version, 'v2_0_0');
  assert.equal(res.promoted.model_name, 'ChurnXGBoost');
});

test('7. Scoring job response aligns with backend ScoringJobResponse fields', async () => {
  setupBrowserGlobals();
  const backendJob = {
    job_id: 'job-001',
    job_type: 'BATCH_SCORING',
    status: 'SUCCEEDED',
    started_at: '2026-12-22T12:00:00Z',
    completed_at: '2026-12-22T12:00:05Z',
    records_processed: 500,
    records_succeeded: 498,
    records_failed: 2,
    scoring_run_id: 'run-500',
    model_version: 'v2_0_0',
    message: 'Batch scoring completed',
  };
  (globalThis as any).fetch = async () => new Response(JSON.stringify(backendJob), { status: 200 });

  const res = await triggerDataRefresh();
  assert.equal(res.records_processed, 500);
  assert.equal(res.records_succeeded, 498);
  assert.equal(res.records_failed, 2);
  assert.equal(res.scoring_run_id, 'run-500');
  assert.equal(res.model_version, 'v2_0_0');
  assert.equal('records_ingested' in res, false);
});
