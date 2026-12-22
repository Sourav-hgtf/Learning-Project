import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';

import { ApiError } from '../src/api/client.ts';
import {
  getCustomerLatestPredictionSnapshot,
  getCustomerPredictionSnapshots,
  getPredictionHistory,
  getScoringRunDetails,
  getScoringRuns,
  predictCustomerChurn,
} from '../src/api/predictions.ts';
import {
  classifyPredictionError,
  getRiskTierDialColor,
  isPredictionResultMatchingCustomer,
} from '../src/utils/predictionHelpers.ts';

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

test('1. Predictions.tsx removes live-inference phrasing and displays stored snapshot fields', () => {
  const srcRoot = path.resolve(import.meta.dirname, '..', 'src');
  const content = fs.readFileSync(path.join(srcRoot, 'pages', 'Predictions.tsx'), 'utf8');

  assert.doesNotMatch(content, /Real-time Churn Prediction/);
  assert.doesNotMatch(content, /Executing production ML inference/);
  assert.match(content, /Stored Snapshot Lookup/);
  assert.match(content, /prediction_source/);
  assert.match(content, /scoring_run_id/);
  assert.match(content, /getRiskTierDialColor\(result\.risk_tier\)/);
});

test('2 & 3. predictCustomerChurn preserves prediction_source, scoring_run_id, and exact model version', async () => {
  setupGlobals();
  const payload = {
    prediction_id: 'pred-123',
    customer_id: 'C2C-000042',
    churn_probability: 0.61,
    risk_tier: 'High',
    confidence_score: 0.61,
    model_name: 'ModelV1',
    model_version: 'v1_0_0',
    scoring_run_id: 'run-v1-001',
    prediction_source: 'STORED_SNAPSHOT',
    prediction_timestamp: '2026-12-22T10:00:00Z',
    top_features: [],
  };
  (globalThis as any).fetch = async () => new Response(JSON.stringify(payload), { status: 200 });

  const res = await predictCustomerChurn('C2C-000042');
  assert.equal(res.prediction_source, 'STORED_SNAPSHOT');
  assert.equal(res.scoring_run_id, 'run-v1-001');
  assert.equal(res.model_name, 'ModelV1');
  assert.equal(res.model_version, 'v1_0_0');
});

test('4. Risk dial colors derive strictly from backend risk_tier', () => {
  assert.equal(getRiskTierDialColor('Critical'), '#ef4444');
  assert.equal(getRiskTierDialColor('High'), '#f97316');
  assert.equal(getRiskTierDialColor('Medium'), '#f59e0b');
  assert.equal(getRiskTierDialColor('Low'), '#10b981');
  assert.equal(getRiskTierDialColor(undefined), '#6b7280');
});

test('5 & 6. Missing snapshot (404) and 401/403/422/5xx errors are classified with backend detail', () => {
  const err404 = classifyPredictionError(new ApiError('No completed prediction snapshot found.', 404), 'C2C-999');
  assert.equal(err404.kind, 'NOT_FOUND');
  assert.match(err404.detail, /No completed prediction snapshot/);

  const err422 = classifyPredictionError(new ApiError('Critical data quality failed.', 422), 'C2C-999');
  assert.equal(err422.kind, 'VALIDATION');
  assert.match(err422.detail, /Critical data quality/);

  const err401 = classifyPredictionError(new ApiError('Token expired', 401), 'C2C-999');
  assert.equal(err401.kind, 'AUTH');

  const err403 = classifyPredictionError(new ApiError('Forbidden', 403), 'C2C-999');
  assert.equal(err403.kind, 'AUTH');

  const err503 = classifyPredictionError(new ApiError('Service unavailable', 503), 'C2C-999');
  assert.equal(err503.kind, 'SERVER');
});

test('7. Scoring-run list and detail endpoints integrate with exact query params', async () => {
  setupGlobals();
  const capturedUrls: string[] = [];
  (globalThis as any).fetch = async (url: string) => {
    capturedUrls.push(url);
    if (url.includes('/scoring-runs/run-1')) {
      return new Response(
        JSON.stringify({
          run_id: 'run-1',
          status: 'SUCCEEDED',
          model_name: 'ChurnXGBoost',
          model_version: 'v2_0_0',
          total_records: 500,
          successful_records: 500,
          failed_records: 0,
        }),
        { status: 200 }
      );
    }
    return new Response(
      JSON.stringify({ items: [], total: 0, page: 2, page_size: 15, total_pages: 1 }),
      { status: 200 }
    );
  };

  await getScoringRuns({ page: 2, pageSize: 15, status: 'SUCCEEDED', modelVersion: 'v2_0_0' });
  assert.match(capturedUrls[0], /\/scoring-runs\?page=2&page_size=15&status=SUCCEEDED&model_version=v2_0_0$/);

  const detail = await getScoringRunDetails('run-1');
  assert.equal(detail.run_id, 'run-1');
  assert.equal(detail.successful_records, 500);
});

test('8. Customer snapshot history and latest snapshot endpoints integrate accurately', async () => {
  setupGlobals();
  const capturedUrls: string[] = [];
  (globalThis as any).fetch = async (url: string) => {
    capturedUrls.push(url);
    if (url.endsWith('/prediction-snapshots/latest')) {
      return new Response(
        JSON.stringify({
          snapshot_id: 'snap-1',
          scoring_run_id: 'run-1',
          customer_id: 'C2C-000001',
          model_name: 'ChurnXGBoost',
          model_version: 'v2_0_0',
          churn_probability: 0.42,
          risk_tier: 'Medium',
          threshold: 0.5,
          status: 'SUCCEEDED',
          prediction_timestamp: '2026-12-22T12:00:00Z',
        }),
        { status: 200 }
      );
    }
    return new Response(
      JSON.stringify({ customer_id: 'C2C-000001', items: [], total: 0, page: 1, page_size: 15, total_pages: 1 }),
      { status: 200 }
    );
  };

  await getCustomerPredictionSnapshots('C2C-000001', { page: 1, pageSize: 15, modelVersion: 'v2_0_0' });
  assert.match(capturedUrls[0], /\/customers\/C2C-000001\/prediction-snapshots\?page=1&page_size=15&model_version=v2_0_0$/);

  const latest = await getCustomerLatestPredictionSnapshot('C2C-000001');
  assert.equal(latest.scoring_run_id, 'run-1');
  assert.equal(latest.model_version, 'v2_0_0');
});

test('9. Lookup history remains separate from batch scoring runs', async () => {
  setupGlobals();
  let capturedUrl = '';
  (globalThis as any).fetch = async (url: string) => {
    capturedUrl = url;
    return new Response(
      JSON.stringify({ items: [], total: 0, page: 1, page_size: 15, total_pages: 1 }),
      { status: 200 }
    );
  };
  await getPredictionHistory(1, 15, 'High', 'C2C-000001');
  assert.match(capturedUrl, /\/predictions\/history\?page=1&page_size=15&risk_tier=High&customer_id=C2C-000001$/);

  const srcRoot = path.resolve(import.meta.dirname, '..', 'src');
  const histPage = fs.readFileSync(path.join(srcRoot, 'pages', 'PredictionHistory.tsx'), 'utf8');
  assert.match(histPage, /Batch Scoring Runs/);
  assert.match(histPage, /Customer Snapshots/);
  assert.match(histPage, /Lookup History/);
});

test('10. Stale customer response protection rejects mismatched customer IDs', () => {
  const resultForA = {
    customer_id: 'C2C-000001',
    churn_probability: 0.8,
    risk_tier: 'Critical' as const,
    confidence_score: 0.8,
    model_name: 'ModelV1',
    model_version: 'v1',
    prediction_timestamp: '2026-12-22T12:00:00Z',
    top_features: [],
  };
  assert.equal(isPredictionResultMatchingCustomer(resultForA, 'c2c-000001'), true);
  assert.equal(isPredictionResultMatchingCustomer(resultForA, 'C2C-000002'), false);
  assert.equal(isPredictionResultMatchingCustomer(null, 'C2C-000001'), false);
});
