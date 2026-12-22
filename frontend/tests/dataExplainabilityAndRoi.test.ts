import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';

import { triggerDataRefresh } from '../src/api/data.ts';
import { getScoringRuns } from '../src/api/predictions.ts';
import { calculateScenarioROI } from '../src/utils/roiCalculator.ts';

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

test('Data Management: renders real scoring job fields, loading/empty/error states, and removes /data/overview & false upload', async () => {
  setupGlobals();
  const srcRoot = path.resolve(import.meta.dirname, '..', 'src');
  const dmPage = fs.readFileSync(path.join(srcRoot, 'pages', 'DataManagement.tsx'), 'utf8');
  const dmApi = fs.readFileSync(path.join(srcRoot, 'api', 'data.ts'), 'utf8');

  assert.doesNotMatch(dmPage, /getDataOverview/);
  assert.doesNotMatch(dmApi, /\/data\/overview/);
  assert.doesNotMatch(dmPage, /Upload New Parquet/);
  assert.match(dmPage, /Parquet Upload Unavailable/);
  assert.match(dmPage, /records_processed/);
  assert.match(dmPage, /records_succeeded/);
  assert.match(dmPage, /records_failed/);
  assert.match(dmPage, /scoring_run_id/);
  assert.match(dmPage, /model_version/);
  assert.match(dmPage, /dqQuery\.isLoading/);
  assert.match(dmPage, /dqQuery\.isError/);
  assert.match(dmPage, /No evaluated customer records found/);

  (globalThis as any).fetch = async () =>
    new Response(
      JSON.stringify({
        job_id: 'job-99',
        job_type: 'BATCH_SCORING',
        status: 'SUCCEEDED',
        started_at: '2026-12-22T12:00:00Z',
        records_processed: 500,
        records_succeeded: 495,
        records_failed: 5,
        scoring_run_id: 'run-99',
        model_version: 'v2_0_0',
        message: 'Done',
      }),
      { status: 200 }
    );
  const job = await triggerDataRefresh();
  assert.equal(job.scoring_run_id, 'run-99');
  assert.equal(job.records_succeeded, 495);

  (globalThis as any).fetch = async () =>
    new Response(JSON.stringify({ detail: 'Scoring service unavailable' }), { status: 503 });
  await assert.rejects(() => triggerDataRefresh(), /Scoring service unavailable/);
});

test('Explainability: removes hardcoded global SHAP values and renders explicit unavailable state + live customer SHAP', () => {
  const srcRoot = path.resolve(import.meta.dirname, '..', 'src');
  const explPage = fs.readFileSync(path.join(srcRoot, 'pages', 'Explainability.tsx'), 'utf8');

  assert.doesNotMatch(explPage, /globalRiskDrivers/);
  assert.doesNotMatch(explPage, /\+42% Risk Impact/);
  assert.doesNotMatch(explPage, /-32% avg drop/);
  assert.match(explPage, /GLOBAL_SHAP_UNAVAILABLE/);
  assert.match(explPage, /getCustomerDetail/);
  assert.match(explPage, /Customer SHAP Explanation Unavailable/);
});

test('ROI: removes mocks/roi and unsupported /roi/* endpoints, discloses scenario assumptions', () => {
  const srcRoot = path.resolve(import.meta.dirname, '..', 'src');
  assert.equal(fs.existsSync(path.join(srcRoot, 'mocks', 'roi.ts')), false);
  assert.equal(fs.existsSync(path.join(srcRoot, 'api', 'roi.ts')), false);

  const roiPage = fs.readFileSync(path.join(srcRoot, 'pages', 'ROI.tsx'), 'utf8');
  assert.doesNotMatch(roiPage, /mocks\/roi/);
  assert.doesNotMatch(roiPage, /\/roi\/simulate/);
  assert.doesNotMatch(roiPage, /\/roi\/waterfall/);
  assert.doesNotMatch(roiPage, /change=\{\+14\.2\}/);
  assert.match(roiPage, /Client-Side Scenario Simulation/);
  assert.match(roiPage, /not measured historical ROI/i);
  assert.match(roiPage, /getRetentionStrategies/);

  const sim = calculateScenarioROI({
    target_customers: 200,
    offer_cost_per_customer: 50,
    campaign_cost: 5000,
    expected_success_rate: 0.25,
    avg_customer_clv: 1000,
    clv_capture_ratio: 0.4,
  });
  assert.equal(sim.total_investment, 15000);
  assert.equal(sim.expected_saves, 50);
  assert.equal(sim.expected_revenue_saved, 20000);
  assert.equal(sim.net_benefit, 5000);
  assert.match(roiPage, /backend estimate/i);
  assert.match(roiPage, /rule-based projections/i);
});

test('Data Management Remediation: ScoringRunSummary and ScoringJobResponse contracts remain distinct and null-safe', async () => {
  setupGlobals();
  const srcRoot = path.resolve(import.meta.dirname, '..', 'src');
  const dmPage = fs.readFileSync(path.join(srcRoot, 'pages', 'DataManagement.tsx'), 'utf8');

  // Scoring runs section uses ScoringRunSummary fields (total_records, successful_records, failed_records, error_summary)
  assert.match(dmPage, /GET \/scoring-runs \(ScoringRunSummary\)/);
  assert.match(dmPage, /run\.total_records/);
  assert.match(dmPage, /run\.successful_records/);
  assert.match(dmPage, /run\.failed_records/);
  assert.match(dmPage, /run\.error_summary/);
  // Scoring job section uses ScoringJobResponse fields separately
  assert.match(dmPage, /POST \/scoring-jobs \(ScoringJobResponse\)/);

  // Realistic GET /scoring-runs response with null optional fields
  (globalThis as any).fetch = async () =>
    new Response(
      JSON.stringify({
        items: [
          {
            run_id: 'run-real-1',
            status: 'PARTIALLY_SUCCEEDED',
            model_name: 'Candidate_GradientBoosting',
            model_version: 'v1788203728',
            schema_version: null,
            feature_contract_version: null,
            total_records: 500,
            successful_records: 498,
            failed_records: 2,
            error_summary: null,
            started_at: '2026-12-22T12:00:00Z',
            completed_at: null,
          },
        ],
        total: 1,
        page: 1,
        page_size: 5,
        total_pages: 1,
      }),
      { status: 200 }
    );

  const runs = await getScoringRuns({ page: 1, pageSize: 5 });
  assert.equal(runs.items[0].total_records, 500);
  assert.equal(runs.items[0].successful_records, 498);
  assert.equal(runs.items[0].failed_records, 2);
  assert.equal(runs.items[0].error_summary, null);
  assert.equal(runs.items[0].completed_at, null);
  assert.equal('records_processed' in runs.items[0], false);
});
