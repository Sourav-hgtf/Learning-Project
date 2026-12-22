import './dom-setup.ts';

import assert from 'node:assert/strict';
import test, { afterEach } from 'node:test';
import React from 'react';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter, Route, Routes } from 'react-router-dom';

import { AuthProvider } from '../src/context/AuthContext';
import { ProtectedRoute } from '../src/components/auth/ProtectedRoute';
import { fetchApi } from '../src/api/client';
import { Predictions } from '../src/pages/Predictions';
import { PredictionHistoryPage } from '../src/pages/PredictionHistory';
import { CustomerDetail } from '../src/pages/CustomerDetail';
import { DataManagement } from '../src/pages/DataManagement';
import { Explainability } from '../src/pages/Explainability';
import { ROI } from '../src/pages/ROI';

afterEach(() => {
  cleanup();
  localStorage.clear();
});

function makeQueryClient() {
  return new QueryClient({
    defaultOptions: {
      queries: { retry: false },
      mutations: { retry: false },
    },
  });
}

test('RTL 1: AuthContext refreshes expired token on /auth/me 401 and renders ProtectedRoute', async () => {
  localStorage.setItem('auth_token', 'expired-access');
  localStorage.setItem('refresh_token', 'valid-refresh');

  let meCalls = 0;
  let refreshCalls = 0;
  (globalThis as any).fetch = async (url: string) => {
    if (url.endsWith('/auth/me')) {
      meCalls += 1;
      if (meCalls === 1) {
        return new Response(JSON.stringify({ detail: 'Expired token' }), { status: 401 });
      }
      return new Response(
        JSON.stringify({
          user_id: 'usr-1',
          email: 'admin@telecom.com',
          username: 'admin',
          name: 'Admin User',
          role: 'Admin',
          permissions: ['*'],
        }),
        { status: 200 }
      );
    }
    if (url.endsWith('/auth/refresh')) {
      refreshCalls += 1;
      return new Response(
        JSON.stringify({
          access_token: 'new-access-jwt',
          refresh_token: 'new-refresh-jwt',
          user_id: 'usr-1',
          email: 'admin@telecom.com',
          role: 'Admin',
        }),
        { status: 200 }
      );
    }
    return new Response(JSON.stringify({}), { status: 200 });
  };

  render(
    <MemoryRouter initialEntries={['/protected']}>
      <AuthProvider>
        <Routes>
          <Route path="/login" element={<div>Login Page</div>} />
          <Route
            path="/protected"
            element={
              <ProtectedRoute>
                <div>Protected Workspace</div>
              </ProtectedRoute>
            }
          />
        </Routes>
      </AuthProvider>
    </MemoryRouter>
  );

  await waitFor(() => {
    assert.ok(screen.getByText('Protected Workspace'));
  });
  assert.equal(refreshCalls, 1);
  assert.equal(localStorage.getItem('auth_token'), 'new-access-jwt');
  assert.equal(localStorage.getItem('refresh_token'), 'new-refresh-jwt');
});

test('RTL 2: AuthContext clears session and redirects to /login when refresh fails', async () => {
  localStorage.setItem('auth_token', 'expired-access');
  localStorage.setItem('refresh_token', 'revoked-refresh');
  localStorage.setItem('auth_user', JSON.stringify({ email: 'a@b.com' }));

  (globalThis as any).fetch = async (url: string) => {
    if (url.endsWith('/auth/me') || url.endsWith('/auth/refresh')) {
      return new Response(JSON.stringify({ detail: 'Invalid refresh token' }), { status: 401 });
    }
    return new Response(JSON.stringify({}), { status: 200 });
  };

  render(
    <MemoryRouter initialEntries={['/protected']}>
      <AuthProvider>
        <Routes>
          <Route path="/login" element={<div>Login Page</div>} />
          <Route
            path="/protected"
            element={
              <ProtectedRoute>
                <div>Protected Workspace</div>
              </ProtectedRoute>
            }
          />
        </Routes>
      </AuthProvider>
    </MemoryRouter>
  );

  await waitFor(() => {
    assert.ok(screen.getByText('Login Page'));
  });
  assert.equal(localStorage.getItem('auth_token'), null);
  assert.equal(localStorage.getItem('refresh_token'), null);
  assert.equal(localStorage.getItem('auth_user'), null);
});

test('RTL 3: Predictions renders stored snapshot attribution and blocks out-of-order stale responses', async () => {
  localStorage.setItem('auth_token', 'test-jwt');

  let resolveCustA!: (res: Response) => void;
  const custAPromise = new Promise<Response>((r) => {
    resolveCustA = r;
  });

  (globalThis as any).fetch = async (url: string, init?: any) => {
    if (url.includes('/customers?')) {
      return new Response(
        JSON.stringify({
          total: 2,
          page: 1,
          page_size: 100,
          total_pages: 1,
          items: [
            { customer_id: 'C2C-A', churn_probability: 0.85, risk_tier: 'Critical' },
            { customer_id: 'C2C-B', churn_probability: 0.15, risk_tier: 'Low' },
          ],
        }),
        { status: 200 }
      );
    }
    if (url.includes('/data-quality/customer/')) {
      return new Response(
        JSON.stringify({
          customer_id: 'C2C-A',
          is_valid: true,
          has_critical_errors: false,
          can_proceed_to_inference: true,
          quality_score: 98,
          quality_status: 'EXCELLENT',
          issues: [],
          issue_count: 0,
          timestamp: '2026-12-22T12:00:00Z',
        }),
        { status: 200 }
      );
    }
    if (url.endsWith('/predict')) {
      const body = JSON.parse(init.body);
      if (body.customer_id === 'C2C-A') {
        return custAPromise;
      }
      return new Response(
        JSON.stringify({
          prediction_id: 'pred-b',
          customer_id: 'C2C-B',
          churn_probability: 0.15,
          risk_tier: 'Low',
          confidence_score: 0.85,
          model_name: 'ModelV2',
          model_version: 'v2_0_0',
          scoring_run_id: 'run-b-002',
          prediction_source: 'STORED_SNAPSHOT',
          prediction_timestamp: '2026-12-22T12:05:00Z',
          top_features: [],
        }),
        { status: 200 }
      );
    }
    return new Response(JSON.stringify({}), { status: 200 });
  };

  const qc = makeQueryClient();
  render(
    <QueryClientProvider client={qc}>
      <MemoryRouter>
        <Predictions />
      </MemoryRouter>
    </QueryClientProvider>
  );

  // Wait for quick profile buttons to appear (C2C-A request is still pending)
  await waitFor(() => {
    assert.ok(screen.getAllByText('C2C-B').length >= 1);
  });

  // Switch quickly to C2C-B before C2C-A resolves
  fireEvent.click(screen.getAllByText('C2C-B')[0]);

  await waitFor(() => {
    assert.ok(screen.getByText('v2_0_0'));
    assert.ok(screen.getByText('run-b-002'));
    assert.ok(screen.getByText('STORED_SNAPSHOT'));
  });

  // Now resolve stale C2C-A out-of-order — C2C-B must remain displayed!
  resolveCustA(
    new Response(
      JSON.stringify({
        prediction_id: 'pred-a',
        customer_id: 'C2C-A',
        churn_probability: 0.85,
        risk_tier: 'Critical',
        confidence_score: 0.85,
        model_name: 'ModelV1',
        model_version: 'v1_0_0',
        scoring_run_id: 'run-a-001',
        prediction_source: 'STORED_SNAPSHOT',
        prediction_timestamp: '2026-12-22T10:00:00Z',
        top_features: [],
      }),
      { status: 200 }
    )
  );

  await new Promise((r) => setTimeout(r, 30));
  assert.ok(screen.getByText('v2_0_0'));
  assert.equal(screen.queryByText('v1_0_0'), null);
});

test('RTL 4: PredictionHistory renders scoring runs, snapshots, and lookup history in distinct tabs', async () => {
  localStorage.setItem('auth_token', 'test-jwt');

  (globalThis as any).fetch = async (url: string) => {
    if (url.includes('/scoring-runs')) {
      return new Response(
        JSON.stringify({
          items: [
            {
              run_id: 'run-tab-1',
              status: 'SUCCEEDED',
              model_name: 'ChurnXGBoost',
              model_version: 'v2_0_0',
              total_records: 500,
              successful_records: 500,
              failed_records: 0,
              started_at: '2026-12-22T12:00:00Z',
              completed_at: '2026-12-22T12:01:00Z',
            },
          ],
          total: 1,
          page: 1,
          page_size: 15,
          total_pages: 1,
        }),
        { status: 200 }
      );
    }
    if (url.includes('/predictions/history')) {
      return new Response(
        JSON.stringify({
          items: [
            {
              prediction_id: 'pred-lookup-1',
              customer_id: 'C2C-000001',
              churn_probability: 0.72,
              prediction: 1,
              risk_tier: 'High',
              confidence_score: 0.72,
              threshold: 0.5,
              model_name: 'ChurnXGBoost',
              model_version: 'v2_0_0',
              prediction_timestamp: '2026-12-22T12:05:00Z',
              top_features: [],
            },
          ],
          total: 1,
          page: 1,
          page_size: 15,
          total_pages: 1,
        }),
        { status: 200 }
      );
    }
    return new Response(JSON.stringify({ items: [], total: 0, page: 1, page_size: 15, total_pages: 1 }), { status: 200 });
  };

  const qc = makeQueryClient();
  render(
    <QueryClientProvider client={qc}>
      <MemoryRouter>
        <PredictionHistoryPage currentRole="Admin" />
      </MemoryRouter>
    </QueryClientProvider>
  );

  await waitFor(() => {
    assert.ok(screen.getByText('run-tab-1'));
  });

  fireEvent.click(screen.getByText('Lookup History'));
  await waitFor(() => {
    assert.ok(screen.getByText('pred-lookup-1'));
  });
});

test('RTL 5: CustomerDetail renders 404 error cleanly and supports retention action confirmation', async () => {
  localStorage.setItem('auth_token', 'test-jwt');

  // Case A: 404 Customer Not Found
  (globalThis as any).fetch = async (url: string) => {
    if (url.includes('/customers/MISSING-1')) {
      return new Response(JSON.stringify({ detail: 'Customer record not found' }), { status: 404 });
    }
    return new Response(JSON.stringify({ detail: 'Not found' }), { status: 404 });
  };

  const qc404 = makeQueryClient();
  const view404 = render(
    <QueryClientProvider client={qc404}>
      <MemoryRouter initialEntries={['/customers/MISSING-1']}>
        <Routes>
          <Route path="/customers/:id" element={<CustomerDetail currentRole="Admin" />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>
  );

  await waitFor(() => {
    assert.ok(screen.getByText('Customer Not Found (404)'));
  });
  view404.unmount();

  // Case B: Loaded customer with missing SHAP + retention action
  (globalThis as any).fetch = async (url: string, init?: any) => {
    if (url.endsWith('/customers/C2C-1/action') && init?.method === 'POST') {
      return new Response(
        JSON.stringify({ status: 'SUCCESS', customer_id: 'C2C-1', actioned_at: '2026-12-22T14:00:00Z' }),
        { status: 200 }
      );
    }
    if (url.includes('/customers/C2C-1/prediction-snapshots/latest')) {
      return new Response(
        JSON.stringify({
          snapshot_id: 'snap-1',
          scoring_run_id: 'run-cust-1',
          customer_id: 'C2C-1',
          model_name: 'ModelV2',
          model_version: 'v2_0_0',
          churn_probability: 0.81,
          risk_tier: 'Critical',
          threshold: 0.5,
          status: 'SUCCEEDED',
          prediction_timestamp: '2026-12-22T12:00:00Z',
        }),
        { status: 200 }
      );
    }
    if (url.includes('/data-quality/customer/C2C-1')) {
      return new Response(
        JSON.stringify({
          customer_id: 'C2C-1',
          is_valid: true,
          has_critical_errors: false,
          can_proceed_to_inference: true,
          quality_score: 95,
          quality_status: 'EXCELLENT',
          issues: [],
          issue_count: 0,
          timestamp: '2026-12-22T12:00:00Z',
        }),
        { status: 200 }
      );
    }
    if (url.includes('/customers/C2C-1')) {
      return new Response(
        JSON.stringify({
          customer_id: 'C2C-1',
          name: 'A***',
          phone: '***0001',
          email: 'a***@test.com',
          is_pii_revealed: false,
          plan_tier: 'Pro',
          contract_type: 'Month-to-Month',
          payment_method: 'UPI',
          tenure_months: 10,
          monthly_charges: 99,
          total_charges: 990,
          churn_probability: 0.81,
          risk_tier: 'Critical',
          priority_score: 88,
          clv: 2000,
          usage_history: [],
          top_shap_features: [],
          recommendation: {
            action_code: 'LOYALTY_20',
            action_name: '20% Loyalty Discount',
            description: 'Offer 3-month discount',
            roi_details: { action_cost: 100, expected_saved_revenue: 900, net_saved_revenue: 800, roi_pct: 800 },
            actioned: false,
          },
          call_log_history: [],
        }),
        { status: 200 }
      );
    }
    return new Response(JSON.stringify({}), { status: 200 });
  };

  const qcOk = makeQueryClient();
  render(
    <QueryClientProvider client={qcOk}>
      <MemoryRouter initialEntries={['/customers/C2C-1']}>
        <Routes>
          <Route path="/customers/:id" element={<CustomerDetail currentRole="Admin" />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>
  );

  await waitFor(() => {
    assert.ok(screen.getByText('C2C-1'));
    assert.ok(screen.getByText('Critical'));
    assert.ok(screen.getByText('run-cust-1'));
    assert.ok(screen.getByText('SHAP Explanation Unavailable'));
  });

  fireEvent.click(screen.getByText('Mark Action as Taken'));
  await waitFor(() => {
    assert.ok(screen.getByText(/Retention Action Recorded/));
  });
});

test('RTL 6: DataManagement, Explainability, and ROI mount with accurate backend & disclaimer states', async () => {
  localStorage.setItem('auth_token', 'test-jwt');

  (globalThis as any).fetch = async (url: string) => {
    if (url.endsWith('/data-quality')) {
      return new Response(
        JSON.stringify({
          overall_quality_score: 97.5,
          quality_status: 'EXCELLENT',
          total_records: 500,
          valid_records: 495,
          invalid_records: 5,
          duplicate_count: 0,
          missing_values_count: 0,
          field_issues: [],
          timestamp: '2026-12-22T12:00:00Z',
          alerts: [],
        }),
        { status: 200 }
      );
    }
    if (url.includes('/scoring-runs')) {
      return new Response(
        JSON.stringify({
          items: [
            {
              run_id: 'run-dm-1',
              status: 'SUCCEEDED',
              model_name: 'ModelV2',
              model_version: 'v2_0_0',
              total_records: 500,
              successful_records: 495,
              failed_records: 5,
              error_summary: null,
              started_at: '2026-12-22T12:00:00Z',
              completed_at: '2026-12-22T12:01:00Z',
            },
          ],
          total: 1,
          page: 1,
          page_size: 5,
          total_pages: 1,
        }),
        { status: 200 }
      );
    }
    if (url.endsWith('/retention/recommendations')) {
      return new Response(
        JSON.stringify([
          {
            risk_tier: 'Critical',
            customer_count: 50,
            revenue_at_risk: 60000,
            recommended_action: 'VIP Concierge',
            action_code: 'VIP',
            estimated_cost: 5000,
            expected_saves: 20,
            expected_roi: '4.8x',
            description: 'High-touch save',
          },
        ]),
        { status: 200 }
      );
    }
    if (url.includes('/customers?')) {
      return new Response(
        JSON.stringify({
          total: 1,
          page: 1,
          page_size: 20,
          total_pages: 1,
          items: [{ customer_id: 'C2C-1', risk_tier: 'Critical', churn_probability: 0.8 }],
        }),
        { status: 200 }
      );
    }
    if (url.includes('/customers/C2C-1')) {
      return new Response(
        JSON.stringify({
          customer_id: 'C2C-1',
          name: 'A***',
          phone: '***',
          email: '***',
          plan_tier: 'Pro',
          contract_type: 'Month-to-Month',
          payment_method: 'UPI',
          tenure_months: 10,
          monthly_charges: 99,
          total_charges: 990,
          churn_probability: 0.8,
          risk_tier: 'Critical',
          priority_score: 80,
          clv: 1000,
          usage_history: [],
          top_shap_features: [],
          recommendation: { action_code: 'A', action_name: 'A', description: 'D', roi_details: { action_cost: 1, expected_saved_revenue: 2, net_saved_revenue: 1, roi_pct: 100 } },
          call_log_history: [],
        }),
        { status: 200 }
      );
    }
    return new Response(JSON.stringify({}), { status: 200 });
  };

  // DataManagement
  const dmView = render(
    <QueryClientProvider client={makeQueryClient()}>
      <MemoryRouter>
        <DataManagement />
      </MemoryRouter>
    </QueryClientProvider>
  );
  await waitFor(() => {
    assert.ok(screen.getByText('run-dm-1'));
    assert.ok(screen.getByText('Parquet Upload Unavailable'));
  });
  dmView.unmount();

  // Explainability
  const explView = render(
    <QueryClientProvider client={makeQueryClient()}>
      <MemoryRouter>
        <Explainability />
      </MemoryRouter>
    </QueryClientProvider>
  );
  await waitFor(() => {
    assert.ok(screen.getByText('GLOBAL_SHAP_UNAVAILABLE'));
    assert.ok(screen.getByText('Customer SHAP Explanation Unavailable'));
  });
  explView.unmount();

  // ROI
  render(
    <QueryClientProvider client={makeQueryClient()}>
      <MemoryRouter>
        <ROI />
      </MemoryRouter>
    </QueryClientProvider>
  );
  await waitFor(() => {
    assert.ok(screen.getByText('Client-Side Scenario Simulation'));
    assert.ok(screen.getByText(/4\.8x/));
  });
});

test('RTL 7: AuthContext concurrent 401 responses clear session idempotently without refresh loops', async () => {
  localStorage.setItem('auth_token', 'valid-jwt');
  localStorage.setItem('refresh_token', 'valid-refresh');
  localStorage.setItem('auth_user', JSON.stringify({ email: 'admin@telecom.com', role: 'Admin' }));

  let refreshCalls = 0;
  (globalThis as any).fetch = async (url: string) => {
    if (url.endsWith('/auth/me')) {
      return new Response(
        JSON.stringify({
          user_id: 'usr-1',
          email: 'admin@telecom.com',
          username: 'admin',
          name: 'Admin User',
          role: 'Admin',
          permissions: ['*'],
        }),
        { status: 200 }
      );
    }
    if (url.endsWith('/auth/refresh')) {
      refreshCalls += 1;
      return new Response(JSON.stringify({ detail: 'Should not loop' }), { status: 401 });
    }
    return new Response(JSON.stringify({ detail: 'Session expired' }), { status: 401 });
  };

  render(
    <MemoryRouter initialEntries={['/protected']}>
      <AuthProvider>
        <Routes>
          <Route path="/login" element={<div>Login Page</div>} />
          <Route
            path="/protected"
            element={
              <ProtectedRoute>
                <div>Protected Workspace</div>
              </ProtectedRoute>
            }
          />
        </Routes>
      </AuthProvider>
    </MemoryRouter>
  );

  await waitFor(() => {
    assert.ok(screen.getByText('Protected Workspace'));
  });

  // Fire two concurrent protected API calls that both return 401
  const [r1, r2] = await Promise.allSettled([fetchApi('/customers'), fetchApi('/models/metrics')]);
  assert.equal(r1.status, 'rejected');
  assert.equal(r2.status, 'rejected');

  await waitFor(() => {
    assert.ok(screen.getByText('Login Page'));
  });
  assert.equal(refreshCalls, 0);
  assert.equal(localStorage.getItem('auth_token'), null);
  assert.equal(localStorage.getItem('refresh_token'), null);
  assert.equal(localStorage.getItem('auth_user'), null);
});

test('RTL 8: Predictions same-customer repeated submission ignores stale request 1 when request 2 resolves first', async () => {
  localStorage.setItem('auth_token', 'test-jwt');

  let predictCall = 0;
  let resolveReq1!: (res: Response) => void;
  let resolveReq2!: (res: Response) => void;
  const req1Promise = new Promise<Response>((r) => {
    resolveReq1 = r;
  });
  const req2Promise = new Promise<Response>((r) => {
    resolveReq2 = r;
  });

  (globalThis as any).fetch = async (url: string) => {
    if (url.includes('/customers?')) {
      return new Response(
        JSON.stringify({
          total: 1,
          page: 1,
          page_size: 100,
          total_pages: 1,
          items: [{ customer_id: 'C2C-SAME', churn_probability: 0.5, risk_tier: 'Medium' }],
        }),
        { status: 200 }
      );
    }
    if (url.includes('/data-quality/customer/')) {
      return new Response(
        JSON.stringify({
          customer_id: 'C2C-SAME',
          is_valid: true,
          has_critical_errors: false,
          can_proceed_to_inference: true,
          quality_score: 99,
          quality_status: 'EXCELLENT',
          issues: [],
          issue_count: 0,
          timestamp: '2026-12-22T12:00:00Z',
        }),
        { status: 200 }
      );
    }
    if (url.endsWith('/predict')) {
      predictCall += 1;
      return predictCall === 1 ? req1Promise : req2Promise;
    }
    return new Response(JSON.stringify({}), { status: 200 });
  };

  render(
    <QueryClientProvider client={makeQueryClient()}>
      <MemoryRouter>
        <Predictions />
      </MemoryRouter>
    </QueryClientProvider>
  );

  // Wait for Request 1 (auto-triggered on load for C2C-SAME)
  await waitFor(() => {
    assert.equal(predictCall, 1);
  });

  // Trigger Request 2 for the SAME customer before Request 1 resolves
  fireEvent.click(screen.getAllByText('C2C-SAME')[0]);
  await waitFor(() => {
    assert.equal(predictCall, 2);
  });

  // Resolve Request 2 FIRST (newer version v2_same)
  resolveReq2(
    new Response(
      JSON.stringify({
        prediction_id: 'pred-2',
        customer_id: 'C2C-SAME',
        churn_probability: 0.35,
        risk_tier: 'Medium',
        confidence_score: 0.65,
        model_name: 'ModelV2',
        model_version: 'v2_same',
        scoring_run_id: 'run-same-2',
        prediction_source: 'STORED_SNAPSHOT',
        prediction_timestamp: '2026-12-22T13:00:00Z',
        top_features: [],
      }),
      { status: 200 }
    )
  );

  await waitFor(() => {
    assert.ok(screen.getByText('v2_same'));
    assert.ok(screen.getByText('run-same-2'));
  });

  // Resolve Request 1 AFTERWARD (stale version v1_same) — must NOT overwrite Request 2!
  resolveReq1(
    new Response(
      JSON.stringify({
        prediction_id: 'pred-1',
        customer_id: 'C2C-SAME',
        churn_probability: 0.85,
        risk_tier: 'Critical',
        confidence_score: 0.85,
        model_name: 'ModelV1',
        model_version: 'v1_same',
        scoring_run_id: 'run-same-1',
        prediction_source: 'STORED_SNAPSHOT',
        prediction_timestamp: '2026-12-22T12:00:00Z',
        top_features: [],
      }),
      { status: 200 }
    )
  );

  await new Promise((r) => setTimeout(r, 30));
  assert.ok(screen.getByText('v2_same'));
  assert.ok(screen.getByText('run-same-2'));
  assert.equal(screen.queryByText('v1_same'), null);
});
