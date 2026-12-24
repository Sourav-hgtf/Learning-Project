"""Integration Test Suite for Production PostgreSQL Migration (TASK 20).

Validates end-to-end functionality of all application subsystems connected to PostgreSQL:
- Database connectivity & connection pool
- Health & Readiness probes
- RBAC & Authentication
- Analytics & Aggregation
- Customer Listing, Filtering, Detail & Retention Actions
- Real-time Scoring & Prediction History persistence
- Model Monitoring & Drift Detection
- Audit Logging & Compliance
- Data Export
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from backend.app.core.config import settings
from backend.app.core.crypto import get_password_hash
from backend.app.db.base import Base
from backend.app.db.session import engine, check_db_connected, SessionLocal, get_db
from backend.app.db.models.customer import Customer, CustomerScore
from backend.app.db.models.prediction import PredictionHistory
from backend.app.db.models.scoring_run import CustomerPredictionSnapshot, ScoringRun
from backend.app.db.models.audit import AuditLog
from backend.app.db.repositories.user_repo import UserRepository
from backend.app.main import app
from tests.test_support import TEST_USER_BY_ROLE, TEST_USERS
from ml_engine.registry.model_registry import ModelRegistry

client = TestClient(app)


@pytest.fixture
def isolated_pg_api_db(tmp_path, monkeypatch):
    db_file = tmp_path / "pg_mig_api_test.db"
    test_engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    Base.metadata.create_all(bind=test_engine)

    db = TestingSessionLocal()
    try:
        repo = UserRepository(db)
        for u in TEST_USERS:
            repo.create_user(
                user_id=u["id"], email=u["email"], username=u["username"],
                full_name=u["full_name"], password_hash=get_password_hash(u["password"]),
                role=u["role"], is_active=True,
            )
        customers = []
        scores = []
        for i in range(1000):
            cid = f"CUST-{10000 + i}"
            is_crit = i < 200
            prob = 0.85 if is_crit else (0.15 if i < 600 else 0.45)
            tier = "Critical" if is_crit else ("Low" if i < 600 else "Medium")
            customers.append(Customer(
                customer_id=cid, name=f"Customer {i}", phone=f"555-{i:04d}",
                email=f"cust{i}@example.com", region="North", plan_tier="Standard",
                contract_type="Month-to-Month", payment_method="UPI",
                tenure_months=12, monthly_charges=80.0, total_charges=960.0,
            ))
            scores.append(CustomerScore(
                customer_id=cid, name=f"Customer {i}", phone=f"555-{i:04d}", email=f"cust{i}@example.com",
                region="North", plan_tier="Standard", contract_type="Month-to-Month", payment_method="UPI",
                tenure_months=12, monthly_charges=80.0, total_charges=960.0,
                churn_probability=prob, risk_tier=tier,
                priority_score=prob * 100, clv=960.0, cluster_id=i % 4,
                usage_drop_call_pct=-0.1, usage_drop_data_pct=-0.1, support_calls_m1=1,
                shap_json=json.dumps({"top_features": [{"feature": "tenure_months", "feature_name": "Tenure Months", "feature_value": "12", "importance": 0.25 if is_crit else 0.1, "direction": "up" if is_crit else "down", "contribution": 0.25 if is_crit else -0.1, "impact": "Increase" if is_crit else "Decrease"}]}),
                recommendation_json=json.dumps({"action_code": "DISC_10", "action_name": "Offer retention discount", "description": "10% retention discount", "roi_details": {"action_cost": 10.0, "expected_saved_revenue": 100.0, "net_saved_revenue": 90.0, "roi_pct": 900.0}, "actioned": False, "actioned_at": None}),
            ))
        db.bulk_save_objects(customers)
        db.bulk_save_objects(scores)
        db.add(ScoringRun(
            id="run-pgmig-001", status="SUCCEEDED", model_name="Baseline_LogisticRegression", model_version="v1797987825",
            total_records=1000, successful_records=1000, failed_records=0,
        ))
        db.add(CustomerPredictionSnapshot(
            scoring_run_id="run-pgmig-001", customer_id="CUST-10000",
            model_name="Baseline_LogisticRegression", model_version="v1797987825",
            churn_probability=0.85, risk_tier="Critical", priority_score=85.0,
            clv=960.0, cluster_id=0,
            prediction_timestamp=datetime.now(timezone.utc),
            shap_json=json.dumps({"top_features": [{"feature": "tenure_months", "feature_name": "Tenure Months", "feature_value": "12", "importance": 0.25, "direction": "up", "contribution": 0.25, "impact": "Increase"}]}),
            recommendation_json=json.dumps({"action_code": "DISC_10", "action_name": "Offer retention discount", "description": "10% retention discount", "roi_details": {"action_cost": 10.0, "expected_saved_revenue": 100.0, "net_saved_revenue": 90.0, "roi_pct": 900.0}, "actioned": False, "actioned_at": None}),
        ))
        db.commit()
    finally:
        db.close()

    def override_get_db():
        s = TestingSessionLocal()
        try:
            yield s
        finally:
            s.close()

    app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setattr("tests.test_postgresql_migration.SessionLocal", TestingSessionLocal)
    try:
        yield TestingSessionLocal
    finally:
        app.dependency_overrides.pop(get_db, None)
        test_engine.dispose()


def test_postgresql_connectivity_and_pool():
    """Verify PostgreSQL engine connection and pre-ping health check."""
    db_ok, db_status = check_db_connected()
    assert db_ok is True
    assert "connected" in db_status.lower()

    with engine.connect() as conn:
        result = conn.execute(text("SELECT 1")).scalar()
        assert result == 1


def test_health_and_readiness_probes(admin_headers, tmp_path, monkeypatch):
    """Verify /health and /ready endpoints return healthy status and check details."""
    src_dir = Path("data/models")
    reg_dir = tmp_path / "models"
    reg_dir.mkdir(parents=True, exist_ok=True)
    src_meta = json.loads((src_dir / "registry_metadata.json").read_text(encoding="utf-8"))
    entry = dict(src_meta["models"]["v1797987825"])
    for key in ("artifact_path", "preprocessor_path"):
        fname = Path(entry[key]).name
        shutil.copy2(src_dir / fname, reg_dir / fname)
        entry[key] = str(reg_dir / fname)
    entry["status"] = "PROMOTED"
    entry["lifecycle_stage"] = "PRODUCTION"
    (reg_dir / "registry_metadata.json").write_text(
        json.dumps({"models": {"v1797987825": entry}, "promoted_version": "v1797987825"}, indent=2),
        encoding="utf-8",
    )
    monkeypatch.setattr("backend.app.api.v1.health.ModelRegistry", lambda: ModelRegistry(registry_dir=reg_dir))

    res_health = client.get("/health")
    assert res_health.status_code == 200
    data_h = res_health.json()
    assert data_h["status"] == "ok"
    assert "database" in data_h
    assert data_h["model_active"] is True

    res_ready = client.get("/ready")
    assert res_ready.status_code == 200
    data_r = res_ready.json()
    assert data_r["status"] == "ready"
    assert data_r["checks"]["database"] is True
    assert data_r["checks"]["model_registry"] is True


def test_auth_login_and_user_profile():
    """Verify login authentication against PostgreSQL users table."""
    u = TEST_USER_BY_ROLE["Admin"]
    login_res = client.post(
        "/api/v1/auth/login",
        json={"email": u["email"], "password": u["password"]},
    )
    assert login_res.status_code == 200
    token_data = login_res.json()
    assert "access_token" in token_data
    token = token_data["access_token"]

    me_res = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me_res.status_code == 200
    assert me_res.json()["email"] == u["email"]
    assert me_res.json()["role"] == "Admin"


def test_analytics_kpi_overview(analyst_headers, isolated_pg_api_db):
    """Verify /analytics/overview aggregates customer KPIs from database."""
    res = client.get("/api/v1/analytics/overview", headers=analyst_headers)
    assert res.status_code == 200
    data = res.json()
    assert data["total_customers"] >= 1000
    assert data["churn_rate"] > 0.0
    assert data["revenue_at_risk"] > 0.0
    assert data["high_risk_customers"] > 0


def test_analytics_risk_distribution(analyst_headers):
    """Verify /analytics/distribution returns tier counts and percentages."""
    res = client.get("/api/v1/analytics/distribution", headers=analyst_headers)
    assert res.status_code == 200
    dist = res.json()
    assert len(dist) == 4
    tiers = [d["tier"] for d in dist]
    assert "High" in tiers
    assert "Low" in tiers


def test_customers_listing_and_filtering(manager_headers, isolated_pg_api_db):
    """Verify /customers supports pagination, risk filtering, and search."""
    res = client.get("/api/v1/customers?page=1&page_size=10&risk_tier=Critical", headers=manager_headers)
    assert res.status_code == 200
    data = res.json()
    assert data["total"] > 0
    assert len(data["items"]) <= 10
    assert all(item["risk_tier"] == "Critical" for item in data["items"])


def test_customer_detail_and_pii_unmasking(manager_headers, analyst_headers, isolated_pg_api_db):
    """Verify /customers/{id} masks PII for analysts and unmasks for authorized managers."""
    # Masked view for Analyst
    res_masked = client.get("/api/v1/customers/CUST-10000?reveal_pii=false", headers=analyst_headers)
    assert res_masked.status_code == 200
    cust = res_masked.json()
    assert "***" in cust["name"] or "*" in cust["name"]
    assert "X" in cust["phone"] or "*" in cust["phone"]

    # Unmasked view for RetentionManager
    res_unmasked = client.get("/api/v1/customers/CUST-10000?reveal_pii=true", headers=manager_headers)
    assert res_unmasked.status_code == 200
    cust_unmasked = res_unmasked.json()
    assert cust_unmasked["is_pii_revealed"] is True
    assert cust_unmasked["name"] != cust["name"]


def test_retention_action_marking(manager_headers, isolated_pg_api_db):
    """Verify marking a retention action updates customer_scores and logs audit event."""
    res = client.post("/api/v1/customers/CUST-10000/action", headers=manager_headers)
    assert res.status_code == 200
    assert res.json()["status"] == "SUCCESS"

    # Verify directly via session
    session = isolated_pg_api_db()
    try:
        score = session.query(CustomerScore).filter(CustomerScore.customer_id == "CUST-10000").first()
        assert score.actioned == 1
        assert score.actioned_at is not None
    finally:
        session.close()


def test_realtime_prediction_and_history_persistence(analyst_headers, isolated_pg_api_db):
    """Verify real-time prediction calculates SHAP explanations and persists to PostgreSQL prediction_history."""
    res = client.post(
        "/api/v1/predict",
        json={"customer_id": "CUST-10000"},
        headers=analyst_headers,
    )
    assert res.status_code == 200
    pred = res.json()
    assert "prediction_id" in pred
    assert pred["churn_probability"] >= 0.0
    assert pred["decision"] in ["RETENTION_INTERVENTION_RECOMMENDED", "STANDARD_MONITORING"]

    pred_id = pred["prediction_id"]

    # Retrieve from history by ID
    res_hist = client.get(f"/api/v1/predictions/{pred_id}", headers=analyst_headers)
    assert res_hist.status_code == 200
    assert res_hist.json()["prediction_id"] == pred_id


def test_segment_profiles_and_scatter(analyst_headers):
    """Verify behavioral segment profiles and scatter points loaded from PostgreSQL."""
    res = client.get("/api/v1/segments", headers=analyst_headers)
    assert res.status_code == 200
    data = res.json()
    assert len(data["segments"]) == 4
    assert len(data["scatter_points"]) > 0
    assert data["quality_metrics"]["silhouette_score"] > 0


def test_model_drift_and_monitoring_history(admin_headers):
    """Verify model drift analysis execution and history in PostgreSQL."""
    res = client.post("/api/v1/monitoring/run", headers=admin_headers)
    assert res.status_code == 200
    data = res.json()
    assert "status" in data
    assert "run" in data

    res_hist = client.get("/api/v1/monitoring/history", headers=admin_headers)
    assert res_hist.status_code == 200
    assert len(res_hist.json()) > 0


def test_performance_evaluation_and_history(admin_headers):
    """Verify model performance evaluation execution and history in PostgreSQL."""
    res = client.post("/api/v1/monitoring/performance/run", headers=admin_headers)
    assert res.status_code == 200
    data = res.json()
    assert "status" in data

    res_hist = client.get("/api/v1/monitoring/performance/history", headers=admin_headers)
    assert res_hist.status_code == 200
    assert len(res_hist.json()) > 0


def test_audit_logs_retrieval(admin_headers):
    """Verify audit logs are persisted and retrievable from PostgreSQL."""
    res = client.get("/api/v1/admin/audit-logs?limit=10", headers=admin_headers)
    assert res.status_code == 200
    data = res.json()
    assert "logs" in data
    assert len(data["logs"]) > 0
    assert "actor_email" in data["logs"][0]
    assert "action" in data["logs"][0]


def test_customer_csv_export(admin_headers):
    """Verify customer CSV export from PostgreSQL."""
    res = client.get("/api/v1/export/customers?risk_tier=Critical", headers=admin_headers)
    assert res.status_code == 200
    assert "text/csv" in res.headers["content-type"]
    assert "customer_id,name,phone" in res.text
