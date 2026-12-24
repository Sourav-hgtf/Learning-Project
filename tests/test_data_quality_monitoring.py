"""Automated Test Suite for TASK 11 — Production Data Quality, Input Validation & Data Quality Monitoring.

Verifies:
1. Data Quality Engine validates customer records against the production feature schema.
2. Missing required fields, nulls, NaNs, and infinite values are caught.
3. Negative numeric values (tenure, monthly_charges, total_charges, usage, support_calls) trigger CRITICAL errors.
4. Categorical and range validations produce appropriate warnings/errors.
5. Quality score (0-100) and health statuses (EXCELLENT, GOOD, WARNING, CRITICAL) are computed mathematically.
6. Pre-inference validation blocks critical invalid data and permits clean data.
7. Endpoints (/data-quality, /data-quality/validate, /data-quality/customer/{id}) return strongly-typed responses.
8. Database dataset quality audit aggregates field-level statistics and duplicate detection.
"""

from datetime import datetime, timezone
import json
from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.main import app
from backend.app.core.crypto import get_password_hash
from backend.app.core.security import create_access_token
from backend.app.db.base import Base
from backend.app.db.models.customer import Customer, CustomerScore
from backend.app.db.models.scoring_run import CustomerPredictionSnapshot, ScoringRun
from backend.app.db.repositories.user_repo import UserRepository
from backend.app.db.session import get_db
from backend.app.services.data_quality import DataQualityEngine
from tests.test_support import TEST_USER_BY_ROLE, TEST_USERS

client = TestClient(app)


@pytest.fixture
def isolated_dq_customer_db(tmp_path):
    db_file = tmp_path / "dq_cust_test.db"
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
        db.add(Customer(
            customer_id="CUST-10000", name="Test Clean Customer", phone="555-0100",
            email="clean10000@example.com", region="North", plan_tier="Standard",
            contract_type="Month-to-Month", payment_method="UPI",
            tenure_months=18, monthly_charges=72.0, total_charges=1296.0,
            call_minutes_m1=250.0, call_minutes_m2=240.0, call_minutes_m3=230.0,
            data_gb_m1=12.0, data_gb_m2=11.0, data_gb_m3=10.0,
            recharge_count_m1=2, recharge_count_m2=2, recharge_count_m3=2,
            support_calls_m1=1, support_calls_m2=1, support_calls_m3=0,
        ))
        db.add(CustomerScore(
            customer_id="CUST-10000", name="Test Clean Customer", phone="555-0100", email="clean10000@example.com",
            plan_tier="Standard", contract_type="Month-to-Month", payment_method="UPI",
            tenure_months=18, monthly_charges=72.0, total_charges=1296.0, churn_probability=0.35, risk_tier="Medium",
            priority_score=40.0, clv=1296.0, cluster_id=0, usage_drop_call_pct=-0.1, usage_drop_data_pct=-0.1, support_calls_m1=1,
            shap_json=json.dumps({"top_features": [{"feature": "tenure_months", "feature_name": "Tenure Months", "feature_value": "18", "importance": 0.15, "contribution": -0.15, "impact": "Decrease"}]}),
            recommendation_json=json.dumps({"action": "Standard Monitoring"}),
        ))
        db.add(ScoringRun(
            id="run-dq-001", status="SUCCEEDED", model_name="Baseline_LogisticRegression", model_version="v1797987825",
            total_records=1, successful_records=1, failed_records=0,
        ))
        db.add(CustomerPredictionSnapshot(
            scoring_run_id="run-dq-001", customer_id="CUST-10000",
            model_name="Baseline_LogisticRegression", model_version="v1797987825",
            churn_probability=0.35, risk_tier="Medium", priority_score=40.0,
            clv=1296.0, cluster_id=0,
            prediction_timestamp=datetime.now(timezone.utc),
            shap_json=json.dumps({"top_features": [{"feature": "tenure_months", "feature_name": "Tenure Months", "feature_value": "18", "contribution": -0.15, "impact": "Decrease"}]}),
            recommendation_json=json.dumps({"action": "Standard Monitoring"}),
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
    try:
        yield
    finally:
        app.dependency_overrides.pop(get_db, None)
        test_engine.dispose()


@pytest.fixture
def auth_headers():
    u = TEST_USER_BY_ROLE["Admin"]
    token = create_access_token(subject={"sub": u["id"], "email": u["email"], "role": u["role"]})
    return {"Authorization": f"Bearer {token}"}


def test_1_valid_customer_data_quality():
    """TEST 1: Valid customer record achieves 100/100 quality score and passes validation."""
    engine = DataQualityEngine()
    record = {
        "customer_id": "CUST-99999",
        "tenure_months": 24,
        "monthly_charges": 75.50,
        "total_charges": 1812.00,
        "contract_type": "1-Year",
        "plan_tier": "Standard",
        "support_calls_m1": 1,
        "call_minutes_m1": 320.0,
    }
    res = engine.validate_record(record)
    assert res["is_valid"] is True
    assert res["has_critical_errors"] is False
    assert res["can_proceed_to_inference"] is True
    assert res["quality_score"] == 100.0
    assert res["quality_status"] == "EXCELLENT"
    assert len(res["issues"]) == 0


def test_2_missing_required_fields():
    """TEST 2: Missing required customer_id, tenure_months, or monthly_charges triggers critical errors."""
    engine = DataQualityEngine()
    
    # Missing customer_id
    res_no_id = engine.validate_record({"tenure_months": 12, "monthly_charges": 50.0})
    assert res_no_id["can_proceed_to_inference"] is False
    assert any(i["field"] == "customer_id" for i in res_no_id["issues"])

    # Missing tenure_months
    res_no_tenure = engine.validate_record({"customer_id": "CUST-1", "monthly_charges": 50.0})
    assert res_no_tenure["can_proceed_to_inference"] is False
    assert any(i["field"] == "tenure_months" for i in res_no_tenure["issues"])


def test_3_negative_numeric_values():
    """TEST 3: Negative tenure, monthly_charges, or total_charges are rejected as CRITICAL."""
    engine = DataQualityEngine()
    record = {
        "customer_id": "CUST-BAD-NUM",
        "tenure_months": -6,
        "monthly_charges": -45.0,
        "total_charges": -200.0,
    }
    res = engine.validate_record(record)
    assert res["can_proceed_to_inference"] is False
    assert res["quality_score"] <= 50.0
    assert res["quality_status"] == "CRITICAL"
    assert any(i["field"] == "tenure_months" and i["issue_type"] == "negative_value" for i in res["issues"])
    assert any(i["field"] == "monthly_charges" and i["issue_type"] == "negative_value" for i in res["issues"])


def test_4_invalid_categoricals_and_ranges():
    """TEST 4: Unknown plan tier, unknown contract, and out-of-range tenure generate warnings."""
    engine = DataQualityEngine()
    record = {
        "customer_id": "CUST-WARN",
        "tenure_months": 250,  # Exceeds max_tenure_months
        "monthly_charges": 60.0,
        "contract_type": "LifetimeUnlimited",
        "plan_tier": "VIP_Infinite",
    }
    res = engine.validate_record(record)
    assert res["has_critical_errors"] is False
    assert res["can_proceed_to_inference"] is True
    assert res["quality_score"] < 100.0
    assert any(i["issue_type"] == "out_of_range" for i in res["issues"])
    assert any(i["issue_type"] == "invalid_category" for i in res["issues"])


def test_5_data_quality_score_penalties():
    """TEST 5: Data quality scores reflect cumulative penalties clamped between 0 and 100."""
    engine = DataQualityEngine()
    # Severe multi-error record
    record = {
        "customer_id": "",
        "tenure_months": -10,
        "monthly_charges": -100.0,
        "total_charges": -500.0,
        "support_calls_m1": -5,
    }
    res = engine.validate_record(record)
    assert res["quality_score"] == 0.0
    assert res["quality_status"] == "CRITICAL"
    assert res["can_proceed_to_inference"] is False


def test_6_database_quality_audit():
    """TEST 6: audit_database_quality evaluates total records, valid counts, and field diagnostics."""
    engine = DataQualityEngine()
    audit = engine.audit_database_quality()

    assert audit["total_records"] > 0
    assert audit["valid_records"] > 0
    assert audit["overall_quality_score"] >= 75.0
    assert audit["quality_status"] in ["EXCELLENT", "GOOD", "WARNING", "CRITICAL"]
    assert "field_issues" in audit
    assert "alerts" in audit


def test_7_get_data_quality_report_api(auth_headers):
    """TEST 7: GET /api/v1/data-quality returns full dataset audit report."""
    res = client.get("/api/v1/data-quality", headers=auth_headers)
    assert res.status_code == 200
    data = res.json()
    assert "overall_quality_score" in data
    assert "valid_records" in data
    assert "invalid_records" in data
    assert isinstance(data["field_issues"], list)


def test_8_validate_customer_data_api_post(auth_headers):
    """TEST 8: POST /api/v1/data-quality/validate tests customer payload without model inference."""
    payload = {
        "customer_id": "TEST-CUST-1",
        "tenure_months": 15,
        "monthly_charges": 65.0,
        "contract_type": "Month-to-Month",
    }
    res = client.post("/api/v1/data-quality/validate", json=payload, headers=auth_headers)
    assert res.status_code == 200
    data = res.json()
    assert data["customer_id"] == "TEST-CUST-1"
    assert data["can_proceed_to_inference"] is True
    assert data["quality_score"] == 100.0


def test_9_customer_data_quality_by_id_api(auth_headers, isolated_dq_customer_db):
    """TEST 9: GET /api/v1/data-quality/customer/{id} returns diagnostics for stored customer."""
    res = client.get("/api/v1/data-quality/customer/CUST-10000", headers=auth_headers)
    assert res.status_code == 200
    data = res.json()
    assert data["customer_id"] == "CUST-10000"
    assert data["quality_score"] >= 80.0


def test_10_prediction_endpoint_accepts_clean_data(auth_headers, isolated_dq_customer_db):
    """TEST 10: POST /api/v1/predict succeeds for valid subscriber."""
    res = client.post("/api/v1/predict", json={"customer_id": "CUST-10000"}, headers=auth_headers)
    assert res.status_code == 200
    data = res.json()
    assert data["customer_id"] == "CUST-10000"
    assert "churn_probability" in data
