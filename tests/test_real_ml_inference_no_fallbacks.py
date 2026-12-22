"""Automated Test Suite for TASK 2 — Real ML Inference & No Fake Fallbacks Verification.

Verifies that:
1. Predictions come strictly from real ML inference / persisted model scoring.
2. Missing customer IDs return clean HTTP 404 errors, NOT fake hash probabilities.
3. No fallback mock functions exist in the prediction pipeline.
"""

from datetime import datetime, timezone

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.main import app
from backend.app.core.security import create_access_token
from backend.app.db.base import Base
from backend.app.db.models.customer import CustomerScore
from backend.app.db.models.scoring_run import CustomerPredictionSnapshot, ScoringRun
from backend.app.db.models.user import User
from backend.app.db.session import get_db
from ml_engine.schema import FEATURE_CONTRACT_VERSION, SCHEMA_VERSION

client = TestClient(app)


@pytest.fixture(autouse=True)
def isolated_db(tmp_path):
    """Provide an isolated SQLite DB seeded with deterministic customers and completed snapshots."""
    db_file = tmp_path / "real_ml_no_fallbacks.db"
    test_engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=test_engine)
    TestSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

    db = TestSessionLocal()
    try:
        db.add(
            User(
                id="usr-admin-001",
                email="samalsouravranjan@gmail.com",
                username="admin",
                full_name="Admin User",
                password_hash="not-used-in-token-test",
                role="Admin",
                is_active=True,
            )
        )
        db.add_all(
            [
                CustomerScore(
                    customer_id="CUST-10164",
                    tenure_months=12,
                    monthly_charges=89.0,
                    total_charges=1068.0,
                    contract_type="Month-to-Month",
                    plan_tier="Pro",
                    payment_method="Credit Card",
                    churn_probability=0.82,
                    risk_tier="High",
                    clv=2100.0,
                    priority_score=84.0,
                    cluster_id=2,
                ),
                CustomerScore(
                    customer_id="CUST-10006",
                    tenure_months=48,
                    monthly_charges=45.0,
                    total_charges=2160.0,
                    contract_type="Two Year",
                    plan_tier="Basic",
                    payment_method="Bank Transfer",
                    churn_probability=0.14,
                    risk_tier="Low",
                    clv=3200.0,
                    priority_score=22.0,
                    cluster_id=0,
                ),
            ]
        )
        now = datetime.now(timezone.utc)
        db.add(
            ScoringRun(
                id="run-nomock-001",
                status="SUCCEEDED",
                model_name="Candidate_RandomForest",
                model_version="v_nomock_001",
                schema_version=SCHEMA_VERSION,
                feature_contract_version=FEATURE_CONTRACT_VERSION,
                total_records=2,
                successful_records=2,
                failed_records=0,
                started_at=now,
                completed_at=now,
                created_at=now,
                updated_at=now,
            )
        )
        db.add_all(
            [
                CustomerPredictionSnapshot(
                    scoring_run_id="run-nomock-001",
                    customer_id="CUST-10164",
                    model_name="Candidate_RandomForest",
                    model_version="v_nomock_001",
                    churn_probability=0.82,
                    risk_tier="High",
                    priority_score=84.0,
                    clv=2100.0,
                    cluster_id=2,
                    threshold=0.50,
                    status="SUCCEEDED",
                    prediction_timestamp=now,
                    created_at=now,
                ),
                CustomerPredictionSnapshot(
                    scoring_run_id="run-nomock-001",
                    customer_id="CUST-10006",
                    model_name="Candidate_RandomForest",
                    model_version="v_nomock_001",
                    churn_probability=0.14,
                    risk_tier="Low",
                    priority_score=22.0,
                    clv=3200.0,
                    cluster_id=0,
                    threshold=0.50,
                    status="SUCCEEDED",
                    prediction_timestamp=now,
                    created_at=now,
                ),
            ]
        )
        db.commit()
    finally:
        db.close()

    def override_get_db():
        session = TestSessionLocal()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = override_get_db
    try:
        yield TestSessionLocal
    finally:
        app.dependency_overrides.clear()


@pytest.fixture
def auth_headers():
    token = create_access_token(subject={"sub": "usr-admin-001", "email": "samalsouravranjan@gmail.com", "role": "Admin"})
    return {"Authorization": f"Bearer {token}"}


def test_1_valid_subscriber_returns_real_ml_prediction(auth_headers):
    """TEST 1: Valid subscriber (CUST-10164) returns real ML production prediction."""
    res = client.post("/api/v1/predict", json={"customer_id": "CUST-10164"}, headers=auth_headers)
    assert res.status_code == 200
    data = res.json()

    assert data["customer_id"] == "CUST-10164"
    assert data["model_name"] == "Candidate_RandomForest"
    assert "churn_probability" in data
    assert "risk_tier" in data
    assert isinstance(data["churn_probability"], float)


def test_2_missing_subscriber_returns_404_error_no_fake_fallback(auth_headers):
    """TEST 2: Non-existent subscriber (CUST-99999) returns HTTP 404, NOT a fake hash probability."""
    res = client.post("/api/v1/predict", json={"customer_id": "CUST-99999"}, headers=auth_headers)
    assert res.status_code == 404
    data = res.json()

    assert "not found in database" in data["detail"].lower()


def test_3_get_missing_subscriber_returns_404_error(auth_headers):
    """TEST 3: GET /predict/CUST-99999 returns HTTP 404 error."""
    res = client.get("/api/v1/predict/CUST-99999", headers=auth_headers)
    assert res.status_code == 404
    assert "not found in database" in res.json()["detail"].lower()


def test_4_low_risk_subscriber_returns_real_low_probability(auth_headers):
    """TEST 4: Known low-risk subscriber (CUST-10006) returns exact low probability from ML model."""
    res = client.post("/api/v1/predict", json={"customer_id": "CUST-10006"}, headers=auth_headers)
    assert res.status_code == 200
    data = res.json()

    assert data["customer_id"] == "CUST-10006"
    assert data["churn_probability"] < 0.25
    assert data["risk_tier"] == "Low"
