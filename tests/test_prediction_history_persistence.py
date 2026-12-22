"""Automated Test Suite for Production Prediction History & Persistent Inference Records.

Uses an isolated SQLite database fixture so tests are deterministic and never depend on
or mutate local PostgreSQL customer records.
"""

from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.core.security import create_access_token
from backend.app.db.base import Base
from backend.app.db.models.customer import CustomerScore
from backend.app.db.models.scoring_run import CustomerPredictionSnapshot, ScoringRun
from backend.app.db.models.user import User
from backend.app.db.session import get_db
from backend.app.main import app
from ml_engine.schema import FEATURE_CONTRACT_VERSION, SCHEMA_VERSION

client = TestClient(app)


@pytest.fixture(autouse=True)
def isolated_db(tmp_path):
    """Provide an isolated SQLite DB seeded with deterministic customers and completed snapshots."""
    db_file = tmp_path / "prediction_history_test.db"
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
                    churn_probability=0.81,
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
                    churn_probability=0.18,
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
                id="run-hist-001",
                status="SUCCEEDED",
                model_name="ChurnXGBoost",
                model_version="v_hist_001",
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
                    scoring_run_id="run-hist-001",
                    customer_id="CUST-10164",
                    model_name="ChurnXGBoost",
                    model_version="v_hist_001",
                    churn_probability=0.81,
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
                    scoring_run_id="run-hist-001",
                    customer_id="CUST-10006",
                    model_name="ChurnXGBoost",
                    model_version="v_hist_001",
                    churn_probability=0.18,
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
    token = create_access_token(
        subject={"sub": "usr-admin-001", "email": "samalsouravranjan@gmail.com", "role": "Admin"}
    )
    return {"Authorization": f"Bearer {token}"}


def test_1_prediction_generates_id_and_persists_record(auth_headers):
    """TEST 1: Prediction lookup returns prediction_id and persists to database."""
    res = client.post("/api/v1/predict", json={"customer_id": "CUST-10164"}, headers=auth_headers)
    assert res.status_code == 200
    data = res.json()

    assert "prediction_id" in data
    assert data["prediction_id"].startswith("pred-")
    assert data["customer_id"] == "CUST-10164"
    assert data["model_version"] == "v_hist_001"
    assert data["scoring_run_id"] == "run-hist-001"


def test_2_get_prediction_by_id_retrieves_snapshot(auth_headers):
    """TEST 2: GET /predictions/{prediction_id} retrieves exact historical snapshot."""
    pred_res = client.post("/api/v1/predict", json={"customer_id": "CUST-10164"}, headers=auth_headers).json()
    pred_id = pred_res["prediction_id"]

    res = client.get(f"/api/v1/predictions/{pred_id}", headers=auth_headers)
    assert res.status_code == 200
    hist_item = res.json()

    assert hist_item["prediction_id"] == pred_id
    assert hist_item["customer_id"] == "CUST-10164"
    assert hist_item["churn_probability"] == pred_res["churn_probability"]
    assert hist_item["risk_tier"] == pred_res["risk_tier"]
    assert hist_item["model_name"] == pred_res["model_name"]
    assert hist_item["model_version"] == pred_res["model_version"]


def test_3_get_customer_prediction_history(auth_headers):
    """TEST 3: GET /customers/{customer_id}/predictions returns customer's prediction history."""
    client.post("/api/v1/predict", json={"customer_id": "CUST-10006"}, headers=auth_headers)
    res = client.get("/api/v1/customers/CUST-10006/predictions", headers=auth_headers)

    assert res.status_code == 200
    history = res.json()

    assert isinstance(history, list)
    assert len(history) >= 1
    for item in history:
        assert item["customer_id"] == "CUST-10006"


def test_4_paginated_prediction_history(auth_headers):
    """TEST 4: GET /predictions/history supports pagination parameters."""
    client.post("/api/v1/predict", json={"customer_id": "CUST-10164"}, headers=auth_headers)
    res = client.get("/api/v1/predictions/history?page=1&page_size=5", headers=auth_headers)
    assert res.status_code == 200
    data = res.json()

    assert "items" in data
    assert "total" in data
    assert data["page"] == 1
    assert data["page_size"] == 5
    assert len(data["items"]) <= 5


def test_5_prediction_history_filtering(auth_headers):
    """TEST 5: Filtering history by risk_tier returns matching records."""
    client.post("/api/v1/predict", json={"customer_id": "CUST-10164"}, headers=auth_headers)
    res = client.get("/api/v1/predictions/history?risk_tier=High", headers=auth_headers)
    assert res.status_code == 200
    data = res.json()

    assert len(data["items"]) >= 1
    for item in data["items"]:
        assert item["risk_tier"] == "High"


def test_6_invalid_prediction_id_returns_404(auth_headers):
    """TEST 6: Invalid prediction_id returns 404 NOT FOUND error."""
    res = client.get("/api/v1/predictions/pred-invalid-id-9999", headers=auth_headers)
    assert res.status_code == 404


def test_7_multiple_predictions_preserve_distinct_snapshots(auth_headers):
    """TEST 7: Sequential predictions for same customer create distinct historical records."""
    res1 = client.post("/api/v1/predict", json={"customer_id": "CUST-10164"}, headers=auth_headers).json()
    res2 = client.post("/api/v1/predict", json={"customer_id": "CUST-10164"}, headers=auth_headers).json()

    assert res1["prediction_id"] != res2["prediction_id"]

    cust_history = client.get("/api/v1/customers/CUST-10164/predictions", headers=auth_headers).json()
    pred_ids = [item["prediction_id"] for item in cust_history]

    assert res1["prediction_id"] in pred_ids
    assert res2["prediction_id"] in pred_ids
