"""Automated Test Suite for Real-time Churn Prediction Customer Synchronization.

Verifies that real-time predictions, risk tiers, SHAP attributions, and recommendations
are 100% customer-specific and properly synchronized with the selected customer ID.
"""

from datetime import datetime, timezone
import json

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
from business_engine.risk_scoring import calculate_risk_tier
from ml_engine.schema import FEATURE_CONTRACT_VERSION, SCHEMA_VERSION

client = TestClient(app)


@pytest.fixture(autouse=True)
def isolated_db(tmp_path):
    """Provide an isolated SQLite DB seeded with deterministic customers and completed snapshots."""
    db_file = tmp_path / "predictions_sync.db"
    test_engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=test_engine)
    TestSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

    high_shap = json.dumps(
        [
            {
                "feature": "contract_type",
                "display_name": "Contract Type",
                "value": "Month-to-Month",
                "importance": 0.25,
                "impact": "Increase",
                "direction": "INCREASES_CHURN",
                "effect": "Increases churn risk",
                "category": "Contract",
            }
        ]
    )
    low_shap = json.dumps(
        [
            {
                "feature": "tenure_months",
                "display_name": "Tenure Months",
                "value": 48,
                "importance": -0.25,
                "impact": "Decrease",
                "direction": "DECREASES_CHURN",
                "effect": "Reduces churn risk",
                "category": "Tenure",
            }
        ]
    )

    seeded_customers = [
        ("CUST-10164", 12, 89.0, 1068.0, "Month-to-Month", "Pro", "Credit Card", 0.85, "Critical", 2100.0, 84.0, 2, high_shap),
        ("CUST-10628", 6, 95.0, 570.0, "Month-to-Month", "Pro", "Credit Card", 0.88, "Critical", 2400.0, 91.0, 2, high_shap),
        ("CUST-10006", 48, 45.0, 2160.0, "Two Year", "Basic", "Bank Transfer", 0.12, "Low", 3200.0, 22.0, 0, low_shap),
        ("CUST-10008", 42, 50.0, 2100.0, "Two Year", "Basic", "Bank Transfer", 0.16, "Low", 2800.0, 25.0, 0, low_shap),
        ("CUST-10009", 24, 65.0, 1560.0, "One Year", "Pro", "Credit Card", 0.44, "Medium", 2000.0, 50.0, 1, high_shap),
        ("CUST-11267", 10, 82.0, 820.0, "Month-to-Month", "Pro", "Credit Card", 0.80, "High", 2200.0, 76.0, 2, high_shap),
    ]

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
        for cid, tenure, mc, tc, ct, pt, pm, prob, rt, clv, ps, clid, sjson in seeded_customers:
            db.add(
                CustomerScore(
                    customer_id=cid,
                    tenure_months=tenure,
                    monthly_charges=mc,
                    total_charges=tc,
                    contract_type=ct,
                    plan_tier=pt,
                    payment_method=pm,
                    churn_probability=prob,
                    risk_tier=rt,
                    clv=clv,
                    priority_score=ps,
                    cluster_id=clid,
                    shap_json=sjson,
                )
            )
        now = datetime.now(timezone.utc)
        db.add(
            ScoringRun(
                id="run-sync-001",
                status="SUCCEEDED",
                model_name="ChurnXGBoost",
                model_version="v_sync_001",
                schema_version=SCHEMA_VERSION,
                feature_contract_version=FEATURE_CONTRACT_VERSION,
                total_records=len(seeded_customers),
                successful_records=len(seeded_customers),
                failed_records=0,
                started_at=now,
                completed_at=now,
                created_at=now,
                updated_at=now,
            )
        )
        for cid, _, _, _, _, _, _, prob, rt, clv, ps, clid, sjson in seeded_customers:
            db.add(
                CustomerPredictionSnapshot(
                    scoring_run_id="run-sync-001",
                    customer_id=cid,
                    model_name="ChurnXGBoost",
                    model_version="v_sync_001",
                    churn_probability=prob,
                    risk_tier=rt,
                    priority_score=ps,
                    clv=clv,
                    cluster_id=clid,
                    threshold=0.50,
                    status="SUCCEEDED",
                    prediction_timestamp=now,
                    created_at=now,
                    shap_json=sjson,
                )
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


def test_1_high_risk_customer_prediction(auth_headers):
    """TEST 1: Select a known HIGH-RISK customer (CUST-10164). Verify high probability & High/Critical tier."""
    res = client.post("/api/v1/predict", json={"customer_id": "CUST-10164"}, headers=auth_headers)
    assert res.status_code == 200
    data = res.json()

    assert data["customer_id"] == "CUST-10164"
    assert data["churn_probability"] >= 0.75
    assert data["risk_tier"] in ["High", "Critical"]
    assert len(data["top_features"]) > 0


def test_2_low_risk_customer_prediction(auth_headers):
    """TEST 2: Select a known LOW-RISK customer (CUST-10006). Verify low probability & Low tier."""
    res = client.post("/api/v1/predict", json={"customer_id": "CUST-10006"}, headers=auth_headers)
    assert res.status_code == 200
    data = res.json()

    assert data["customer_id"] == "CUST-10006"
    assert data["churn_probability"] < 0.25
    assert data["risk_tier"] == "Low"


def test_3_switch_high_to_low_risk_synchronization(auth_headers):
    """TEST 3: Switch HIGH-RISK -> LOW-RISK. Verify that prediction & risk tier change from HIGH to LOW."""
    # Step 1: Predict High Risk
    res_high = client.post("/api/v1/predict", json={"customer_id": "CUST-10164"}, headers=auth_headers)
    assert res_high.json()["risk_tier"] in ["High", "Critical"]
    prob_high = res_high.json()["churn_probability"]

    # Step 2: Predict Low Risk
    res_low = client.post("/api/v1/predict", json={"customer_id": "CUST-10006"}, headers=auth_headers)
    assert res_low.json()["risk_tier"] == "Low"
    prob_low = res_low.json()["churn_probability"]

    # Step 3: Verify strict synchronization and non-stale output
    assert res_low.json()["customer_id"] == "CUST-10006"
    assert prob_low < prob_high
    assert res_low.json()["risk_tier"] != res_high.json()["risk_tier"]


def test_4_switch_low_to_high_risk_synchronization(auth_headers):
    """TEST 4: Switch LOW-RISK -> HIGH-RISK. Verify that prediction & risk tier change from LOW to HIGH."""
    # Step 1: Predict Low Risk
    res_low = client.get("/api/v1/predict/CUST-10008", headers=auth_headers)
    assert res_low.json()["risk_tier"] == "Low"

    # Step 2: Predict High Risk
    res_high = client.get("/api/v1/predict/CUST-10628", headers=auth_headers)
    assert res_high.json()["risk_tier"] in ["High", "Critical"]

    # Step 3: Verify strict update
    assert res_high.json()["customer_id"] == "CUST-10628"
    assert res_high.json()["churn_probability"] > res_low.json()["churn_probability"]


def test_5_distinct_customer_predictions_no_stale_leakage(auth_headers):
    """TEST 5: Verify distinct customer IDs receive distinct customer-specific prediction outputs."""
    res_a = client.post("/api/v1/predict", json={"customer_id": "CUST-10164"}, headers=auth_headers)
    res_b = client.post("/api/v1/predict", json={"customer_id": "CUST-10009"}, headers=auth_headers)

    assert res_a.json()["customer_id"] != res_b.json()["customer_id"]
    assert res_a.json()["churn_probability"] != res_b.json()["churn_probability"]


def test_6_centralized_business_rules_threshold_verification(auth_headers):
    """TEST 6: Verify risk tier calculation adheres strictly to centralized probability thresholds."""
    res_high = client.post("/api/v1/predict", json={"customer_id": "CUST-10164"}, headers=auth_headers)
    prob = res_high.json()["churn_probability"]
    tier = res_high.json()["risk_tier"]
    expected_tier = calculate_risk_tier(prob)

    assert tier == expected_tier


def test_7_rapid_customer_switching_final_id_guarantee(auth_headers):
    """TEST 7: Rapid sequence of predictions (Cust A -> Cust B -> Cust C) guarantees final ID matches."""
    seq = ["CUST-10006", "CUST-10008", "CUST-11267"]
    results = [client.post("/api/v1/predict", json={"customer_id": cid}, headers=auth_headers).json() for cid in seq]

    final_result = results[-1]
    assert final_result["customer_id"] == "CUST-11267"
    assert final_result["risk_tier"] in ["High", "Critical"]


def test_8_invalid_payload_error_handling(auth_headers):
    """TEST 8: Bad payload without customer_id returns 422 Unprocessable Entity, not stale prediction."""
    res = client.post("/api/v1/predict", json={}, headers=auth_headers)
    assert res.status_code == 422
