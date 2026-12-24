from datetime import datetime, timezone
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.main import app
from backend.app.db.base import Base
from backend.app.db.models.customer import Customer, CustomerScore
from backend.app.db.models.scoring_run import CustomerPredictionSnapshot, ScoringRun
from backend.app.db.session import get_db
from tests.test_support import TEST_USER_BY_ROLE, TEST_USERS
from backend.app.core.crypto import get_password_hash
from backend.app.db.repositories.user_repo import UserRepository

client = TestClient(app)


@pytest.fixture(autouse=True)
def _isolated_privacy_db(tmp_path):
    db_file = tmp_path / "privacy_test.db"
    test_engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    Base.metadata.create_all(bind=test_engine)

    db = TestingSessionLocal()
    try:
        repo = UserRepository(db)
        for u in TEST_USERS:
            repo.create_user(
                user_id=u["id"],
                email=u["email"],
                username=u["username"],
                full_name=u["full_name"],
                password_hash=get_password_hash(u["password"]),
                role=u["role"],
                is_active=True,
            )
        db.add(Customer(
            customer_id="PRIV-001",
            name="Alice Privacy",
            phone="555-0101",
            email="alice.privacy@example.com",
            region="North",
            plan_tier="Standard",
            contract_type="Month-to-Month",
            payment_method="UPI",
            tenure_months=12,
            monthly_charges=75.0,
            total_charges=900.0,
            call_minutes_m1=250.0,
            call_minutes_m2=240.0,
            call_minutes_m3=230.0,
            data_gb_m1=12.0,
            data_gb_m2=11.0,
            data_gb_m3=10.0,
            recharge_count_m1=2,
            recharge_count_m2=2,
            recharge_count_m3=2,
            support_calls_m1=1,
            support_calls_m2=1,
            support_calls_m3=0,
        ))
        db.add(CustomerScore(
            customer_id="PRIV-001",
            name="Alice Privacy",
            phone="555-0101",
            email="alice.privacy@example.com",
            region="North",
            plan_tier="Standard",
            contract_type="Month-to-Month",
            payment_method="UPI",
            tenure_months=12,
            monthly_charges=75.0,
            total_charges=900.0,
            churn_probability=0.72,
            risk_tier="High",
            priority_score=80.0,
            clv=900.0,
            cluster_id=0,
            usage_drop_call_pct=-0.1,
            usage_drop_data_pct=-0.1,
            support_calls_m1=1,
            shap_json='{"top_features": [{"feature": "tenure_months", "importance": 0.2, "direction": "down", "shap_value": -0.2}]}',
            recommendation_json='{"action_code": "DISC_10", "action_name": "Offer discount", "description": "10% retention discount", "roi_details": {"action_cost": 10.0, "expected_saved_revenue": 100.0, "net_saved_revenue": 90.0, "roi_pct": 900.0}, "actioned": false, "actioned_at": null}',
        ))
        db.add(ScoringRun(
            id="run-priv-001",
            status="SUCCEEDED",
            model_name="Baseline_LogisticRegression",
            model_version="v1797987825",
            total_records=1,
            successful_records=1,
            failed_records=0,
        ))
        db.add(CustomerPredictionSnapshot(
            scoring_run_id="run-priv-001",
            customer_id="PRIV-001",
            model_name="Baseline_LogisticRegression",
            model_version="v1797987825",
            churn_probability=0.72,
            risk_tier="High",
            priority_score=80.0,
            clv=900.0,
            cluster_id=0,
            prediction_timestamp=datetime.now(timezone.utc),
            shap_json='{"top_features": [{"feature": "tenure_months", "importance": 0.2, "direction": "down", "shap_value": -0.2}]}',
            recommendation_json='{"action_code": "DISC_10", "action_name": "Offer discount", "description": "10% retention discount", "roi_details": {"action_cost": 10.0, "expected_saved_revenue": 100.0, "net_saved_revenue": 90.0, "roi_pct": 900.0}, "actioned": false, "actioned_at": null}',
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


def _login(role: str):
    u = TEST_USER_BY_ROLE[role]
    payload = {"email": u["email"], "password": u["password"]}
    res = client.post("/api/v1/auth/login", json=payload)
    assert res.status_code == 200, res.text
    return res.json()["access_token"]


def test_customer_detail_response_masks_sensitive_fields_by_default():
    token = _login("Analyst")
    list_res = client.get("/api/v1/customers?page=1&page_size=5", headers={"Authorization": f"Bearer {token}"})
    assert list_res.status_code == 200, list_res.text
    customer_id = list_res.json()["items"][0]["customer_id"]

    detail_res = client.get(f"/api/v1/customers/{customer_id}", headers={"Authorization": f"Bearer {token}"})
    assert detail_res.status_code == 200, detail_res.text
    payload = detail_res.json()

    assert "name" in payload
    assert "customer_id" in payload
    assert "*" in payload["name"] or "X" in payload["name"] or payload["name"] == "Customer"
    assert "*" in payload["phone"] or "X" in payload["phone"]
    assert "*" in payload["email"] or "X" in payload["email"]
    assert payload["is_pii_revealed"] is False
    assert "password_hash" not in payload
    assert "access_token" not in payload
    assert "refresh_token" not in payload




def test_prediction_response_does_not_expose_internal_fields():
    token = _login("RetentionManager")
    list_res = client.get("/api/v1/customers?page=1&page_size=5", headers={"Authorization": f"Bearer {token}"})
    customer_id = list_res.json()["items"][0]["customer_id"]

    pred_res = client.post("/api/v1/predict", json={"customer_id": customer_id}, headers={"Authorization": f"Bearer {token}"})
    assert pred_res.status_code == 200, pred_res.text
    payload = pred_res.json()

    assert "customer_id" in payload
    assert "password_hash" not in payload
    assert "access_token" not in payload
    assert "refresh_token" not in payload
    assert "db_path" not in payload
    assert "model_path" not in payload


def test_customer_resource_access_depends_on_authenticated_user_permissions():
    analyst_token = _login("Analyst")
    admin_token = _login("Admin")

    list_res = client.get("/api/v1/customers?page=1&page_size=5", headers={"Authorization": f"Bearer {analyst_token}"})
    customer_id = list_res.json()["items"][0]["customer_id"]

    detail_res = client.get(f"/api/v1/customers/{customer_id}?reveal_pii=true", headers={"Authorization": f"Bearer {analyst_token}"})
    assert detail_res.status_code == 403

    admin_res = client.get(f"/api/v1/customers/{customer_id}?reveal_pii=true", headers={"Authorization": f"Bearer {admin_token}"})
    assert admin_res.status_code in (200, 404)
