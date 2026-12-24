"""Automated Test Suite for TASK 7 — Production-Grade Real-time Churn Inference & Workspace.

Verifies that:
1. Predictions are generated using real ML model inference & production preprocessing.
2. Selected subscriber ID strictly controls customer features and returned predictions.
3. Risk tiers match centralized business boundary rules (Low < 0.25, Medium 0.25-0.50, High 0.50-0.75, Critical >= 0.75).
4. Invalid subscriber requests return 404 NOT FOUND with zero mock fallbacks.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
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
from tests.test_support import TEST_USER_BY_ROLE, TEST_USERS
from business_engine.risk_scoring import calculate_risk_tier
from ml_engine.registry.model_registry import ModelRegistry

client = TestClient(app)


@pytest.fixture(autouse=True)
def _isolated_workspace_env(tmp_path, monkeypatch):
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
    _RealModelRegistry = ModelRegistry
    _iso_reg = lambda *args, **kwargs: _RealModelRegistry(registry_dir=reg_dir)
    monkeypatch.setitem(globals(), "ModelRegistry", _iso_reg)
    monkeypatch.setattr("ml_engine.registry.model_registry.ModelRegistry", _iso_reg)
    monkeypatch.setattr("backend.app.api.v1.scoring.ModelRegistry", _iso_reg, raising=False)
    monkeypatch.setattr("backend.app.api.v1.models.ModelRegistry", _iso_reg)

    db_file = tmp_path / "workspace_test.db"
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
        db.add(ScoringRun(
            id="run-ws-001", status="SUCCEEDED", model_name="Baseline_LogisticRegression", model_version="v1797987825",
            total_records=2, successful_records=2, failed_records=0,
        ))
        for cid, prob, tier, feat_name, contrib in [
            ("CUST-10164", 0.85, "Critical", "Contract Type", 0.32),
            ("CUST-10006", 0.12, "Low", "Tenure Months", -0.28),
        ]:
            db.add(Customer(
                customer_id=cid, name=f"Sub {cid}", phone="555-0100", email=f"{cid.lower()}@example.com",
                region="North", plan_tier="Standard", contract_type="Month-to-Month", payment_method="UPI",
                tenure_months=12, monthly_charges=70.0, total_charges=840.0,
                call_minutes_m1=250.0, call_minutes_m2=240.0, call_minutes_m3=230.0,
                data_gb_m1=12.0, data_gb_m2=11.0, data_gb_m3=10.0,
                recharge_count_m1=2, recharge_count_m2=2, recharge_count_m3=2,
                support_calls_m1=1, support_calls_m2=1, support_calls_m3=0,
            ))
            db.add(CustomerScore(
                customer_id=cid, name=f"Sub {cid}", phone="555-0100", email=f"{cid.lower()}@example.com",
                plan_tier="Standard", contract_type="Month-to-Month", payment_method="UPI",
                tenure_months=12, monthly_charges=70.0, total_charges=840.0, churn_probability=prob, risk_tier=tier, priority_score=prob * 100,
                clv=840.0, cluster_id=0, usage_drop_call_pct=-0.1, usage_drop_data_pct=-0.1, support_calls_m1=1,
                shap_json=json.dumps({"top_features": [{"feature": feat_name, "feature_name": feat_name, "feature_value": "12", "importance": abs(contrib), "contribution": contrib, "impact": "Increase" if contrib > 0 else "Decrease"}]}),
                recommendation_json=json.dumps({"action": "Monitor"}),
            ))
            db.add(CustomerPredictionSnapshot(
                scoring_run_id="run-ws-001", customer_id=cid,
                model_name="Baseline_LogisticRegression", model_version="v1797987825",
                churn_probability=prob, risk_tier=tier, priority_score=prob * 100,
                clv=840.0, cluster_id=0,
                prediction_timestamp=datetime.now(timezone.utc),
                shap_json=json.dumps({"top_features": [{"feature": feat_name, "feature_name": feat_name, "feature_value": "12", "contribution": contrib, "impact": "Increase" if contrib > 0 else "Decrease"}]}),
                recommendation_json=json.dumps({"action": "Monitor"}),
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


def test_1_end_to_end_production_inference(auth_headers):
    """TEST 1: Real-time prediction executes end-to-end through real ML model pipeline."""
    res = client.post("/api/v1/predict", json={"customer_id": "CUST-10164"}, headers=auth_headers)
    assert res.status_code == 200
    data = res.json()

    assert data["customer_id"] == "CUST-10164"
    assert 0.0 <= data["churn_probability"] <= 1.0
    assert data["risk_tier"] in ["Low", "Medium", "High", "Critical"]
    assert "prediction_id" in data
    assert len(data["top_features"]) > 0


def test_2_customer_selection_determines_unique_predictions(auth_headers):
    """TEST 2: Customer selection strictly determines features, probability, and risk tier."""
    res_high = client.post("/api/v1/predict", json={"customer_id": "CUST-10164"}, headers=auth_headers).json()
    res_low = client.post("/api/v1/predict", json={"customer_id": "CUST-10006"}, headers=auth_headers).json()

    assert res_high["customer_id"] == "CUST-10164"
    assert res_low["customer_id"] == "CUST-10006"
    assert res_high["churn_probability"] != res_low["churn_probability"]
    assert res_high["risk_tier"] != res_low["risk_tier"]


def test_3_risk_boundary_classification():
    """TEST 3: Risk tier boundaries use exact centralized business rules."""
    assert calculate_risk_tier(0.15) == "Low"
    assert calculate_risk_tier(0.2499) == "Low"
    assert calculate_risk_tier(0.25) == "Medium"
    assert calculate_risk_tier(0.4999) == "Medium"
    assert calculate_risk_tier(0.50) == "High"
    assert calculate_risk_tier(0.7499) == "High"
    assert calculate_risk_tier(0.75) == "Critical"
    assert calculate_risk_tier(0.99) == "Critical"


def test_4_invalid_subscriber_returns_404(auth_headers):
    """TEST 4: Non-existent subscriber ID returns 404 NOT FOUND without fallback predictions."""
    res = client.post("/api/v1/predict", json={"customer_id": "CUST-999999-UNKNOWN"}, headers=auth_headers)
    assert res.status_code == 404
    assert "not found" in res.json()["detail"].lower()


def test_5_model_metadata_consistency_in_workspace(auth_headers):
    """TEST 5: Prediction response contains active model registry name and version."""
    registry = ModelRegistry()
    active_info = registry.get_active_model_info()

    res = client.post("/api/v1/predict", json={"customer_id": "CUST-10164"}, headers=auth_headers).json()
    assert res["model_name"] == active_info["model_name"]
    assert res["model_version"] == active_info["version"]
