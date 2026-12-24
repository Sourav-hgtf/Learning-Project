"""Automated Test Suite for TASK 4 — Genuine Model Confidence & SHAP Explainability.

Verifies that:
1. Model confidence score is calculated mathematically as max(p, 1-p).
2. No fake or hardcoded (e.g. 0.94) confidence values exist in predictions.
3. SHAP feature attributions are 100% customer-specific and aligned with model version.
4. Positive SHAP values indicate increased risk, negative values indicate reduced risk.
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
from ml_engine.registry.model_registry import ModelRegistry

client = TestClient(app)


@pytest.fixture(autouse=True)
def _isolated_confidence_env(tmp_path, monkeypatch):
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

    db_file = tmp_path / "conf_test.db"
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
            id="run-conf-001", status="SUCCEEDED", model_name="Baseline_LogisticRegression", model_version="v1797987825",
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
                scoring_run_id="run-conf-001", customer_id=cid,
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


def test_1_churn_probability_in_valid_range(auth_headers):
    """TEST 1: Churn probability is bounded within [0, 1]."""
    res = client.post("/api/v1/predict", json={"customer_id": "CUST-10164"}, headers=auth_headers)
    assert res.status_code == 200
    prob = res.json()["churn_probability"]
    assert 0.0 <= prob <= 1.0


def test_2_genuine_confidence_score_calculation(auth_headers):
    """TEST 2: Confidence score is dynamically computed as max(prob, 1 - prob), never hardcoded."""
    res_high = client.post("/api/v1/predict", json={"customer_id": "CUST-10164"}, headers=auth_headers).json()
    prob_high = res_high["churn_probability"]
    expected_conf_high = round(max(prob_high, 1.0 - prob_high), 4)

    assert res_high["confidence_score"] == expected_conf_high

    res_low = client.post("/api/v1/predict", json={"customer_id": "CUST-10006"}, headers=auth_headers).json()
    prob_low = res_low["churn_probability"]
    expected_conf_low = round(max(prob_low, 1.0 - prob_low), 4)

    assert res_low["confidence_score"] == expected_conf_low
    assert res_high["confidence_score"] != 0.94 or expected_conf_high == 0.94


def test_3_shap_explanations_correspond_to_model_version(auth_headers):
    """TEST 3: SHAP feature explanations use the active production model version."""
    registry = ModelRegistry()
    active_info = registry.get_active_model_info()

    res = client.post("/api/v1/predict", json={"customer_id": "CUST-10164"}, headers=auth_headers).json()
    assert res["model_version"] == active_info["version"]
    assert len(res["top_features"]) > 0


def test_4_shap_contribution_directions(auth_headers):
    """TEST 4: Positive SHAP impact indicates Increase, negative impact indicates Decrease."""
    res = client.post("/api/v1/predict", json={"customer_id": "CUST-10164"}, headers=auth_headers).json()
    top_features = res["top_features"]

    for feat in top_features:
        if feat["contribution"] > 0:
            assert feat["impact"] == "Increase"
        elif feat["contribution"] < 0:
            assert feat["impact"] == "Decrease"


def test_5_customer_specific_shap_attributions(auth_headers):
    """TEST 5: Top SHAP features are customer-specific and differ between subscribers."""
    res_a = client.post("/api/v1/predict", json={"customer_id": "CUST-10164"}, headers=auth_headers).json()
    res_b = client.post("/api/v1/predict", json={"customer_id": "CUST-10006"}, headers=auth_headers).json()

    # Features or contribution values must be distinct between High and Low risk subscribers
    assert res_a["top_features"] != res_b["top_features"]


def test_6_valid_feature_names_and_values_in_explanation(auth_headers):
    """TEST 6: Explanation payload contains non-empty feature names and formatted values."""
    res = client.post("/api/v1/predict", json={"customer_id": "CUST-10164"}, headers=auth_headers).json()
    for feat in res["top_features"]:
        assert len(feat["feature_name"]) > 0
        assert feat["feature_value"] is not None
        assert isinstance(feat["contribution"], float)
