"""Tests for /api/v1/predict Model-Version Attribution Correctness.

Verifies that stored-snapshot prediction lookup always reports the exact model_name,
model_version, scoring_run_id, and probability from the latest completed snapshot—never
substituting the currently active production model version.
"""

import hashlib
import json
from datetime import datetime, timedelta, timezone

import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import backend.app.api.v1.models as models_api
import ml_engine.registry.model_registry as registry_module
from backend.app.core.security import create_access_token
from backend.app.db.base import Base
from backend.app.db.models.customer import CustomerScore
from backend.app.db.models.scoring_run import CustomerPredictionSnapshot, ScoringRun
from backend.app.db.models.user import User
from backend.app.db.session import get_db
from backend.app.main import app
from ml_engine.registry.model_registry import ModelRegistry
from ml_engine.schema import FEATURE_CONTRACT_VERSION, MODEL_FEATURE_SET, SCHEMA_VERSION

client = TestClient(app)


def _sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


@pytest.fixture
def auth_headers():
    token = create_access_token(
        subject={"sub": "usr-admin-001", "email": "samalsouravranjan@gmail.com", "role": "Admin"}
    )
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def attribution_env(tmp_path, monkeypatch):
    """Isolated SQLite DB + isolated ModelRegistry with v1 active and v2 promotable."""
    db_file = tmp_path / "predict_attribution.db"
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
                    customer_id="CUST-ATTR-1",
                    tenure_months=18,
                    monthly_charges=70.0,
                    total_charges=1260.0,
                    contract_type="Month-to-Month",
                    plan_tier="Pro",
                    payment_method="Credit Card",
                    churn_probability=0.99,  # Deliberately different from snapshot to prove snapshot is authoritative
                    risk_tier="High",
                    clv=1500.0,
                    priority_score=90.0,
                    cluster_id=1,
                ),
                CustomerScore(
                    customer_id="CUST-NO-SNAP",
                    tenure_months=24,
                    monthly_charges=55.0,
                    total_charges=1320.0,
                    contract_type="One Year",
                    plan_tier="Basic",
                    payment_method="Bank Transfer",
                    churn_probability=0.33,
                    risk_tier="Medium",
                    clv=1900.0,
                    priority_score=40.0,
                    cluster_id=0,
                ),
            ]
        )
        t1 = datetime.now(timezone.utc) - timedelta(hours=2)
        db.add(
            ScoringRun(
                id="run-v1",
                status="SUCCEEDED",
                model_name="ModelV1",
                model_version="v1_0_0",
                schema_version=SCHEMA_VERSION,
                feature_contract_version=FEATURE_CONTRACT_VERSION,
                total_records=1,
                successful_records=1,
                failed_records=0,
                started_at=t1,
                completed_at=t1,
                created_at=t1,
                updated_at=t1,
            )
        )
        db.add(
            CustomerPredictionSnapshot(
                scoring_run_id="run-v1",
                customer_id="CUST-ATTR-1",
                model_name="ModelV1",
                model_version="v1_0_0",
                churn_probability=0.64,
                risk_tier="High",
                priority_score=70.0,
                clv=1500.0,
                cluster_id=1,
                threshold=0.50,
                status="SUCCEEDED",
                prediction_timestamp=t1,
                created_at=t1,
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

    # Isolated registry with v1_0_0 active and v2_0_0 ready to promote
    reg_dir = tmp_path / "models"
    reg_dir.mkdir(parents=True, exist_ok=True)
    dummy = DummyClassifier(strategy="constant", constant=0)
    dummy.fit([[0.0], [1.0]], [0, 1])

    p1 = reg_dir / "v1.joblib"
    p2 = reg_dir / "v2.joblib"
    joblib.dump(dummy, p1)
    joblib.dump(dummy, p2)

    now_iso = datetime.now(timezone.utc).isoformat()
    meta = {
        "promoted_version": "v1_0_0",
        "models": {
            "v1_0_0": {
                "version": "v1_0_0",
                "model_name": "ModelV1",
                "artifact_path": str(p1),
                "sha256": _sha256_file(p1),
                "schema_version": SCHEMA_VERSION,
                "feature_contract_version": FEATURE_CONTRACT_VERSION,
                "feature_names": list(MODEL_FEATURE_SET),
                "metrics": {"roc_auc": 0.82},
                "lifecycle_state": "PRODUCTION",
                "is_production": True,
                "evaluation_status": "EVALUATED",
                "registered_at": now_iso,
            },
            "v2_0_0": {
                "version": "v2_0_0",
                "model_name": "ModelV2",
                "artifact_path": str(p2),
                "sha256": _sha256_file(p2),
                "schema_version": SCHEMA_VERSION,
                "feature_contract_version": FEATURE_CONTRACT_VERSION,
                "feature_names": list(MODEL_FEATURE_SET),
                "metrics": {"roc_auc": 0.90},
                "lifecycle_state": "VALIDATED",
                "is_production": False,
                "evaluation_status": "EVALUATED",
                "registered_at": now_iso,
            },
        },
    }
    (reg_dir / "registry_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def _make_reg(*args, **kwargs):
        return ModelRegistry(registry_dir=reg_dir)

    monkeypatch.setattr(registry_module, "ModelRegistry", _make_reg)
    monkeypatch.setattr(models_api, "ModelRegistry", _make_reg)

    try:
        yield {"TestSessionLocal": TestSessionLocal, "reg_dir": reg_dir}
    finally:
        app.dependency_overrides.clear()


def test_1_v1_snapshot_still_reports_v1_after_v2_promotion(auth_headers, attribution_env):
    """Promoting v2 in registry must NOT change model attribution of an existing v1 snapshot."""
    promote_res = client.post("/api/v1/models/promote/v2_0_0", headers=auth_headers)
    assert promote_res.status_code == 200

    res = client.post("/api/v1/predict", json={"customer_id": "CUST-ATTR-1"}, headers=auth_headers)
    assert res.status_code == 200
    data = res.json()
    assert data["model_name"] == "ModelV1"
    assert data["model_version"] == "v1_0_0"
    assert data["scoring_run_id"] == "run-v1"
    assert data["churn_probability"] == pytest.approx(0.64)


def test_2_newer_v2_snapshot_returns_v2_and_probability(auth_headers, attribution_env):
    """Once a newer completed v2 snapshot exists, /predict returns v2 and its probability."""
    db = attribution_env["TestSessionLocal"]()
    try:
        t2 = datetime.now(timezone.utc)
        db.add(
            ScoringRun(
                id="run-v2",
                status="SUCCEEDED",
                model_name="ModelV2",
                model_version="v2_0_0",
                schema_version=SCHEMA_VERSION,
                feature_contract_version=FEATURE_CONTRACT_VERSION,
                total_records=1,
                successful_records=1,
                failed_records=0,
                started_at=t2,
                completed_at=t2,
                created_at=t2,
                updated_at=t2,
            )
        )
        db.add(
            CustomerPredictionSnapshot(
                scoring_run_id="run-v2",
                customer_id="CUST-ATTR-1",
                model_name="ModelV2",
                model_version="v2_0_0",
                churn_probability=0.29,
                risk_tier="Low",
                priority_score=31.0,
                clv=1500.0,
                cluster_id=1,
                threshold=0.50,
                status="SUCCEEDED",
                prediction_timestamp=t2,
                created_at=t2,
            )
        )
        db.commit()
    finally:
        db.close()

    res = client.post("/api/v1/predict", json={"customer_id": "CUST-ATTR-1"}, headers=auth_headers)
    assert res.status_code == 200
    data = res.json()
    assert data["model_name"] == "ModelV2"
    assert data["model_version"] == "v2_0_0"
    assert data["scoring_run_id"] == "run-v2"
    assert data["churn_probability"] == pytest.approx(0.29)


def test_3_failed_or_incomplete_scoring_run_is_excluded(auth_headers, attribution_env):
    """Newer FAILED or RUNNING scoring runs must never override an earlier completed snapshot."""
    db = attribution_env["TestSessionLocal"]()
    try:
        t_later = datetime.now(timezone.utc) + timedelta(minutes=5)
        for idx, run_status in enumerate(("FAILED", "RUNNING", "PENDING")):
            rid = f"run-bad-{idx}"
            db.add(
                ScoringRun(
                    id=rid,
                    status=run_status,
                    model_name="ModelV2",
                    model_version="v2_0_0",
                    schema_version=SCHEMA_VERSION,
                    feature_contract_version=FEATURE_CONTRACT_VERSION,
                    total_records=1,
                    successful_records=0,
                    failed_records=1,
                    started_at=t_later,
                    created_at=t_later,
                    updated_at=t_later,
                )
            )
            db.add(
                CustomerPredictionSnapshot(
                    scoring_run_id=rid,
                    customer_id="CUST-ATTR-1",
                    model_name="ModelV2",
                    model_version="v2_0_0",
                    churn_probability=0.95,
                    risk_tier="High",
                    threshold=0.50,
                    status="SUCCEEDED",
                    prediction_timestamp=t_later,
                    created_at=t_later,
                )
            )
        db.commit()
    finally:
        db.close()

    res = client.post("/api/v1/predict", json={"customer_id": "CUST-ATTR-1"}, headers=auth_headers)
    assert res.status_code == 200
    data = res.json()
    assert data["model_version"] == "v1_0_0"
    assert data["scoring_run_id"] == "run-v1"
    assert data["churn_probability"] == pytest.approx(0.64)


def test_4_customer_without_valid_snapshot_returns_controlled_404(auth_headers, attribution_env):
    """Customer without a completed snapshot receives 404, even if CustomerScore exists."""
    res = client.post("/api/v1/predict", json={"customer_id": "CUST-NO-SNAP"}, headers=auth_headers)
    assert res.status_code == 404
    assert "No completed prediction snapshot" in res.json()["detail"]


def test_5_get_predict_never_substitutes_active_model_version(auth_headers, attribution_env):
    """GET /predict/{customer_id} also returns snapshot's model_version, not active registry model."""
    client.post("/api/v1/models/promote/v2_0_0", headers=auth_headers)

    res = client.get("/api/v1/predict/CUST-ATTR-1", headers=auth_headers)
    assert res.status_code == 200
    data = res.json()
    assert data["model_version"] == "v1_0_0"
    assert data["model_name"] == "ModelV1"
    assert data["scoring_run_id"] == "run-v1"
