"""Tests for Model Registry Consistency, Integrity Verification, and Legacy Rejection.

Uses an isolated temporary ModelRegistry and SQLite database so tests are deterministic
and never mutate `data/models/registry_metadata.json` or local PostgreSQL records.
"""

import hashlib
import json
from datetime import datetime, timezone

import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import backend.app.api.v1.health as health_api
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
from ml_engine.schema import (
    FEATURE_CONTRACT_VERSION,
    MODEL_FEATURE_SET,
    SCHEMA_VERSION,
    check_schema_compatibility,
)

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
def isolated_env(tmp_path, monkeypatch):
    """Provide an isolated ModelRegistry + SQLite DB for registry consistency tests."""
    # 1. Isolated SQLite DB
    db_file = tmp_path / "registry_consistency.db"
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
        db.add(
            CustomerScore(
                customer_id="CUST-10164",
                tenure_months=14,
                monthly_charges=79.5,
                total_charges=1113.0,
                contract_type="Month-to-Month",
                plan_tier="Pro",
                payment_method="Credit Card",
                churn_probability=0.72,
                risk_tier="High",
                clv=1800.0,
                priority_score=78.0,
                cluster_id=1,
            )
        )
        now = datetime.now(timezone.utc)
        db.add(
            ScoringRun(
                id="run-reg-001",
                status="SUCCEEDED",
                model_name="ChurnXGBoost",
                model_version="v_test_001",
                schema_version=SCHEMA_VERSION,
                feature_contract_version=FEATURE_CONTRACT_VERSION,
                total_records=1,
                successful_records=1,
                failed_records=0,
                started_at=now,
                completed_at=now,
                created_at=now,
                updated_at=now,
            )
        )
        db.add(
            CustomerPredictionSnapshot(
                scoring_run_id="run-reg-001",
                customer_id="CUST-10164",
                model_name="ChurnXGBoost",
                model_version="v_test_001",
                churn_probability=0.72,
                risk_tier="High",
                priority_score=78.0,
                clv=1800.0,
                cluster_id=1,
                threshold=0.50,
                status="SUCCEEDED",
                prediction_timestamp=now,
                created_at=now,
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

    # 2. Isolated ModelRegistry with two valid versioned models + one legacy unversioned entry
    reg_dir = tmp_path / "models"
    reg_dir.mkdir(parents=True, exist_ok=True)

    dummy_v1 = DummyClassifier(strategy="constant", constant=0)
    dummy_v1.fit([[0.0], [1.0]], [0, 1])
    path_v1 = reg_dir / "model_v_test_001.joblib"
    joblib.dump(dummy_v1, path_v1)

    dummy_v2 = DummyClassifier(strategy="constant", constant=1)
    dummy_v2.fit([[0.0], [1.0]], [0, 1])
    path_v2 = reg_dir / "model_v_test_002.joblib"
    joblib.dump(dummy_v2, path_v2)

    legacy_path = reg_dir / "model_v_legacy.joblib"
    joblib.dump(dummy_v1, legacy_path)

    metadata = {
        "promoted_version": "v_test_001",
        "models": {
            "v_legacy_unversioned": {
                "version": "v_legacy_unversioned",
                "model_name": "ChurnLegacy",
                "artifact_path": str(legacy_path),
                "sha256": None,
                "schema_version": None,
                "feature_contract_version": None,
                "feature_names": list(MODEL_FEATURE_SET),
                "metrics": {"roc_auc": 0.70},
                "lifecycle_state": "TRAINED",
                "is_production": False,
                "evaluation_status": "EVALUATED",
                "registered_at": now.isoformat(),
            },
            "v_test_001": {
                "version": "v_test_001",
                "model_name": "ChurnXGBoost",
                "artifact_path": str(path_v1),
                "sha256": _sha256_file(path_v1),
                "schema_version": SCHEMA_VERSION,
                "feature_contract_version": FEATURE_CONTRACT_VERSION,
                "feature_names": list(MODEL_FEATURE_SET),
                "metrics": {
                    "precision": 0.81,
                    "recall": 0.76,
                    "f1": 0.784,
                    "roc_auc": 0.855,
                    "pr_auc": 0.802,
                },
                "lifecycle_state": "PRODUCTION",
                "is_production": True,
                "evaluation_status": "EVALUATED",
                "registered_at": now.isoformat(),
            },
            "v_test_002": {
                "version": "v_test_002",
                "model_name": "ChurnLightGBM",
                "artifact_path": str(path_v2),
                "sha256": _sha256_file(path_v2),
                "schema_version": SCHEMA_VERSION,
                "feature_contract_version": FEATURE_CONTRACT_VERSION,
                "feature_names": list(MODEL_FEATURE_SET),
                "metrics": {
                    "precision": 0.86,
                    "recall": 0.80,
                    "f1": 0.829,
                    "roc_auc": 0.891,
                    "pr_auc": 0.845,
                },
                "lifecycle_state": "VALIDATED",
                "is_production": False,
                "evaluation_status": "EVALUATED",
                "registered_at": now.isoformat(),
            },
        },
    }
    (reg_dir / "registry_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    def _make_isolated_registry(*args, **kwargs):
        return ModelRegistry(registry_dir=reg_dir)

    monkeypatch.setattr(registry_module, "ModelRegistry", _make_isolated_registry)
    monkeypatch.setattr(models_api, "ModelRegistry", _make_isolated_registry)
    monkeypatch.setattr(health_api, "ModelRegistry", _make_isolated_registry)

    try:
        yield {"reg_dir": reg_dir, "TestSessionLocal": TestSessionLocal}
    finally:
        app.dependency_overrides.clear()


def test_1_model_info_returns_active_registry_model(auth_headers, isolated_env):
    """GET /model-info returns authoritative active model metadata from the registry."""
    res = client.get("/api/v1/model-info", headers=auth_headers)
    assert res.status_code == 200
    data = res.json()
    assert data["model_name"] == "ChurnXGBoost"
    assert data["model_version"] == "v_test_001"
    assert data["model_ready"] is True
    assert data["integrity_verified"] is True


def test_2_health_reports_healthy_for_verified_active_model(auth_headers, isolated_env):
    """GET /health verifies active model artifact integrity and reports healthy."""
    res = client.get("/api/v1/health", headers=auth_headers)
    assert res.status_code == 200
    data = res.json()
    assert data["model_active"] is True
    assert data["artifact_integrity_verified"] is True
    assert data["model_version"] == "v_test_001"


def test_3_models_metrics_returns_exact_active_model_metrics(auth_headers, isolated_env):
    """GET /models/metrics returns the active model's registered evaluation metrics."""
    res = client.get("/api/v1/models/metrics", headers=auth_headers)
    assert res.status_code == 200
    data = res.json()
    assert data["current_model_version"] == "v_test_001"
    assert data["offline_evaluation"]["version"] == "v_test_001"
    assert data["offline_evaluation"]["evaluation_status"] == "EVALUATED"
    assert data["offline_evaluation"]["roc_auc"] == pytest.approx(0.855)
    assert data["offline_evaluation"]["f1"] == pytest.approx(0.784)


def test_4_predict_returns_snapshot_model_version(auth_headers, isolated_env):
    """POST /predict returns the snapshot's authoritative model_name, model_version, and scoring_run_id."""
    res = client.post("/api/v1/predict", json={"customer_id": "CUST-10164"}, headers=auth_headers)
    assert res.status_code == 200
    data = res.json()
    assert data["customer_id"] == "CUST-10164"
    assert data["model_name"] == "ChurnXGBoost"
    assert data["model_version"] == "v_test_001"
    assert data["scoring_run_id"] == "run-reg-001"
    assert data["churn_probability"] == pytest.approx(0.72)


def test_5_valid_versioned_model_promotion_succeeds(auth_headers, isolated_env):
    """Promoting a valid versioned model with matching SHA-256 and schema succeeds."""
    res = client.post("/api/v1/models/promote/v_test_002", headers=auth_headers)
    assert res.status_code == 200
    assert res.json()["promoted"]["version"] == "v_test_002"

    info_res = client.get("/api/v1/model-info", headers=auth_headers)
    assert info_res.status_code == 200
    assert info_res.json()["model_version"] == "v_test_002"
    assert info_res.json()["model_name"] == "ChurnLightGBM"


def test_6_legacy_unversioned_model_is_unverified_and_rejected_on_promotion(auth_headers, isolated_env):
    """Legacy unversioned models fail integrity/schema checks and cannot be promoted."""
    reg = ModelRegistry(registry_dir=isolated_env["reg_dir"])

    assert reg.verify_integrity("v_legacy_unversioned") is False

    compat, _ = check_schema_compatibility(
        schema_version=None,
        feature_contract_version=None,
        expected_features=list(MODEL_FEATURE_SET),
    )
    assert compat is False

    with pytest.raises(ValueError):
        reg.promote_model("v_legacy_unversioned")

    with pytest.raises(ValueError):
        reg.transition_lifecycle("v_legacy_unversioned", "STAGING")

    with pytest.raises(ValueError):
        reg.transition_lifecycle("v_legacy_unversioned", "PRODUCTION")

    # API promotion must also reject and leave v_test_001 as active production model
    res = client.post("/api/v1/models/promote/v_legacy_unversioned", headers=auth_headers)
    assert res.status_code in (400, 422)

    active = reg.get_active_model_info()
    assert active["version"] == "v_test_001"


def test_7_workspace_legacy_registry_entries_are_not_backfilled():
    """Real workspace registry_metadata.json legacy entries remain unbackfilled and fail closed."""
    real_reg = ModelRegistry()
    models = real_reg.list_models()
    assert len(models) >= 1
    legacy_entries = [m for m in models if not m.get("schema_version") or not m.get("feature_contract_version")]
    for entry in legacy_entries:
        compat, _ = check_schema_compatibility(
            schema_version=entry.get("schema_version"),
            feature_contract_version=entry.get("feature_contract_version"),
            expected_features=entry.get("feature_names"),
        )
        assert compat is False
