"""Tests for Task 8.4 — Model Artifact Recovery & Staging Verification."""

import json
from pathlib import Path
import shutil
from fastapi.testclient import TestClient
import pytest

from backend.app.main import app
from ml_engine.pipelines.inference import (
    FeatureSchemaError,
    ModelIntegrityError,
    ProductionInferenceService,
)
from ml_engine.pipelines.preprocessing import FittedPreprocessorBundle
from ml_engine.registry.model_registry import ModelRegistry, compute_file_sha256

STAGING_VERSION = "v1797986427"
LEGACY_VERSION = "v1788203728"


def _sample_valid_features() -> dict:
    return {
        "region": "North",
        "plan_tier": "Standard",
        "contract_type": "Month-to-Month",
        "payment_method": "Electronic Check",
        "tenure_months": 14,
        "monthly_charges": 74.5,
        "total_charges": 1043.0,
        "call_minutes_m1": 310.0,
        "call_minutes_m2": 290.0,
        "call_minutes_m3": 265.0,
        "data_gb_m1": 12.4,
        "data_gb_m2": 11.8,
        "data_gb_m3": 10.2,
        "recharge_count_m1": 2,
        "recharge_count_m2": 2,
        "recharge_count_m3": 1,
        "support_calls_m1": 1,
        "support_calls_m2": 2,
        "support_calls_m3": 2,
        "usage_drop_call_pct": -0.145,
        "usage_drop_data_pct": -0.177,
        "support_call_trend": 1,
        "avg_monthly_recharges": 1.67,
        "tenure_bucket": "12-24m",
    }


def _copy_staging_registry_to_tmp(tmp_path: Path, *, promote_staging: bool = True) -> ModelRegistry:
    """Create an isolated registry directory in tmp_path with the real staging model artifacts."""
    src_dir = Path("data/models")
    reg_dir = tmp_path / "models"
    reg_dir.mkdir(parents=True, exist_ok=True)

    src_meta = json.loads((src_dir / "registry_metadata.json").read_text(encoding="utf-8"))
    staging_entry = dict(src_meta["models"][STAGING_VERSION])

    art_name = Path(staging_entry["artifact_path"]).name
    prep_name = Path(staging_entry["preprocessor_path"]).name
    shutil.copy2(src_dir / art_name, reg_dir / art_name)
    shutil.copy2(src_dir / prep_name, reg_dir / prep_name)

    staging_entry["artifact_path"] = str(reg_dir / art_name)
    staging_entry["preprocessor_path"] = str(reg_dir / prep_name)
    if promote_staging:
        staging_entry["status"] = "PROMOTED"
        staging_entry["lifecycle_stage"] = "PRODUCTION"

    isolated_meta = {
        "models": {STAGING_VERSION: staging_entry},
        "promoted_version": STAGING_VERSION if promote_staging else None,
    }
    (reg_dir / "registry_metadata.json").write_text(json.dumps(isolated_meta, indent=2), encoding="utf-8")
    return ModelRegistry(registry_dir=reg_dir)


# ── 1. Registry, Provenance, and Legacy Preservation ──────────────────────────

def test_staging_model_registered_with_relative_paths_provenance_and_legacy_preserved():
    reg = ModelRegistry()
    meta = reg._load_metadata()

    # Legacy model preserved untouched and still unpromoted/unverified
    assert LEGACY_VERSION in meta["models"]
    assert meta["promoted_version"] == LEGACY_VERSION
    assert reg.verify_integrity(LEGACY_VERSION) is False

    # New staging model present with complete metadata and relative paths
    assert STAGING_VERSION in meta["models"]
    entry = meta["models"][STAGING_VERSION]
    assert entry["lifecycle_stage"] == "STAGING"
    assert entry["status"] == "CANDIDATE"
    assert not entry["artifact_path"].startswith("/Users/")
    assert not entry["preprocessor_path"].startswith("/Users/")
    assert entry["schema_version"] == "2.0.0"
    assert entry["feature_contract_version"] == "2.0.0"
    assert entry["preprocessing_version"] == "1.0.0"
    assert entry["dataset_id"] == "telco_WA_Fn-UseC_-Telco-Customer-Churn"
    assert entry["dataset_checksum"]
    assert entry["training_timestamp"]
    assert entry["dependency_versions"]
    assert reg.verify_integrity(STAGING_VERSION) is True

    art_path = reg._resolve_artifact_path(entry)
    assert art_path.exists()
    assert compute_file_sha256(art_path) == entry["sha256"]


# ── 2. ProductionInferenceService Verification ────────────────────────────────

def test_production_inference_loads_and_predicts_with_staging_model():
    reg = ModelRegistry()
    service = ProductionInferenceService(registry=reg)

    # Default unpinned load still rejects legacy unverified active model
    with pytest.raises(ModelIntegrityError):
        service.load_production_model()

    # Loading the verified staging model succeeds with fitted preprocessor bundle
    handle = service.load_production_model(version=STAGING_VERSION)
    assert handle.model_version == STAGING_VERSION
    assert handle.model_name == "Baseline_LogisticRegression"
    assert handle.lifecycle_stage == "STAGING"
    assert isinstance(handle.preprocessor, FittedPreprocessorBundle)

    result = service.predict_single(_sample_valid_features(), model_handle=handle)
    assert 0.0 <= result.churn_probability <= 1.0
    assert result.model_version == STAGING_VERSION
    assert result.model_name == "Baseline_LogisticRegression"


def test_production_inference_rejects_invalid_inputs_on_staging_model():
    service = ProductionInferenceService(registry=ModelRegistry())
    handle = service.load_production_model(version=STAGING_VERSION)

    missing_feature = _sample_valid_features()
    missing_feature.pop("tenure_months")
    with pytest.raises(FeatureSchemaError):
        service.predict_single(missing_feature, model_handle=handle)

    nan_feature = _sample_valid_features()
    nan_feature["monthly_charges"] = float("nan")
    with pytest.raises(FeatureSchemaError):
        service.predict_single(nan_feature, model_handle=handle)


# ── 3. Readiness Endpoint Verification ────────────────────────────────────────

def test_ready_succeeds_with_valid_db_and_isolated_staging_model(monkeypatch, tmp_path):
    iso_reg = _copy_staging_registry_to_tmp(tmp_path, promote_staging=True)
    monkeypatch.setattr("backend.app.api.v1.health.check_db_connected", lambda: (True, "connected"))
    monkeypatch.setattr("backend.app.api.v1.health.ModelRegistry", lambda: iso_reg)

    client = TestClient(app)
    res = client.get("/api/v1/ready")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ready"
    assert body["checks"] == {
        "database": True,
        "model_registry": True,
        "artifact_integrity": True,
        "schema_compatibility": True,
    }


def test_ready_fails_when_db_unavailable(monkeypatch, tmp_path):
    iso_reg = _copy_staging_registry_to_tmp(tmp_path, promote_staging=True)
    monkeypatch.setattr("backend.app.api.v1.health.check_db_connected", lambda: (False, "disconnected"))
    monkeypatch.setattr("backend.app.api.v1.health.ModelRegistry", lambda: iso_reg)

    client = TestClient(app)
    res = client.get("/api/v1/ready")
    assert res.status_code == 503
    body = res.json()
    assert body["status"] == "not_ready"
    assert body["checks"]["database"] is False


def test_ready_fails_when_artifact_missing_or_checksum_mismatch(monkeypatch, tmp_path):
    iso_reg = _copy_staging_registry_to_tmp(tmp_path, promote_staging=True)
    monkeypatch.setattr("backend.app.api.v1.health.check_db_connected", lambda: (True, "connected"))
    monkeypatch.setattr("backend.app.api.v1.health.ModelRegistry", lambda: iso_reg)

    client = TestClient(app)

    # 1. Checksum mismatch
    art_file = next((tmp_path / "models").glob("*_v*.joblib"))
    original_bytes = art_file.read_bytes()
    art_file.write_bytes(original_bytes + b"tamper")
    res_tamper = client.get("/api/v1/ready")
    assert res_tamper.status_code == 503
    assert res_tamper.json()["checks"]["artifact_integrity"] is False
    assert "/Users/" not in res_tamper.text

    # 2. Missing artifact
    art_file.unlink()
    res_missing = client.get("/api/v1/ready")
    assert res_missing.status_code == 503
    assert res_missing.json()["checks"]["artifact_integrity"] is False
    assert "/Users/" not in res_missing.text


def test_ready_fails_when_schema_incompatible(monkeypatch, tmp_path):
    iso_reg = _copy_staging_registry_to_tmp(tmp_path, promote_staging=True)
    meta_file = tmp_path / "models" / "registry_metadata.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    meta["models"][STAGING_VERSION]["schema_version"] = "99.0.0"
    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    monkeypatch.setattr("backend.app.api.v1.health.check_db_connected", lambda: (True, "connected"))
    monkeypatch.setattr("backend.app.api.v1.health.ModelRegistry", lambda: iso_reg)

    client = TestClient(app)
    res = client.get("/api/v1/ready")
    assert res.status_code == 503
    body = res.json()
    assert body["status"] == "not_ready"
    assert body["checks"]["artifact_integrity"] is True
    assert body["checks"]["schema_compatibility"] is False
