"""Tests for Task 8.6 — Production Promotion Safety Remediation."""

import json
import os
from pathlib import Path
import shutil
import pytest

from ml_engine.pipelines.training import train_churn_classification_pipeline
from ml_engine.registry.model_registry import (
    LifecycleTransitionError,
    ModelRegistry,
    RegistryCorruptedError,
)

PRIMARY_STAGING = "v1797987825"
ROLLBACK_STAGING = "v1797987826"
LEGACY_VERSION = "v1788203728"


def _copy_two_candidates_to_tmp(tmp_path: Path) -> ModelRegistry:
    src_dir = Path("data/models")
    reg_dir = tmp_path / "models"
    reg_dir.mkdir(parents=True, exist_ok=True)
    src_meta = json.loads((src_dir / "registry_metadata.json").read_text(encoding="utf-8"))

    models_map = {}
    for ver in (PRIMARY_STAGING, ROLLBACK_STAGING):
        entry = dict(src_meta["models"][ver])
        art_name = Path(entry["artifact_path"]).name
        prep_name = Path(entry["preprocessor_path"]).name
        shutil.copy2(src_dir / art_name, reg_dir / art_name)
        shutil.copy2(src_dir / prep_name, reg_dir / prep_name)
        entry["artifact_path"] = str(reg_dir / art_name)
        entry["preprocessor_path"] = str(reg_dir / prep_name)
        models_map[ver] = entry

    (reg_dir / "registry_metadata.json").write_text(
        json.dumps({"models": models_map, "promoted_version": None}, indent=2),
        encoding="utf-8",
    )
    return ModelRegistry(registry_dir=reg_dir)


# ── 1. Evaluation Leakage Fix ─────────────────────────────────────────────────

def test_training_separates_validation_selection_from_untouched_test_evaluation(monkeypatch, tmp_path):
    reg_dir = tmp_path / "models"
    monkeypatch.setattr("ml_engine.pipelines.training.ModelRegistry", lambda: ModelRegistry(registry_dir=reg_dir))

    report = train_churn_classification_pipeline(
        processed_data_path="data/processed/telco_features.parquet",
        promote_best=False,
        register_best=False,
        data_source="telco",
        dataset_id="telco_WA_Fn-UseC_-Telco-Customer-Churn",
    )

    assert "selection_metrics_summary" in report
    assert "metrics_summary" in report
    winner = report["best_model_name"]
    # Validation selection metrics must be distinct from the untouched final test metrics
    assert report["selection_metrics_summary"][winner] != report["metrics_summary"][winner]


# ── 2. Atomic Registry Metadata Writes ────────────────────────────────────────

def test_atomic_save_metadata_succeeds_and_cleans_temp_files(tmp_path):
    reg = ModelRegistry(registry_dir=tmp_path)
    payload = {"models": {"v1": {"model_name": "M", "version": "v1"}}, "promoted_version": None}
    reg._save_metadata(payload)

    assert reg._load_metadata() == payload
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.parametrize(
    "failure_target,exc",
    [
        ("json.dump", TypeError("unserializable secret-token-123")),
        ("os.fsync", OSError("disk flush error")),
        ("os.replace", PermissionError("atomic replace denied")),
    ],
)
def test_atomic_save_metadata_preserves_original_and_cleans_tmp_on_failure(monkeypatch, tmp_path, failure_target, exc):
    reg = ModelRegistry(registry_dir=tmp_path)
    original = {"models": {"v_orig": {"model_name": "Orig", "version": "v_orig"}}, "promoted_version": "v_orig"}
    reg._save_metadata(original)
    original_bytes = reg.metadata_file.read_bytes()

    def _boom(*args, **kwargs):
        raise exc

    if failure_target == "json.dump":
        monkeypatch.setattr("ml_engine.registry.model_registry.json.dump", _boom)
    elif failure_target == "os.fsync":
        monkeypatch.setattr("ml_engine.registry.model_registry.os.fsync", _boom)
    elif failure_target == "os.replace":
        monkeypatch.setattr("ml_engine.registry.model_registry.os.replace", _boom)

    with pytest.raises(RegistryCorruptedError) as exc_info:
        reg._save_metadata({"models": {}, "promoted_version": None})

    assert str(tmp_path) not in str(exc_info.value)
    assert "secret-token-123" not in str(exc_info.value)
    assert reg.metadata_file.read_bytes() == original_bytes
    assert reg._load_metadata() == original
    assert list(tmp_path.glob("*.tmp")) == []


# ── 3. Rollback Candidate & Isolated Lifecycle Switching ──────────────────────

def test_live_registry_has_two_valid_staging_candidates_and_unchanged_promoted_version():
    reg = ModelRegistry()
    meta = reg._load_metadata()

    assert meta["promoted_version"] == LEGACY_VERSION
    for ver, expected_name in ((PRIMARY_STAGING, "Baseline_LogisticRegression"), (ROLLBACK_STAGING, "Candidate_RandomForest")):
        entry = meta["models"][ver]
        assert entry["model_name"] == expected_name
        assert entry["lifecycle_stage"] == "STAGING"
        assert entry["status"] == "CANDIDATE"
        assert not entry["artifact_path"].startswith("/Users/")
        assert not entry["preprocessor_path"].startswith("/Users/")
        assert reg.verify_integrity(ver) is True


def test_isolated_promotion_rollback_and_failure_isolation(tmp_path):
    reg = _copy_two_candidates_to_tmp(tmp_path)

    # 1. Promote primary candidate
    reg.promote_model(PRIMARY_STAGING)
    assert reg.get_active_model_info()["version"] == PRIMARY_STAGING

    # 2. Switch to rollback candidate (retires primary)
    reg.promote_model(ROLLBACK_STAGING)
    meta = reg._load_metadata()
    assert meta["promoted_version"] == ROLLBACK_STAGING
    assert meta["models"][PRIMARY_STAGING]["lifecycle_stage"] == "RETIRED"

    # 3. Direct promotion of RETIRED model is rejected and leaves active pointer unchanged
    with pytest.raises(LifecycleTransitionError):
        reg.promote_model(PRIMARY_STAGING)
    assert reg._load_metadata()["promoted_version"] == ROLLBACK_STAGING

    # 4. Schema incompatibility & checksum mismatch leave active pointer unchanged
    bad_meta = reg._load_metadata()
    bad_meta["models"][PRIMARY_STAGING]["lifecycle_stage"] = "APPROVED"
    bad_meta["models"][PRIMARY_STAGING]["schema_version"] = "99.0.0"
    reg._save_metadata(bad_meta)
    with pytest.raises(LifecycleTransitionError):
        reg.promote_model(PRIMARY_STAGING)
    assert reg._load_metadata()["promoted_version"] == ROLLBACK_STAGING

    # Restore schema version, tamper artifact -> rejected without changing promoted_version
    bad_meta["models"][PRIMARY_STAGING]["schema_version"] = "2.0.0"
    reg._save_metadata(bad_meta)
    art_path = Path(bad_meta["models"][PRIMARY_STAGING]["artifact_path"])
    original_bytes = art_path.read_bytes()
    art_path.write_bytes(original_bytes + b"corrupt")
    with pytest.raises(RegistryCorruptedError):
        reg.promote_model(PRIMARY_STAGING)
    assert reg._load_metadata()["promoted_version"] == ROLLBACK_STAGING

    # Restore artifact -> controlled rollback (RETIRED -> APPROVED -> PRODUCTION) succeeds and keeps all files
    art_path.write_bytes(original_bytes)
    reg.promote_model(PRIMARY_STAGING)
    assert reg._load_metadata()["promoted_version"] == PRIMARY_STAGING
    assert art_path.exists()
    assert Path(reg._load_metadata()["models"][ROLLBACK_STAGING]["artifact_path"]).exists()
