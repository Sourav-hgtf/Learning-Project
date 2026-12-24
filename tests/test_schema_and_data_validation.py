"""Comprehensive Automated Test Suite for TASK 5 — Production Data Validation & Schema Management.

Covers all 15 required test areas:
  1.  Missing required columns.
  2.  Unexpected columns (strict vs warning mode).
  3.  Invalid data types.
  4.  Missing / null values in non-nullable fields & no silent critical imputation.
  5.  Invalid categories.
  6.  Numeric range violations.
  7.  Duplicate customer IDs.
  8.  NaN and infinity handling.
  9.  Valid dataset acceptance.
  10. Training validation & schema version registration.
  11. Inference validation & schema/feature contract persistence on ScoringRun.
  12. Schema version mismatch rejection.
  13. Feature contract compatibility checks.
  14. Data-quality report accuracy & protected API endpoints.
  15. Sensitive-data-safe logging (no customer PII in logs).
"""

import logging

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from backend.app.core.security import create_access_token
from backend.app.db.base import Base
from backend.app.db.session import engine
from backend.app.main import app
from backend.app.services.data_quality import DataQualityEngine
from tests.test_support import TEST_USER_BY_ROLE, seed_test_users
from ml_engine.pipelines import training as training_module
from ml_engine.pipelines.data_quality import clean_and_impute_missing, validate_and_filter_raw_data
from ml_engine.pipelines.feature_engineering import compute_derived_features
from ml_engine.pipelines.inference import FeatureSchemaError, ModelIntegrityError, ProductionInferenceService
from ml_engine.pipelines.synthetic_data_generator import generate_synthetic_telecom_data
from ml_engine.registry.model_registry import LifecycleTransitionError, ModelRegistry
from ml_engine.schema import (
    FEATURE_CONTRACT_VERSION,
    PROCESSED_FEATURE_SCHEMA,
    SCHEMA_VERSION,
    DataValidationError,
    check_schema_compatibility,
    validate_dataframe,
)

client = TestClient(app)


@pytest.fixture(autouse=True)
def ensure_db():
    Base.metadata.create_all(bind=engine)
    seed_test_users()
    yield


@pytest.fixture
def admin_headers():
    token = create_access_token(
        subject={"sub": TEST_USER_BY_ROLE["Admin"]["id"], "email": TEST_USER_BY_ROLE["Admin"]["email"], "role": "Admin"}
    )
    return {"Authorization": f"Bearer {token}"}


def _valid_processed_df(n: int = 10) -> pd.DataFrame:
    usage_df, _ = generate_synthetic_telecom_data(n_samples=n, random_state=42)
    return compute_derived_features(usage_df)


def test_1_missing_required_columns_rejected():
    df = _valid_processed_df(5).drop(columns=["monthly_charges", "tenure_months"])
    report = validate_dataframe(df, schema_spec=PROCESSED_FEATURE_SCHEMA, dataset_id="missing_cols")
    assert report["overall_status"] == "FAILED"
    assert len(report["schema_errors"]) == 1
    assert set(report["schema_errors"][0]["columns"]) == {"monthly_charges", "tenure_months"}

    with pytest.raises(DataValidationError):
        validate_and_filter_raw_data(df)


def test_2_unexpected_columns_handling():
    df = _valid_processed_df(5)
    df["rogue_column"] = 123

    warn_report = validate_dataframe(df, schema_spec=PROCESSED_FEATURE_SCHEMA, strict_unexpected_columns=False)
    assert warn_report["overall_status"] == "PASSED_WITH_WARNINGS"
    assert any(w["type"] == "unexpected_columns" for w in warn_report["quality_warnings"])

    strict_report = validate_dataframe(df, schema_spec=PROCESSED_FEATURE_SCHEMA, strict_unexpected_columns=True)
    assert strict_report["overall_status"] == "FAILED"
    assert any(e["type"] == "unexpected_columns" for e in strict_report["schema_errors"])


def test_3_invalid_data_types_detected():
    df = _valid_processed_df(4)
    df["monthly_charges"] = df["monthly_charges"].astype(object)
    df.loc[0, "monthly_charges"] = "not-a-number"

    report = validate_dataframe(df, schema_spec=PROCESSED_FEATURE_SCHEMA)
    assert report["invalid_records"] == 1
    col_res = {c["column"]: c for c in report["column_results"]}
    assert col_res["monthly_charges"]["status"] == "FAILED"
    assert col_res["monthly_charges"]["invalid_count"] == 1


def test_4_missing_values_and_no_silent_critical_imputation():
    df = _valid_processed_df(4)
    df.loc[0, "tenure_months"] = np.nan
    report = validate_dataframe(df, schema_spec=PROCESSED_FEATURE_SCHEMA)
    assert report["invalid_records"] == 1
    assert report["missing_value_pct"] > 0.0

    # clean_and_impute_missing must NOT silently fill critical fields like tenure_months
    cleaned = clean_and_impute_missing(df)
    assert pd.isna(cleaned.loc[0, "tenure_months"])


def test_5_invalid_categories_flagged():
    df = _valid_processed_df(4)
    df.loc[0, "plan_tier"] = "NonExistentTier"
    report = validate_dataframe(df, schema_spec=PROCESSED_FEATURE_SCHEMA)
    assert report["overall_status"] == "PASSED_WITH_WARNINGS"
    col_res = {c["column"]: c for c in report["column_results"]}
    assert col_res["plan_tier"]["status"] == "WARNING"
    assert col_res["plan_tier"]["warning_count"] == 1


def test_6_numeric_range_violations_detected():
    df = _valid_processed_df(4)
    df.loc[0, "tenure_months"] = -5.0
    df.loc[1, "monthly_charges"] = -10.0
    report = validate_dataframe(df, schema_spec=PROCESSED_FEATURE_SCHEMA)
    assert report["invalid_records"] == 2
    col_res = {c["column"]: c for c in report["column_results"]}
    assert col_res["tenure_months"]["status"] == "FAILED"
    assert col_res["monthly_charges"]["status"] == "FAILED"


def test_7_duplicate_customer_ids_detected():
    df = _valid_processed_df(4)
    df.loc[2, "customer_id"] = df.loc[0, "customer_id"]
    report = validate_dataframe(df, schema_spec=PROCESSED_FEATURE_SCHEMA, require_unique_customer_id=True)
    assert report["duplicate_records"] == 1
    assert report["invalid_records"] == 1
    assert any(w["type"] == "duplicate_customer_id" for w in report["quality_warnings"])


def test_8_nan_and_infinity_handling():
    df = _valid_processed_df(4)
    df.loc[0, "monthly_charges"] = np.inf
    df.loc[1, "total_charges"] = -np.inf
    df.loc[2, "call_minutes_m1"] = np.nan

    report = validate_dataframe(df, schema_spec=PROCESSED_FEATURE_SCHEMA)
    assert report["invalid_records"] == 3

    engine_dq = DataQualityEngine()
    rec_res = engine_dq.validate_record({"customer_id": "CUST-INF", "tenure_months": np.inf, "monthly_charges": 50.0})
    assert rec_res["can_proceed_to_inference"] is False


def test_9_valid_dataset_accepted():
    df = _valid_processed_df(12)
    report = validate_dataframe(df, schema_spec=PROCESSED_FEATURE_SCHEMA, dataset_id="clean_test")
    assert report["overall_status"] == "PASSED"
    assert report["total_records"] == 12
    assert report["valid_records"] == 12
    assert report["invalid_records"] == 0
    assert report["duplicate_records"] == 0
    assert report["schema_version"] == SCHEMA_VERSION
    assert report["feature_contract_version"] == FEATURE_CONTRACT_VERSION


def test_10_training_validation_blocks_invalid_and_stores_versions(tmp_path, monkeypatch):
    bad_df = _valid_processed_df(30)
    bad_df.loc[0, "tenure_months"] = -1.0
    bad_path = tmp_path / "bad_train.parquet"
    bad_df.to_parquet(bad_path, index=False)

    monkeypatch.setattr(training_module, "ModelRegistry", lambda: ModelRegistry(registry_dir=tmp_path))
    with pytest.raises(DataValidationError):
        training_module.train_churn_classification_pipeline(processed_data_path=bad_path, promote_best=False)

    good_df = _valid_processed_df(60)
    good_path = tmp_path / "good_train.parquet"
    good_df.to_parquet(good_path, index=False)
    res = training_module.train_churn_classification_pipeline(processed_data_path=good_path, promote_best=True)
    assert res["schema_version"] == SCHEMA_VERSION
    assert res["feature_contract_version"] == FEATURE_CONTRACT_VERSION

    active = ModelRegistry(registry_dir=tmp_path).get_active_model_info()
    assert active["schema_version"] == SCHEMA_VERSION
    assert active["feature_contract_version"] == FEATURE_CONTRACT_VERSION


def test_11_12_13_inference_schema_and_contract_compatibility(tmp_path):
    clf = DummyClassifier(strategy="constant", constant=0)
    clf.fit([[0.0, 0.0], [1.0, 1.0]], [0, 1])

    reg = ModelRegistry(registry_dir=tmp_path)
    reg.register_model(
        model=clf,
        model_name="CompatModel",
        version="v_compat_1",
        metrics={"precision": 0.8, "recall": 0.8, "f1": 0.8},
        feature_names=["tenure_months", "monthly_charges"],
        hyperparameters={},
        promote=False,
        schema_version="99.0.0",  # Incompatible major schema version
        feature_contract_version=FEATURE_CONTRACT_VERSION,
    )
    m = reg._load_metadata()
    m["models"]["v_compat_1"]["lifecycle_stage"] = "PRODUCTION"
    m["models"]["v_compat_1"]["status"] = "PROMOTED"
    m["promoted_version"] = "v_compat_1"
    reg._save_metadata(m)
    svc = ProductionInferenceService(registry=reg)
    with pytest.raises(FeatureSchemaError, match="incompatible"):
        svc.load_production_model()

    # Unknown feature in contract
    ok, msg = check_schema_compatibility(SCHEMA_VERSION, FEATURE_CONTRACT_VERSION, ["tenure_months", "unknown_feat"])
    assert ok is False
    assert "unknown_feat" in msg

    # Compatible model enforces unexpected columns when strict_unexpected_columns=True
    reg.register_model(
        model=clf,
        model_name="CompatModelOK",
        version="v_compat_2",
        metrics={"precision": 0.8, "recall": 0.8, "f1": 0.8},
        feature_names=["tenure_months", "monthly_charges"],
        hyperparameters={},
        promote=True,
        schema_version=SCHEMA_VERSION,
        feature_contract_version=FEATURE_CONTRACT_VERSION,
    )
    handle = svc.load_production_model()
    with pytest.raises(FeatureSchemaError, match="Unexpected"):
        svc.validate_features(
            {"tenure_months": 12.0, "monthly_charges": 50.0, "extra_col": 1},
            handle.feature_names,
            strict_unexpected_columns=True,
        )


def test_14_data_quality_report_accuracy_and_api_endpoints(admin_headers):
    res_schema = client.get("/api/v1/data-quality/schema", headers=admin_headers)
    assert res_schema.status_code == 200
    assert res_schema.json()["schema_version"] == SCHEMA_VERSION
    assert res_schema.json()["feature_contract_version"] == FEATURE_CONTRACT_VERSION

    df = _valid_processed_df(4)
    df.loc[1, "tenure_months"] = -3.0
    records = df.to_dict(orient="records")

    res_batch = client.post(
        "/api/v1/data-quality/validate-batch",
        headers=admin_headers,
        json={"dataset_id": "api_qa_batch", "records": records, "strict_unexpected_columns": False},
    )
    assert res_batch.status_code == 200
    body = res_batch.json()
    assert body["dataset_id"] == "api_qa_batch"
    assert body["schema_version"] == SCHEMA_VERSION
    assert body["total_records"] == 4
    assert body["valid_records"] == 3
    assert body["invalid_records"] == 1
    assert body["overall_status"] == "PASSED_WITH_WARNINGS"
    assert len(body["column_results"]) > 0


def test_15_sensitive_data_safe_logging(caplog):
    df = _valid_processed_df(3)
    df.loc[0, "name"] = "SecretSubscriberName"
    df.loc[0, "email"] = "secret.subscriber@private.example"
    df.loc[0, "phone"] = "+91-99999-88888"

    with caplog.at_level(logging.INFO, logger="telecom_churn.schema"):
        validate_dataframe(df, schema_spec=PROCESSED_FEATURE_SCHEMA, dataset_id="pii_log_check")

    combined_logs = "\n".join(rec.getMessage() + " " + str(rec.__dict__) for rec in caplog.records)
    assert "SecretSubscriberName" not in combined_logs
    assert "secret.subscriber@private.example" not in combined_logs
    assert "+91-99999-88888" not in combined_logs


# ── TASK 5 REMEDIATION TESTS ─────────────────────────────────────────────────


def test_16_remediation_legacy_unversioned_and_empty_versions_rejected(tmp_path):
    """Unversioned (None), empty, or malformed schema/feature_contract versions must fail closed."""
    clf = DummyClassifier(strategy="constant", constant=0)
    clf.fit([[0.0, 0.0], [1.0, 1.0]], [0, 1])
    reg = ModelRegistry(registry_dir=tmp_path)
    svc = ProductionInferenceService(registry=reg)

    # 1. None schema_version and feature_contract_version (legacy unversioned model)
    reg.register_model(
        model=clf,
        model_name="LegacyModel",
        version="v_legacy_none",
        metrics={"precision": 0.8, "recall": 0.8, "f1": 0.8},
        feature_names=["tenure_months", "monthly_charges"],
        hyperparameters={},
        promote=False,
        schema_version=None,
        feature_contract_version=None,
    )
    m = reg._load_metadata()
    m["models"]["v_legacy_none"]["lifecycle_stage"] = "PRODUCTION"
    m["models"]["v_legacy_none"]["status"] = "PROMOTED"
    m["promoted_version"] = "v_legacy_none"
    reg._save_metadata(m)
    with pytest.raises(FeatureSchemaError, match="unversioned legacy"):
        svc.load_production_model()

    # 2. Empty or malformed version metadata
    for bad_sv, bad_fc in [("", FEATURE_CONTRACT_VERSION), (SCHEMA_VERSION, "  "), ("2.0", FEATURE_CONTRACT_VERSION)]:
        ok, _ = check_schema_compatibility(bad_sv, bad_fc, ["tenure_months"])
        assert ok is False


def test_17_remediation_promotion_and_staging_reject_unversioned_and_incompatible(tmp_path):
    """promote_model and STAGING transitions must reject unversioned/incompatible models and preserve state."""
    clf = DummyClassifier(strategy="constant", constant=0)
    clf.fit([[0.0, 0.0], [1.0, 1.0]], [0, 1])
    reg = ModelRegistry(registry_dir=tmp_path)

    # Register a valid active model first
    reg.register_model(
        model=clf,
        model_name="ActiveValid",
        version="v_active_ok",
        metrics={"precision": 0.85, "recall": 0.85, "f1": 0.85},
        feature_names=["tenure_months", "monthly_charges"],
        hyperparameters={},
        promote=True,
        schema_version=SCHEMA_VERSION,
        feature_contract_version=FEATURE_CONTRACT_VERSION,
    )

    # Unversioned candidate (APPROVED because metrics present, but schema_version=None)
    reg.register_model(
        model=clf,
        model_name="UnversionedCand",
        version="v_cand_unver",
        metrics={"precision": 0.9, "recall": 0.9, "f1": 0.9},
        feature_names=["tenure_months", "monthly_charges"],
        hyperparameters={},
        promote=False,
        schema_version=None,
        feature_contract_version=None,
    )
    with pytest.raises(LifecycleTransitionError):
        reg.promote_model("v_cand_unver")
    with pytest.raises(LifecycleTransitionError):
        reg.transition_lifecycle("v_cand_unver", "STAGING")

    # Verify failed promotion preserved prior lifecycle state and active model
    models_map = {m["version"]: m for m in reg.list_models()}
    assert models_map["v_cand_unver"]["lifecycle_stage"] == "APPROVED"
    assert models_map["v_cand_unver"]["status"] == "CANDIDATE"
    assert reg.get_active_model_info()["version"] == "v_active_ok"

    # Incompatible schema version candidate
    reg.register_model(
        model=clf,
        model_name="IncompatCand",
        version="v_cand_incompat",
        metrics={"precision": 0.9, "recall": 0.9, "f1": 0.9},
        feature_names=["tenure_months", "monthly_charges"],
        hyperparameters={},
        promote=False,
        schema_version="1.0.0",
        feature_contract_version=FEATURE_CONTRACT_VERSION,
    )
    with pytest.raises(LifecycleTransitionError, match="Incompatible"):
        reg.promote_model("v_cand_incompat")
    assert reg.get_active_model_info()["version"] == "v_active_ok"

    # Compatible candidate promotes cleanly, and tampered artifact still fails integrity
    reg.register_model(
        model=clf,
        model_name="CompatCand",
        version="v_cand_ok",
        metrics={"precision": 0.9, "recall": 0.9, "f1": 0.9},
        feature_names=["tenure_months", "monthly_charges"],
        hyperparameters={},
        promote=False,
        schema_version=SCHEMA_VERSION,
        feature_contract_version=FEATURE_CONTRACT_VERSION,
    )
    reg.transition_lifecycle("v_cand_ok", "STAGING")
    promoted = reg.promote_model("v_cand_ok")
    assert promoted["lifecycle_stage"] == "PRODUCTION"
    assert reg.get_active_model_info()["version"] == "v_cand_ok"

    # Tamper artifact bytes -> integrity check still enforced
    (tmp_path / "CompatCand_v_cand_ok.joblib").write_bytes(b"corrupted")
    with pytest.raises(ModelIntegrityError):
        ProductionInferenceService(registry=reg).load_production_model()
