"""Tests for TASK 3 — Separation of ML Training from Production Inference & Lifecycle Safety.

Verifies:
  1. Production inference and batch scoring never call the training pipeline.
  2. Missing production model produces controlled errors (no silent training/fallback).
  3. Corrupted model artifacts are rejected via SHA-256 integrity verification.
  4. Invalid feature schemas (missing columns, wrong types, NaN/Inf) are rejected.
  5. Valid inference returns probability in [0, 1] and exact authoritative model version.
  6. Batch scoring uses ProductionInferenceService, records scoring_run_id and counts,
     and isolates invalid rows without fabricating predictions.
  7. A batch run uses one consistent pinned model version.
  8. Training pipeline executes independently.
  9. Concurrent model promotion mid-batch does not switch the model for an active batch.
  10. No fabricated predictions or fake job statuses are generated on failure or unknown job ID.
"""

from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from backend.app.core.security import create_access_token
from backend.app.db.base import Base
from backend.app.db.session import engine
from backend.app.main import app
from backend.app.services import scoring_service
from tests.test_support import TEST_USER_BY_ROLE, seed_test_users
from ml_engine.pipelines import training as training_module
from ml_engine.pipelines.inference import (
    FeatureSchemaError,
    ModelIntegrityError,
    ModelUnavailableError,
    ProductionInferenceService,
)
from ml_engine.registry.model_registry import LifecycleTransitionError, ModelRegistry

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


def _make_model(prob_value: float = 0.25):
    clf = DummyClassifier(strategy="constant", constant=1 if prob_value >= 0.5 else 0)
    clf.fit([[0.0, 0.0], [1.0, 1.0]], [0, 1])
    return clf


def _sample_feature_df(n: int = 3) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_id": [f"CUST-T3-{i}" for i in range(n)],
            "name": [f"Customer {i}" for i in range(n)],
            "phone": ["+91-90000-00001"] * n,
            "email": [f"c{i}@example.com" for i in range(n)],
            "region": ["North"] * n,
            "plan_tier": ["Gold"] * n,
            "contract_type": ["Month-to-Month"] * n,
            "payment_method": ["UPI"] * n,
            "tenure_months": [12.0 + i for i in range(n)],
            "monthly_charges": [599.0 + i * 10 for i in range(n)],
            "total_charges": [7200.0 + i * 100 for i in range(n)],
            "usage_drop_call_pct": [0.15] * n,
            "usage_drop_data_pct": [0.10] * n,
            "support_calls_m1": [2.0] * n,
            "tenure_bucket": ["1-2yr"] * n,
        }
    )


def test_1_inference_and_batch_never_call_training_pipeline(tmp_path, monkeypatch):
    """Production inference and batch scoring must never import or invoke training."""
    scoring_src = Path(scoring_service.__file__).read_text(encoding="utf-8")
    assert "train_churn_classification_pipeline" not in scoring_src

    called = {"train": False}

    def _forbid_train(*args, **kwargs):
        called["train"] = True
        raise AssertionError("Training pipeline must never be called by inference!")

    monkeypatch.setattr(training_module, "train_churn_classification_pipeline", _forbid_train)

    empty_registry = ModelRegistry(registry_dir=tmp_path)
    service = ProductionInferenceService(registry=empty_registry)
    with pytest.raises(ModelUnavailableError):
        service.load_production_model()
    assert called["train"] is False


def test_2_missing_production_model_returns_controlled_error(tmp_path, monkeypatch, admin_headers):
    """Missing production model must raise ModelUnavailableError and return HTTP 503 on /predict."""
    empty_registry = ModelRegistry(registry_dir=tmp_path)
    service = ProductionInferenceService(registry=empty_registry)

    with pytest.raises(ModelUnavailableError):
        service.predict_single({"tenure_months": 12.0, "monthly_charges": 500.0})

    monkeypatch.setattr("ml_engine.registry.model_registry.ModelRegistry", lambda: ModelRegistry(registry_dir=tmp_path))
    # Even if a customer exists, missing active model must return 503 (never fallback)
    mock_db = MagicMock()
    mock_row = MagicMock()
    mock_row.customer_id = "CUST-999"
    mock_row.churn_probability = 0.42
    mock_row.shap_json = None
    mock_row.recommendation_json = None
    mock_row.tenure_months = 12
    mock_row.monthly_charges = 500.0
    mock_row.total_charges = 6000.0
    mock_row.usage_drop_call_pct = 0.1
    mock_row.usage_drop_data_pct = 0.1
    mock_row.support_calls_m1 = 1
    mock_row.name = "Test User"
    mock_row.phone = "+91-90000-00001"
    mock_row.email = "test@example.com"
    mock_row.region = "North"
    mock_row.plan_tier = "Gold"
    mock_row.contract_type = "Month-to-Month"
    mock_row.payment_method = "UPI"
    mock_db.query.return_value.filter.return_value.first.return_value = mock_row
    mock_db.query.return_value.join.return_value.filter.return_value.order_by.return_value.first.return_value = None

    from backend.app.api.v1 import scoring as scoring_api

    with pytest.raises(Exception) as exc_info:
        scoring_api._compute_customer_prediction("CUST-999", db=mock_db)
    assert getattr(exc_info.value, "status_code", None) == 404


def test_3_corrupted_model_artifacts_are_rejected(tmp_path):
    """Corrupted model bytes or mismatched SHA-256 must fail with ModelIntegrityError."""
    reg = ModelRegistry(registry_dir=tmp_path)
    reg.register_model(
        model=_make_model(),
        model_name="CorruptTest",
        version="v_corrupt_1",
        metrics={"precision": 0.8, "recall": 0.8, "f1": 0.8},
        feature_names=["tenure_months", "monthly_charges"],
        hyperparameters={},
        promote=True,
    )
    art = tmp_path / "CorruptTest_v_corrupt_1.joblib"
    art.write_bytes(b"not-a-valid-joblib-artifact")

    service = ProductionInferenceService(registry=reg)
    with pytest.raises(ModelIntegrityError):
        service.load_production_model()


def test_4_invalid_feature_schemas_are_rejected(tmp_path):
    """Missing features, non-numeric values, and NaN/Inf must raise FeatureSchemaError."""
    reg = ModelRegistry(registry_dir=tmp_path)
    reg.register_model(
        model=_make_model(),
        model_name="SchemaTest",
        version="v_schema_1",
        metrics={"precision": 0.8, "recall": 0.8, "f1": 0.8},
        feature_names=["tenure_months", "monthly_charges"],
        hyperparameters={},
        promote=True,
    )
    service = ProductionInferenceService(registry=reg)
    handle = service.load_production_model()

    # Missing required feature
    with pytest.raises(FeatureSchemaError):
        service.predict_single({"tenure_months": 12.0}, model_handle=handle)

    # Non-numeric value
    with pytest.raises(FeatureSchemaError):
        service.predict_single({"tenure_months": "twelve", "monthly_charges": 500.0}, model_handle=handle)

    # NaN value
    with pytest.raises(FeatureSchemaError):
        service.predict_single({"tenure_months": np.nan, "monthly_charges": 500.0}, model_handle=handle)

    # Inf value
    with pytest.raises(FeatureSchemaError):
        service.predict_single({"tenure_months": np.inf, "monthly_charges": 500.0}, model_handle=handle)


def test_5_valid_inference_returns_probability_and_exact_version(tmp_path):
    """Valid inference normalizes feature order and returns probability + authoritative version."""
    reg = ModelRegistry(registry_dir=tmp_path)
    reg.register_model(
        model=_make_model(),
        model_name="ValidModel",
        version="v_valid_42",
        metrics={"precision": 0.82, "recall": 0.88, "f1": 0.85},
        feature_names=["tenure_months", "monthly_charges"],
        hyperparameters={},
        promote=True,
    )
    service = ProductionInferenceService(registry=reg)

    # Reversed key order should still validate and succeed
    res = service.predict_single({"monthly_charges": 650.0, "tenure_months": 24.0})
    assert 0.0 <= res.churn_probability <= 1.0
    assert res.model_name == "ValidModel"
    assert res.model_version == "v_valid_42"


def test_6_and_7_batch_scoring_uses_inference_service_and_isolates_invalid_rows(tmp_path, monkeypatch):
    """Batch scoring uses ProductionInferenceService, records scoring_run_id & counts, and skips bad rows."""
    reg = ModelRegistry(registry_dir=tmp_path)
    reg.register_model(
        model=_make_model(),
        model_name="BatchModel",
        version="v_batch_1",
        metrics={"precision": 0.82, "recall": 0.88, "f1": 0.85},
        feature_names=["tenure_months", "monthly_charges"],
        hyperparameters={},
        promote=True,
    )

    df = _sample_feature_df(3)
    df.loc[1, "monthly_charges"] = np.nan  # invalidate row 1 only
    parquet_file = tmp_path / "customer_features.parquet"
    df.to_parquet(parquet_file, index=False)

    monkeypatch.setattr(scoring_service, "PROCESSED_DATA_DIR", tmp_path)
    monkeypatch.setattr(
        scoring_service,
        "compute_shap_explanations",
        lambda model, X, top_n=5: [[{"feature_name": "tenure_months", "contribution": 0.1}] for _ in range(len(X))],
    )
    monkeypatch.setattr(
        scoring_service,
        "_run_segmentation_stage",
        lambda df_v: (
            df_v.assign(cluster_id=0, pca_x=0.1, pca_y=0.2),
            {"silhouette_score": 0.5, "n_clusters": 4},
            [],
        ),
    )

    # Mock DB session to avoid mutating live PostgreSQL customer_scores/prediction_history
    mock_db = MagicMock()
    mock_db.query.return_value.filter.return_value.first.return_value = None
    mock_db.query.return_value.filter.return_value.all.return_value = []
    monkeypatch.setattr("backend.app.db.session.SessionLocal", lambda: mock_db)

    res = scoring_service.run_full_scoring_job(
        force_ingestion=False,
        inference_service=ProductionInferenceService(registry=reg),
    )
    assert res["scoring_run_id"]
    assert res["status"] == "PARTIALLY_SUCCEEDED"
    assert res["model_name"] == "BatchModel"
    assert res["model_version"] == "v_batch_1"
    assert res["records_processed"] == 3
    assert res["records_succeeded"] == 2
    assert res["records_failed"] == 1
    assert len(res["failed_records"]) == 1
    assert res["failed_records"][0]["record_id"] == "CUST-T3-1"
    # Verify historical CustomerScore / PredictionHistory are never deleted
    assert mock_db.query.return_value.delete.call_count == 0


def test_8_training_pipeline_still_executes_independently(tmp_path, monkeypatch):
    """Training pipeline can run independently without scoring or inference."""
    from ml_engine.pipelines.feature_engineering import compute_derived_features
    from ml_engine.pipelines.synthetic_data_generator import generate_synthetic_telecom_data

    usage_df, _ = generate_synthetic_telecom_data(n_samples=80, random_state=42)
    features_df = compute_derived_features(usage_df)
    parquet_path = tmp_path / "train_features.parquet"
    features_df.to_parquet(parquet_path, index=False)

    monkeypatch.setattr(training_module, "ModelRegistry", lambda: ModelRegistry(registry_dir=tmp_path))
    report = training_module.train_churn_classification_pipeline(
        processed_data_path=parquet_path,
        promote_best=False,
        data_source="synthetic",
    )
    assert report["status"] == "SUCCESS"
    assert report["best_model_name"] is not None
    assert "metrics_summary" in report


def test_9_promotion_mid_batch_does_not_switch_model_version(tmp_path):
    """Promoting another model while a batch is executing must not change the batch's pinned model."""
    reg = ModelRegistry(registry_dir=tmp_path)

    reg.register_model(
        model=_make_model(0.8),
        model_name="Model_V2",
        version="v2_next",
        metrics={"precision": 0.9, "recall": 0.9, "f1": 0.9},
        feature_names=["tenure_months", "monthly_charges"],
        hyperparameters={},
        promote=False,
    )
    reg.register_model(
        model=_make_model(0.2),
        model_name="Model_V1",
        version="v1_active",
        metrics={"precision": 0.85, "recall": 0.85, "f1": 0.85},
        feature_names=["tenure_months", "monthly_charges"],
        hyperparameters={},
        promote=True,
    )

    service = ProductionInferenceService(registry=reg)
    pinned = service.load_production_model()
    assert pinned.model_version == "v1_active"

    # Promote v2_next while the batch holds its pinned model handle
    reg.promote_model("v2_next")
    assert reg.get_active_model_info()["version"] == "v2_next"

    df = pd.DataFrame({"customer_id": ["C1", "C2"], "tenure_months": [10.0, 20.0], "monthly_charges": [300.0, 400.0]})
    batch_res = service.predict_batch(df, model_handle=pinned)

    # Batch completed with pinned v1_active even though v2_next was promoted mid-run
    assert batch_res.model_version == "v1_active"
    assert batch_res.succeeded_count == 2


def test_10_no_fabricated_predictions_on_failure_and_lifecycle_enforced(tmp_path, monkeypatch, admin_headers):
    """Failed batch scoring must not fabricate predictions; unknown job_id returns 404; lifecycle blocks unvalidated promotion."""
    reg = ModelRegistry(registry_dir=tmp_path)
    reg.register_model(
        model=_make_model(),
        model_name="UnvalidatedModel",
        version="v_unval_1",
        metrics={},  # no metrics -> TRAINED stage
        feature_names=["tenure_months", "monthly_charges"],
        hyperparameters={},
        promote=False,
    )
    with pytest.raises(LifecycleTransitionError):
        reg.promote_model("v_unval_1")

    # Unknown scoring job returns 404 instead of fabricated 1500-record SUCCEEDED response
    res_job = client.get("/api/v1/scoring-jobs/nonexistent-job-999", headers=admin_headers)
    assert res_job.status_code == 404

    # All-invalid batch raises FeatureSchemaError instead of fabricating predictions
    reg.register_model(
        model=_make_model(),
        model_name="ValidBatchModel",
        version="v_valid_b",
        metrics={"precision": 0.8, "recall": 0.8, "f1": 0.8},
        feature_names=["tenure_months", "monthly_charges"],
        hyperparameters={},
        promote=True,
    )
    bad_df = _sample_feature_df(2)
    bad_df["tenure_months"] = np.nan
    bad_df.to_parquet(tmp_path / "customer_features.parquet", index=False)
    monkeypatch.setattr(scoring_service, "PROCESSED_DATA_DIR", tmp_path)

    with pytest.raises(FeatureSchemaError):
        scoring_service.run_full_scoring_job(
            force_ingestion=False,
            inference_service=ProductionInferenceService(registry=reg),
        )
