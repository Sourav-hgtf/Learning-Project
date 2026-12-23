"""Tests for Task 8.9 — Final Production Promotion Safety Corrections."""

import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ml_engine.pipelines.inference import PreprocessingCompatibilityError, ProductionInferenceService
from ml_engine.pipelines.preprocessing import FittedPreprocessorBundle
from ml_engine.registry.model_registry import (
    LifecycleTransitionError,
    ModelRegistry,
    RegistryCorruptedError,
)
from ml_engine.schema import FEATURE_CONTRACT_VERSION, PREPROCESSING_VERSION, SCHEMA_VERSION

STAGING_PRIMARY = "v1797987825"
STAGING_ROLLBACK = "v1797987826"
LEGACY_VERSION = "v1788203728"


def _fit_standalone_lr() -> tuple[LogisticRegression, FittedPreprocessorBundle]:
    X = np.array([[10.0, 50.0], [20.0, 70.0], [5.0, 90.0], [30.0, 40.0]])
    y = np.array([0, 0, 1, 1])
    prep = ColumnTransformer([("num", StandardScaler(), [0, 1])])
    X_t = prep.fit_transform(X)
    clf = LogisticRegression(random_state=42).fit(X_t, y)
    bundle = FittedPreprocessorBundle(
        preprocessor=prep,
        feature_names=("tenure_months", "monthly_charges"),
        preprocessing_version=PREPROCESSING_VERSION,
        schema_version=SCHEMA_VERSION,
        feature_contract_version=FEATURE_CONTRACT_VERSION,
    )
    return clf, bundle


def _fit_embedded_pipeline() -> ImbPipeline:
    X = np.array([[10.0, 50.0], [20.0, 70.0], [5.0, 90.0], [30.0, 40.0]])
    y = np.array([0, 0, 1, 1])
    pipe = ImbPipeline([
        ("preprocessor", ColumnTransformer([("num", StandardScaler(), [0, 1])])),
        ("classifier", LogisticRegression(random_state=42)),
    ])
    pipe.fit(X, y)
    return pipe


# ── 1. Eliminate register_model(..., promote=True) Bypass ─────────────────────

def test_register_model_with_promote_rejects_invalid_candidates_and_preserves_registry(tmp_path):
    reg = ModelRegistry(registry_dir=tmp_path)
    pipe = _fit_embedded_pipeline()

    # Establish valid active production baseline
    reg.register_model(
        model=pipe,
        model_name="ValidBase",
        version="v_base",
        metrics={"precision": 0.8, "recall": 0.8, "f1": 0.8},
        feature_names=["tenure_months", "monthly_charges"],
        hyperparameters={},
        promote=True,
        schema_version=SCHEMA_VERSION,
        feature_contract_version=FEATURE_CONTRACT_VERSION,
        preprocessing_version=PREPROCESSING_VERSION,
    )
    baseline_bytes = reg.metadata_file.read_bytes()

    # Missing metrics -> rejected, registry untouched
    with pytest.raises(LifecycleTransitionError):
        reg.register_model(
            model=pipe,
            model_name="NoMetrics",
            version="v_no_metrics",
            metrics={},
            feature_names=["tenure_months", "monthly_charges"],
            hyperparameters={},
            promote=True,
            schema_version=SCHEMA_VERSION,
            feature_contract_version=FEATURE_CONTRACT_VERSION,
            preprocessing_version=PREPROCESSING_VERSION,
        )
    assert reg.metadata_file.read_bytes() == baseline_bytes
    assert reg._load_metadata()["promoted_version"] == "v_base"

    # Unversioned schema -> rejected, registry untouched
    with pytest.raises(LifecycleTransitionError):
        reg.register_model(
            model=pipe,
            model_name="NoSchema",
            version="v_no_schema",
            metrics={"f1": 0.8},
            feature_names=["tenure_months", "monthly_charges"],
            hyperparameters={},
            promote=True,
            schema_version=None,
            feature_contract_version=None,
            preprocessing_version=PREPROCESSING_VERSION,
        )
    assert reg.metadata_file.read_bytes() == baseline_bytes

    # Standalone classifier without preprocessor -> rejected, registry untouched
    clf, _ = _fit_standalone_lr()
    with pytest.raises(LifecycleTransitionError):
        reg.register_model(
            model=clf,
            model_name="StandaloneNoPrep",
            version="v_standalone_noprep",
            metrics={"f1": 0.8},
            feature_names=["tenure_months", "monthly_charges"],
            hyperparameters={},
            promote=True,
            schema_version=SCHEMA_VERSION,
            feature_contract_version=FEATURE_CONTRACT_VERSION,
            preprocessing_version=PREPROCESSING_VERSION,
            preprocessor=None,
        )
    assert reg.metadata_file.read_bytes() == baseline_bytes
    assert reg._load_metadata()["promoted_version"] == "v_base"


# ── 2. Preprocessor Integrity Enforcement (Standalone vs Embedded Pipeline) ──

def test_standalone_classifier_requires_valid_preprocessor_across_all_lifecycle_and_inference_paths(tmp_path):
    reg = ModelRegistry(registry_dir=tmp_path)
    pipe = _fit_embedded_pipeline()
    reg.register_model(
        model=pipe,
        model_name="BaselinePipe",
        version="v_pipe_active",
        metrics={"f1": 0.85},
        feature_names=["tenure_months", "monthly_charges"],
        hyperparameters={},
        promote=True,
        schema_version=SCHEMA_VERSION,
        feature_contract_version=FEATURE_CONTRACT_VERSION,
        preprocessing_version=PREPROCESSING_VERSION,
    )

    clf, bundle = _fit_standalone_lr()

    # A. Standalone classifier registered without preprocessor -> rejected on promote, transition, rollback, inference
    reg.register_model(
        model=clf,
        model_name="StandaloneBad",
        version="v_standalone_bad",
        metrics={"f1": 0.85},
        feature_names=["tenure_months", "monthly_charges"],
        hyperparameters={},
        promote=False,
        schema_version=SCHEMA_VERSION,
        feature_contract_version=FEATURE_CONTRACT_VERSION,
        preprocessing_version=PREPROCESSING_VERSION,
        preprocessor=None,
    )
    assert reg.verify_integrity("v_standalone_bad") is False
    with pytest.raises(RegistryCorruptedError):
        reg.promote_model("v_standalone_bad")
    with pytest.raises(LifecycleTransitionError):
        reg.transition_lifecycle("v_standalone_bad", "PRODUCTION")
    with pytest.raises(RegistryCorruptedError):
        reg.rollback_model("v_standalone_bad")
    assert reg._load_metadata()["promoted_version"] == "v_pipe_active"

    # Force metadata to PRODUCTION to verify inference also rejects standalone model without preprocessor
    m = reg._load_metadata()
    m["models"]["v_standalone_bad"]["lifecycle_stage"] = "PRODUCTION"
    m["models"]["v_standalone_bad"]["status"] = "PROMOTED"
    m["promoted_version"] = "v_standalone_bad"
    reg._save_metadata(m)
    with pytest.raises((PreprocessingCompatibilityError, Exception)):
        ProductionInferenceService(registry=reg).load_production_model()
    # Restore baseline pointer
    m["promoted_version"] = "v_pipe_active"
    reg._save_metadata(m)

    # D. Valid standalone classifier + FittedPreprocessorBundle -> ACCEPTED
    reg.register_model(
        model=clf,
        model_name="StandaloneGood",
        version="v_standalone_good",
        metrics={"f1": 0.88},
        feature_names=["tenure_months", "monthly_charges"],
        hyperparameters={},
        promote=True,
        schema_version=SCHEMA_VERSION,
        feature_contract_version=FEATURE_CONTRACT_VERSION,
        preprocessing_version=PREPROCESSING_VERSION,
        preprocessor=bundle,
    )
    assert reg._load_metadata()["promoted_version"] == "v_standalone_good"
    handle = ProductionInferenceService(registry=reg).load_production_model()
    assert handle.model_version == "v_standalone_good"
    assert isinstance(handle.preprocessor, FittedPreprocessorBundle)

    # B & C. Missing or mismatched preprocessor file -> REJECTED and leaves active pointer unchanged
    reg.rollback_model("v_pipe_active")
    prep_path = Path(reg._load_metadata()["models"]["v_standalone_good"]["preprocessor_path"])
    orig_prep = prep_path.read_bytes()

    # C. Tampered preprocessor checksum
    prep_path.write_bytes(orig_prep + b"corrupt")
    with pytest.raises(RegistryCorruptedError):
        reg.rollback_model("v_standalone_good")
    assert reg._load_metadata()["promoted_version"] == "v_pipe_active"

    # B. Missing preprocessor file
    prep_path.unlink()
    with pytest.raises(FileNotFoundError):
        reg.rollback_model("v_standalone_good")
    assert reg._load_metadata()["promoted_version"] == "v_pipe_active"


def test_embedded_imbpipeline_without_separate_preprocessor_metadata_accepted(tmp_path):
    reg = ModelRegistry(registry_dir=tmp_path)
    pipe = _fit_embedded_pipeline()
    reg.register_model(
        model=pipe,
        model_name="EmbeddedPipe",
        version="v_embedded",
        metrics={"f1": 0.86},
        feature_names=["tenure_months", "monthly_charges"],
        hyperparameters={},
        promote=True,
        schema_version=SCHEMA_VERSION,
        feature_contract_version=FEATURE_CONTRACT_VERSION,
        preprocessing_version=PREPROCESSING_VERSION,
        preprocessor=None,
    )
    assert reg.verify_integrity("v_embedded") is True
    assert reg._load_metadata()["promoted_version"] == "v_embedded"
    handle = ProductionInferenceService(registry=reg).load_production_model()
    assert handle.model_version == "v_embedded"


def test_existing_staging_candidates_and_live_pointer_preserved():
    reg = ModelRegistry()
    meta = reg._load_metadata()
    assert meta.get("promoted_version") == LEGACY_VERSION
    assert reg.verify_integrity(STAGING_PRIMARY) is True
    assert reg.verify_integrity(STAGING_ROLLBACK) is True


# ── 3. Dataset Registry Isolation Verification ────────────────────────────────

def test_production_dataset_registry_contains_no_pytest_temp_paths():
    ds_text = Path("data/raw/dataset_registry.json").read_text(encoding="utf-8")
    assert "pytest-" not in ds_text
    assert "test_9_10_11_ingestion_checksu0" not in ds_text
    assert "test_16_safe_partial_ingestion0" not in ds_text


def test_dummy_classifier_cannot_bypass_preprocessor_in_production_mode(tmp_path, monkeypatch):
    monkeypatch.setattr("ml_engine.registry.model_registry.settings", SimpleNamespace(is_production=True))
    reg = ModelRegistry(registry_dir=tmp_path)
    dummy = DummyClassifier(strategy="most_frequent").fit([[0.0, 0.0], [1.0, 1.0]], [0, 1])

    with pytest.raises(LifecycleTransitionError):
        reg.register_model(
            model=dummy,
            model_name="DummyProdBypass",
            version="v_dummy_prod",
            metrics={"f1": 0.7},
            feature_names=["tenure_months", "monthly_charges"],
            hyperparameters={},
            promote=True,
            schema_version=SCHEMA_VERSION,
            feature_contract_version=FEATURE_CONTRACT_VERSION,
            preprocessing_version=PREPROCESSING_VERSION,
            preprocessor=None,
        )

    reg.register_model(
        model=dummy,
        model_name="DummyProdBypass",
        version="v_dummy_prod",
        metrics={"f1": 0.7},
        feature_names=["tenure_months", "monthly_charges"],
        hyperparameters={},
        promote=False,
        schema_version=SCHEMA_VERSION,
        feature_contract_version=FEATURE_CONTRACT_VERSION,
        preprocessing_version=PREPROCESSING_VERSION,
        preprocessor=None,
    )
    assert reg.verify_integrity("v_dummy_prod") is False
    with pytest.raises(RegistryCorruptedError):
        reg.promote_model("v_dummy_prod")
    with pytest.raises(LifecycleTransitionError):
        reg.transition_lifecycle("v_dummy_prod", "PRODUCTION")
    with pytest.raises(RegistryCorruptedError):
        reg.rollback_model("v_dummy_prod")

    m = reg._load_metadata()
    m["models"]["v_dummy_prod"]["lifecycle_stage"] = "PRODUCTION"
    m["models"]["v_dummy_prod"]["status"] = "PROMOTED"
    m["promoted_version"] = "v_dummy_prod"
    reg._save_metadata(m)
    with pytest.raises((PreprocessingCompatibilityError, Exception)):
        ProductionInferenceService(registry=reg).load_production_model()


def test_multistep_pipeline_without_genuine_preprocessor_rejected(tmp_path):
    reg = ModelRegistry(registry_dir=tmp_path)
    X = np.array([[10.0, 50.0], [20.0, 70.0], [5.0, 90.0], [30.0, 40.0], [15.0, 60.0], [25.0, 80.0]])
    y = np.array([0, 0, 1, 1, 0, 1])

    passthrough_pipe = ImbPipeline([
        ("preprocessor", "passthrough"),
        ("classifier", LogisticRegression(random_state=42)),
    ])
    passthrough_pipe.fit(X, y)

    no_prep_pipe = ImbPipeline([
        ("smote", SMOTE(k_neighbors=1, random_state=42)),
        ("classifier", LogisticRegression(random_state=42)),
    ])
    no_prep_pipe.fit(X, y)

    for bad_ver, bad_pipe in (("v_passthrough", passthrough_pipe), ("v_no_prep_step", no_prep_pipe)):
        with pytest.raises(LifecycleTransitionError):
            reg.register_model(
                model=bad_pipe,
                model_name="FakePipeline",
                version=bad_ver,
                metrics={"f1": 0.8},
                feature_names=["tenure_months", "monthly_charges"],
                hyperparameters={},
                promote=True,
                schema_version=SCHEMA_VERSION,
                feature_contract_version=FEATURE_CONTRACT_VERSION,
                preprocessing_version=PREPROCESSING_VERSION,
                preprocessor=None,
            )
