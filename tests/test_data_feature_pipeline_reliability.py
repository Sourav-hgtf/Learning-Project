"""Comprehensive Tests for TASK 6 — Production Data and Feature Pipeline Reliability.

Covers all 14 requirements using isolated temporary directories, SQLite DBs, and ModelRegistry instances.
"""

from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from ml_engine.pipelines import ingestion as ingestion_mod
from ml_engine.pipelines import training as training_mod
from ml_engine.pipelines.feature_engineering import compute_derived_features, get_feature_definitions
from ml_engine.pipelines.inference import (
    FeatureSchemaError,
    PreprocessingCompatibilityError,
    ProductionInferenceService,
)
from ml_engine.pipelines.preprocessing import (
    FittedPreprocessorBundle,
    build_preprocessor,
    get_expected_model_features,
    validate_predictive_feature_columns,
)
from ml_engine.registry.model_registry import ModelRegistry
from ml_engine.schema import (
    FEATURE_CONTRACT_VERSION,
    PREPROCESSING_VERSION,
    SCHEMA_VERSION,
    DataValidationError,
    check_preprocessing_compatibility,
)


def _make_raw_df(n: int = 40, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    plans = ["Basic", "Standard", "Pro", "Enterprise"]
    contracts = ["Month-to-Month", "One Year", "Two Year"]
    payments = ["Credit Card", "Bank Transfer", "UPI", "Auto-Pay"]
    regions = ["North", "South", "East", "West"]
    for i in range(n):
        tenure = int(rng.integers(1, 72))
        mc = float(np.round(rng.uniform(20.0, 150.0), 2))
        churn = 1 if (i % 3 == 0) else 0
        rows.append(
            {
                "customer_id": f"TEST-{1000 + i}",
                "region": regions[i % len(regions)],
                "plan_tier": plans[i % len(plans)],
                "contract_type": contracts[i % len(contracts)],
                "payment_method": payments[i % len(payments)],
                "tenure_months": tenure,
                "monthly_charges": mc,
                "total_charges": round(mc * tenure, 2),
                "call_minutes_m1": float(np.round(rng.uniform(50.0, 600.0), 1)),
                "call_minutes_m2": float(np.round(rng.uniform(50.0, 600.0), 1)),
                "call_minutes_m3": float(np.round(rng.uniform(50.0, 600.0), 1)),
                "data_gb_m1": float(np.round(rng.uniform(1.0, 40.0), 2)),
                "data_gb_m2": float(np.round(rng.uniform(1.0, 40.0), 2)),
                "data_gb_m3": float(np.round(rng.uniform(1.0, 40.0), 2)),
                "recharge_count_m1": int(rng.integers(1, 5)),
                "recharge_count_m2": int(rng.integers(1, 5)),
                "recharge_count_m3": int(rng.integers(1, 5)),
                "support_calls_m1": int(rng.integers(0, 6)),
                "support_calls_m2": int(rng.integers(0, 6)),
                "support_calls_m3": int(rng.integers(0, 6)),
                "churn": churn,
            }
        )
    return pd.DataFrame(rows)


def _make_processed_df(n: int = 40, seed: int = 42) -> pd.DataFrame:
    return compute_derived_features(_make_raw_df(n=n, seed=seed))


def test_1_2_3_4_training_and_inference_share_preprocessing_no_leakage_smote_train_only(tmp_path, monkeypatch):
    """Training fits preprocessor + SMOTE only on X_train; inference reuses the exact fitted artifact."""
    df = _make_processed_df(n=60, seed=7)
    parquet_path = tmp_path / "train_features.parquet"
    df.to_parquet(parquet_path, index=False)

    reg_dir = tmp_path / "registry"
    monkeypatch.setattr(training_mod, "ModelRegistry", lambda: ModelRegistry(registry_dir=reg_dir))

    report = training_mod.train_churn_classification_pipeline(
        processed_data_path=parquet_path,
        promote_best=True,
        data_source="synthetic_unit",
        dataset_id="unit:test_ds",
        dataset_version="1.0.0",
    )
    assert report["status"] == "SUCCESS"
    version = report["promoted_version"]

    reg = ModelRegistry(registry_dir=reg_dir)
    model, m_info = reg.get_model(version=version)
    bundle, _ = reg.get_preprocessor(version=version)
    assert isinstance(bundle, FittedPreprocessorBundle)

    # Verify scaler was fitted ONLY on X_train (80% split = 48 rows), NOT all 60 rows
    scaler = bundle.preprocessor.named_transformers_["num"]
    assert scaler.n_samples_seen_ == 48
    assert model.named_steps["preprocessor"].named_transformers_["num"].n_samples_seen_ == 48

    # Inference uses the exact persisted bundle without refitting
    service = ProductionInferenceService(registry=reg)
    handle = service.load_production_model()
    assert handle.model_version == version
    assert isinstance(handle.preprocessor, FittedPreprocessorBundle)

    sample = df[list(handle.feature_names)].iloc[[0]].to_dict(orient="records")[0]
    res = service.predict_single(sample, model_handle=handle)
    assert 0.0 <= res.churn_probability <= 1.0
    assert res.model_version == version
    assert scaler.n_samples_seen_ == 48  # Unchanged after inference


def test_5_feature_ordering_and_contract_validation(tmp_path):
    """Out-of-order columns are rejected when strict_column_order=True; missing features fail closed."""
    df = _make_processed_df(n=30)
    features = get_expected_model_features()
    prep = build_preprocessor(features)
    prep.fit(df[features])

    bundle = FittedPreprocessorBundle(
        preprocessor=prep,
        feature_names=tuple(features),
        preprocessing_version=PREPROCESSING_VERSION,
        schema_version=SCHEMA_VERSION,
        feature_contract_version=FEATURE_CONTRACT_VERSION,
    )

    reordered_cols = list(reversed(features))
    with pytest.raises(DataValidationError, match="order"):
        bundle.transform(df[reordered_cols].iloc[[0]], strict_column_order=True)

    # Standalone classifier with ProductionInferenceService strict_column_order=True
    reg_dir = tmp_path / "reg"
    reg = ModelRegistry(registry_dir=reg_dir)
    clf = LogisticRegression(max_iter=200)
    X_t = prep.transform(df[features])
    clf.fit(X_t, df["churn"].values)
    reg.register_model(
        model=clf,
        model_name="StandaloneLR",
        version="v_order_1",
        metrics={"roc_auc": 0.85},
        feature_names=features,
        hyperparameters={},
        promote=True,
        preprocessor=bundle,
        preprocessing_version=PREPROCESSING_VERSION,
    )
    service = ProductionInferenceService(registry=reg)
    with pytest.raises(FeatureSchemaError, match="order"):
        service.predict_single(df[reordered_cols].iloc[[0]], strict_column_order=True)

    # Valid order succeeds
    ok = service.predict_single(df[features].iloc[[0]], strict_column_order=True)
    assert 0.0 <= ok.churn_probability <= 1.0


def test_6_missing_extra_invalid_and_non_finite_values_rejected():
    """Feature engineering and preprocessing reject missing, extra, invalid, and NaN/Inf inputs."""
    df = _make_raw_df(n=5)

    # Missing required raw column
    with pytest.raises(DataValidationError, match="missing required raw columns"):
        compute_derived_features(df.drop(columns=["call_minutes_m3"]))

    # Non-finite input
    df_inf = df.copy()
    df_inf.loc[0, "data_gb_m1"] = np.inf
    with pytest.raises(DataValidationError, match="non-finite"):
        compute_derived_features(df_inf)

    # Extra column rejected under strict_unexpected_columns=True
    df_proc = compute_derived_features(df)
    features = get_expected_model_features()
    prep = build_preprocessor(features)
    prep.fit(df_proc[features])
    bundle = FittedPreprocessorBundle(preprocessor=prep, feature_names=tuple(features))
    df_extra = df_proc[features].copy()
    df_extra["unexpected_col"] = 1.0
    with pytest.raises(DataValidationError, match="Unexpected columns"):
        bundle.transform(df_extra, strict_unexpected_columns=True)

    # Feature definitions document formulas and units
    defs = get_feature_definitions()
    assert "usage_drop_call_pct" in defs and "unit" in defs["usage_drop_call_pct"]


def test_7_8_13_preprocessing_artifact_persistence_reload_and_incompatible_rejection(tmp_path):
    """Persisted preprocessing artifacts reload cleanly; incompatible versions/checksums fail closed."""
    df = _make_processed_df(n=30)
    features = get_expected_model_features()
    prep = build_preprocessor(features)
    prep.fit(df[features])
    bundle = FittedPreprocessorBundle(preprocessor=prep, feature_names=tuple(features))

    saved_path = bundle.save(tmp_path / "prep.joblib")
    reloaded = FittedPreprocessorBundle.load(saved_path)
    assert np.allclose(bundle.transform(df[features]), reloaded.transform(df[features]))

    # Check compatibility function
    assert check_preprocessing_compatibility(PREPROCESSING_VERSION)[0] is True
    assert check_preprocessing_compatibility(None)[0] is False
    assert check_preprocessing_compatibility("99.0.0")[0] is False

    # Incompatible preprocessing version in registry must be rejected at load_production_model()
    reg = ModelRegistry(registry_dir=tmp_path / "reg_incompat")
    clf = LogisticRegression(max_iter=200)
    clf.fit(prep.transform(df[features]), df["churn"].values)
    bad_bundle = FittedPreprocessorBundle(
        preprocessor=prep,
        feature_names=tuple(features),
        preprocessing_version="99.0.0",
    )
    reg.register_model(
        model=clf,
        model_name="BadPrepModel",
        version="v_bad_prep",
        metrics={"roc_auc": 0.8},
        feature_names=features,
        hyperparameters={},
        promote=True,
        preprocessor=bad_bundle,
        preprocessing_version="99.0.0",
    )
    service = ProductionInferenceService(registry=reg)
    with pytest.raises(PreprocessingCompatibilityError):
        service.load_production_model()

    # Failed preprocessing in predict_single never fabricates a prediction
    reg_ok = ModelRegistry(registry_dir=tmp_path / "reg_ok")
    reg_ok.register_model(
        model=clf,
        model_name="OkPrepModel",
        version="v_ok_prep",
        metrics={"roc_auc": 0.8},
        feature_names=features,
        hyperparameters={},
        promote=True,
        preprocessor=bundle,
        preprocessing_version=PREPROCESSING_VERSION,
    )
    service_ok = ProductionInferenceService(registry=reg_ok)
    bad_row = df[features].iloc[[0]].to_dict(orient="records")[0]
    bad_row["monthly_charges"] = float("nan")
    with pytest.raises(FeatureSchemaError):
        service_ok.predict_single(bad_row)


def test_9_10_11_ingestion_checksum_idempotency_and_failure_isolation(tmp_path, monkeypatch):
    """Ingestion records checksum/metadata, deduplicates retries, and preserves valid DB rows on failure."""
    monkeypatch.setattr(ingestion_mod, "PROCESSED_DATA_DIR", tmp_path / "processed")
    db_file = tmp_path / "ingest.db"

    df_raw = _make_raw_df(n=10, seed=11)
    # Inject a duplicate customer_id and 1 invalid row (negative tenure)
    df_with_dup = pd.concat([df_raw, df_raw.iloc[[0]]], ignore_index=True)
    df_with_dup.loc[df_with_dup.index[-1], "customer_id"] = "TEST-1000"
    df_bad_row = df_with_dup.copy()
    df_bad_row.loc[1, "tenure_months"] = -5

    csv_path = tmp_path / "raw_usage.csv"
    df_bad_row.to_csv(csv_path, index=False)

    summary1 = ingestion_mod.run_batch_ingestion(
        raw_usage_path=csv_path,
        db_path=db_file,
        source="synthetic",
        dataset_id="unit:raw_usage",
    )
    assert summary1["status"] == "PARTIAL_SUCCESS"
    assert summary1["ingestion_run_id"].startswith("ing-")
    assert summary1["dataset_id"] == "unit:raw_usage"
    assert len(summary1["source_checksum"]) == 64
    assert summary1["rows_received"] == 11
    assert summary1["invalid_records"] == 1
    assert summary1["duplicate_records"] == 1
    assert summary1["rows_ingested"] == 9
    assert summary1["schema_version"] == SCHEMA_VERSION
    assert summary1["feature_contract_version"] == FEATURE_CONTRACT_VERSION
    assert summary1["preprocessing_version"] == PREPROCESSING_VERSION

    # Retry same file -> idempotent count in SQLite (no duplicate rows)
    ingestion_mod.run_batch_ingestion(
        raw_usage_path=csv_path,
        db_path=db_file,
        source="synthetic",
        dataset_id="unit:raw_usage",
    )
    conn = sqlite3.connect(db_file)
    try:
        count_after_retry = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
    finally:
        conn.close()
    assert count_after_retry == 9

    # Failed ingestion (all rows invalid) must NOT destroy the 9 valid rows already in SQLite
    df_all_bad = df_raw.iloc[:3].copy()
    df_all_bad["tenure_months"] = -10
    bad_csv = tmp_path / "all_bad.csv"
    df_all_bad.to_csv(bad_csv, index=False)

    with pytest.raises(DataValidationError):
        ingestion_mod.run_batch_ingestion(
            raw_usage_path=bad_csv,
            db_path=db_file,
            source="synthetic",
            dataset_id="unit:bad_usage",
        )

    conn = sqlite3.connect(db_file)
    try:
        count_after_failure = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
    finally:
        conn.close()
    assert count_after_failure == 9


def test_12_14_identifiers_excluded_and_registry_records_full_provenance(tmp_path, monkeypatch):
    """Customer identifiers are excluded from predictive features; registry stores full pipeline provenance."""
    with pytest.raises(DataValidationError, match="prohibited"):
        validate_predictive_feature_columns(["customer_id", "tenure_months"])
    with pytest.raises(DataValidationError, match="prohibited"):
        validate_predictive_feature_columns(["email", "tenure_months"])

    df = _make_processed_df(n=50, seed=99)
    parquet_path = tmp_path / "prov_features.parquet"
    df.to_parquet(parquet_path, index=False)

    reg_dir = tmp_path / "prov_registry"
    monkeypatch.setattr(training_mod, "ModelRegistry", lambda: ModelRegistry(registry_dir=reg_dir))

    report = training_mod.train_churn_classification_pipeline(
        processed_data_path=parquet_path,
        promote_best=True,
        data_source="synthetic_prov",
        dataset_id="prov:dataset",
        dataset_version="2026.12",
    )

    reg = ModelRegistry(registry_dir=reg_dir)
    info = reg.get_active_model_info()
    assert info["version"] == report["promoted_version"]
    assert "customer_id" not in info["feature_names"]
    assert info["dataset_id"] == "prov:dataset"
    assert info["dataset_version"] == "2026.12"
    assert len(info["dataset_checksum"]) == 64
    assert info["schema_version"] == SCHEMA_VERSION
    assert info["feature_contract_version"] == FEATURE_CONTRACT_VERSION
    assert info["preprocessing_version"] == PREPROCESSING_VERSION
    assert info["preprocessor_path"] is not None
    assert len(info["preprocessor_sha256"]) == 64
    assert info["training_timestamp"]
    assert isinstance(info["dependency_versions"], dict) and "scikit_learn" in info["dependency_versions"]
    assert reg.verify_integrity(info["version"]) is True
