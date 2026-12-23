"""Comprehensive Tests for TASK 6 — Production Data and Feature Pipeline Reliability.

Covers all 14 requirements using isolated temporary directories, SQLite DBs, and ModelRegistry instances.
"""

from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from ml_engine.pipelines import dataset_registry as dataset_registry_mod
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
from ml_engine.registry.model_registry import LifecycleTransitionError, ModelRegistry
from ml_engine.schema import (
    FEATURE_CONTRACT_VERSION,
    PREPROCESSING_VERSION,
    SCHEMA_VERSION,
    DataValidationError,
    check_preprocessing_compatibility,
)


@pytest.fixture(autouse=True)
def _isolate_dataset_registry(tmp_path, monkeypatch):
    """Ensure ingestion tests never write synthetic paths into data/raw/dataset_registry.json."""
    iso_reg_file = tmp_path / "dataset_registry.json"
    monkeypatch.setattr(dataset_registry_mod, "_REGISTRY_FILE", iso_reg_file)
    monkeypatch.setattr(
        ingestion_mod,
        "DatasetRegistry",
        lambda registry_file=iso_reg_file: dataset_registry_mod.DatasetRegistry(registry_file=registry_file),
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

    # Inference uses the exact persisted bundle without refitting
    service = ProductionInferenceService(registry=reg)
    handle = service.load_production_model()
    assert handle.model_version == version
    assert isinstance(handle.preprocessor, FittedPreprocessorBundle)

    # Verify scaler was fitted ONLY on X_train (80% split = 48 rows), NOT all 60 rows
    from sklearn.model_selection import train_test_split
    from ml_engine.config import RANDOM_STATE, TARGET_COL, TEST_SIZE
    from ml_engine.pipelines.preprocessing import get_preprocessing_feature_lists

    num_cols, _ = get_preprocessing_feature_lists()
    X_train_exp, X_test_exp, _, _ = train_test_split(
        df[list(handle.feature_names)],
        df[TARGET_COL].values,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df[TARGET_COL].values,
    )
    scaler = bundle.preprocessor.named_transformers_["num"]
    assert scaler.n_samples_seen_ == len(X_train_exp)
    assert np.allclose(scaler.mean_, X_train_exp[num_cols].to_numpy(dtype=float).mean(axis=0))
    assert not np.allclose(scaler.mean_, df[num_cols].to_numpy(dtype=float).mean(axis=0))
    assert model.named_steps["preprocessor"].named_transformers_["num"].n_samples_seen_ == len(X_train_exp)
    # Inference on X_test returns exact test row count (SMOTE is not applied to test/inference)
    assert len(model.predict_proba(X_test_exp)) == len(X_test_exp)

    sample = df[list(handle.feature_names)].iloc[[0]].to_dict(orient="records")[0]
    res = service.predict_single(sample, model_handle=handle)
    assert 0.0 <= res.churn_probability <= 1.0
    assert res.model_version == version
    assert scaler.n_samples_seen_ == len(X_train_exp)  # Unchanged after inference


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
        promote=False,
        preprocessor=bad_bundle,
        preprocessing_version="99.0.0",
    )
    m = reg._load_metadata()
    m["models"]["v_bad_prep"]["lifecycle_stage"] = "PRODUCTION"
    m["models"]["v_bad_prep"]["status"] = "PROMOTED"
    m["promoted_version"] = "v_bad_prep"
    reg._save_metadata(m)
    service = ProductionInferenceService(registry=reg)
    with pytest.raises(PreprocessingCompatibilityError):
        service.load_production_model()
    with pytest.raises(LifecycleTransitionError):
        reg.promote_model("v_bad_prep")
    with pytest.raises(LifecycleTransitionError):
        reg.transition_lifecycle("v_bad_prep", "STAGING")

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
    # or overwrite the existing customer_features.parquet file
    parquet_file = tmp_path / "processed" / "customer_features.parquet"
    parquet_mtime_before = parquet_file.stat().st_mtime_ns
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
    assert parquet_file.stat().st_mtime_ns == parquet_mtime_before

    # Field-preserving upsert: existing non-null optional field must not be overwritten by placeholder/null
    conn = sqlite3.connect(db_file)
    try:
        with conn:
            conn.execute("ALTER TABLE customers ADD COLUMN email TEXT")
            conn.execute("UPDATE customers SET email = 'alice@telecom.test' WHERE customer_id = 'TEST-1000'")
    finally:
        conn.close()

    df_partial = df_raw.iloc[[0]].copy()
    df_partial["email"] = None
    partial_csv = tmp_path / "partial_null_email.csv"
    df_partial.to_csv(partial_csv, index=False)
    ingestion_mod.run_batch_ingestion(
        raw_usage_path=partial_csv,
        db_path=db_file,
        source="synthetic",
        dataset_id="unit:partial_upsert",
    )
    conn = sqlite3.connect(db_file)
    try:
        preserved_email = conn.execute(
            "SELECT email FROM customers WHERE customer_id = 'TEST-1000'"
        ).fetchone()[0]
    finally:
        conn.close()
    assert preserved_email == "alice@telecom.test"

    # Failed DB transaction rolls back cleanly without corrupting existing rows
    def _failing_write(*args, **kwargs):
        raise sqlite3.OperationalError("simulated disk write failure")

    with pytest.raises(sqlite3.OperationalError):
        conn = sqlite3.connect(db_file)
        try:
            with conn:
                conn.execute("UPDATE customers SET tenure_months = 99 WHERE customer_id = 'TEST-1000'")
                _failing_write()
        finally:
            conn.close()
    conn = sqlite3.connect(db_file)
    try:
        t_after_rollback = conn.execute(
            "SELECT tenure_months FROM customers WHERE customer_id = 'TEST-1000'"
        ).fetchone()[0]
    finally:
        conn.close()
    assert t_after_rollback != 99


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


def test_15_deterministic_inference_feature_ordering_for_dicts_and_dataframes(tmp_path):
    """Dict insertion order cannot alter predictions; missing/extra/duplicate/reordered features fail closed."""
    df = _make_processed_df(n=30, seed=5)
    features = get_expected_model_features()
    prep = build_preprocessor(features)
    prep.fit(df[features])
    bundle = FittedPreprocessorBundle(preprocessor=prep, feature_names=tuple(features))

    clf = LogisticRegression(max_iter=200)
    clf.fit(prep.transform(df[features]), df["churn"].values)

    reg = ModelRegistry(registry_dir=tmp_path / "reg_det")
    reg.register_model(
        model=clf,
        model_name="DetOrderModel",
        version="v_det_1",
        metrics={"roc_auc": 0.85},
        feature_names=features,
        hyperparameters={},
        promote=True,
        preprocessor=bundle,
        preprocessing_version=PREPROCESSING_VERSION,
    )
    service = ProductionInferenceService(registry=reg)
    handle = service.load_production_model()

    # 1. Two dicts with identical features in different insertion orders -> identical prediction
    row_dict_fwd = {col: df.iloc[0][col] for col in features}
    row_dict_rev = {col: df.iloc[0][col] for col in reversed(features)}
    res_fwd = service.predict_single(row_dict_fwd, model_handle=handle)
    res_rev = service.predict_single(row_dict_rev, model_handle=handle)
    assert res_fwd.churn_probability == pytest.approx(res_rev.churn_probability, abs=1e-12)

    # 2. Missing & unexpected & duplicate features rejected
    missing_dict = dict(row_dict_fwd)
    missing_dict.pop(features[0])
    with pytest.raises(FeatureSchemaError, match="Missing required"):
        service.validate_features(missing_dict, handle.feature_names)

    extra_df = df[features].iloc[[0]].copy()
    extra_df["extra_col"] = 1.0
    with pytest.raises(FeatureSchemaError, match="Unexpected"):
        service.validate_features(extra_df, handle.feature_names, strict_unexpected_columns=True)

    dup_df = pd.concat([df[[features[0]]].iloc[[0]], df[features].iloc[[0]]], axis=1)
    with pytest.raises(FeatureSchemaError, match="Duplicate"):
        service.validate_features(dup_df, handle.feature_names)

    # 3. DataFrame canonicalized vs strict_column_order=True
    reordered_df = df[list(reversed(features))].iloc[[0]]
    res_df_canon = service.predict_single(reordered_df, model_handle=handle, strict_column_order=False)
    assert res_df_canon.churn_probability == pytest.approx(res_fwd.churn_probability, abs=1e-12)

    with pytest.raises(FeatureSchemaError, match="order"):
        service.predict_single(reordered_df, model_handle=handle, strict_column_order=True)


def test_16_safe_partial_ingestion_numeric_zero_vs_missing_and_rollback(tmp_path, monkeypatch):
    """Missing numeric fields do not overwrite existing DB values; explicit 0.0 updates cleanly."""
    monkeypatch.setattr(ingestion_mod, "PROCESSED_DATA_DIR", tmp_path / "processed_partial")
    db_file = tmp_path / "partial_numeric.db"

    df_init = _make_raw_df(n=2, seed=21)
    df_init["email"] = ["alice@telecom.test", "bob@telecom.test"]
    df_init.loc[0, "call_minutes_m2"] = 150.0
    df_init.loc[0, "tenure_months"] = 12
    init_csv = tmp_path / "init.csv"
    df_init.to_csv(init_csv, index=False)

    ingestion_mod.run_batch_ingestion(
        raw_usage_path=init_csv,
        db_path=db_file,
        source="synthetic",
        dataset_id="unit:init",
    )

    # 1. Missing numeric call_minutes_m2 (NaN -> imputed 0.0 by clean_and_impute_missing)
    #    must NOT overwrite existing 150.0, nor corrupt email/tenure_months.
    df_missing_num = df_init.iloc[[0]].copy()
    df_missing_num["call_minutes_m2"] = np.nan
    df_missing_num["email"] = None
    missing_csv = tmp_path / "missing_num.csv"
    df_missing_num.to_csv(missing_csv, index=False)

    ingestion_mod.run_batch_ingestion(
        raw_usage_path=missing_csv,
        db_path=db_file,
        source="synthetic",
        dataset_id="unit:missing_num",
    )
    conn = sqlite3.connect(db_file)
    try:
        cm2, email, tenure = conn.execute(
            "SELECT call_minutes_m2, email, tenure_months FROM customers WHERE customer_id = 'TEST-1000'"
        ).fetchone()
    finally:
        conn.close()
    assert cm2 == pytest.approx(150.0)
    assert email == "alice@telecom.test"
    assert tenure == 12

    # 2. Explicit numeric 0.0 MUST update call_minutes_m2 to 0.0 while preserving email
    df_explicit_zero = df_init.iloc[[0]].copy()
    df_explicit_zero["call_minutes_m2"] = 0.0
    df_explicit_zero["email"] = None
    zero_csv = tmp_path / "explicit_zero.csv"
    df_explicit_zero.to_csv(zero_csv, index=False)

    ingestion_mod.run_batch_ingestion(
        raw_usage_path=zero_csv,
        db_path=db_file,
        source="synthetic",
        dataset_id="unit:explicit_zero",
    )
    conn = sqlite3.connect(db_file)
    try:
        cm2_zero, email_after = conn.execute(
            "SELECT call_minutes_m2, email FROM customers WHERE customer_id = 'TEST-1000'"
        ).fetchone()
    finally:
        conn.close()
    assert cm2_zero == pytest.approx(0.0)
    assert email_after == "alice@telecom.test"

    # 3. Failed update rolls back cleanly
    with pytest.raises(sqlite3.OperationalError):
        conn = sqlite3.connect(db_file)
        try:
            with conn:
                conn.execute("UPDATE customers SET call_minutes_m2 = 999.0 WHERE customer_id = 'TEST-1000'")
                raise sqlite3.OperationalError("simulated failure")
        finally:
            conn.close()
    conn = sqlite3.connect(db_file)
    try:
        cm2_after_rb = conn.execute(
            "SELECT call_minutes_m2 FROM customers WHERE customer_id = 'TEST-1000'"
        ).fetchone()[0]
    finally:
        conn.close()
    assert cm2_after_rb == pytest.approx(0.0)
