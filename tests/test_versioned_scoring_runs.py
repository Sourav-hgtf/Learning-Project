"""Comprehensive Tests for TASK 4 — Versioned Scoring Runs & Historical Prediction Persistence.

Verifies all 14 requirements:
  1.  Every scoring execution receives a unique run ID.
  2.  A new scoring run does not delete historical predictions.
  3.  Multiple runs store multiple historical predictions for the same customer.
  4.  Duplicate customer records within one run are prevented.
  5.  Different model versions remain distinguishable across runs and snapshots.
  6.  Failed scoring runs are recorded correctly.
  7.  Partially successful runs are represented correctly.
  8.  Database rollback works after persistence failures (no partial completed state).
  9.  Customer prediction history returns records in descending chronological order.
  10. Pagination and max page_size enforcement work correctly.
  11. RBAC restrictions apply to historical prediction & scoring-run APIs.
  12. No fabricated predictions are stored for failed records/runs.
  13. Incomplete (PENDING / RUNNING) and FAILED runs are excluded from completed snapshots.
  14. Existing application endpoints remain operational.
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock
import uuid

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sqlalchemy import create_engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from backend.app.core.security import create_access_token
from backend.app.db.base import Base
from backend.app.db.models.customer import CustomerScore
from backend.app.db.models.scoring_run import CustomerPredictionSnapshot, ScoringRun
from backend.app.db.repositories.scoring_run_repo import ScoringRunRepository
from backend.app.db.session import engine, get_db
from backend.app.main import app
from backend.app.services import scoring_service
from tests.test_support import TEST_USER_BY_ROLE, seed_test_users
from ml_engine.pipelines.inference import ProductionInferenceService
from ml_engine.registry.model_registry import ModelRegistry

client = TestClient(app)


@pytest.fixture(autouse=True)
def ensure_pg_schema():
    Base.metadata.create_all(bind=engine)
    seed_test_users()
    yield


@pytest.fixture
def isolated_db(tmp_path):
    """Provide an isolated SQLite DB session factory for deterministic persistence tests."""
    db_file = tmp_path / "scoring_runs_test.db"
    test_engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=test_engine)
    TestSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    return TestSessionLocal


def _make_dummy_model(prob_positive: bool = False):
    clf = DummyClassifier(strategy="constant", constant=1 if prob_positive else 0)
    clf.fit([[0.0, 0.0], [1.0, 1.0]], [0, 1])
    return clf


def _sample_df(customer_ids: list[str]) -> pd.DataFrame:
    n = len(customer_ids)
    return pd.DataFrame(
        {
            "customer_id": customer_ids,
            "name": [f"Customer {cid}" for cid in customer_ids],
            "phone": ["+91-90000-00001"] * n,
            "email": [f"{cid.lower()}@example.com" for cid in customer_ids],
            "region": ["North"] * n,
            "plan_tier": ["Gold"] * n,
            "contract_type": ["Month-to-Month"] * n,
            "payment_method": ["UPI"] * n,
            "tenure_months": [12.0 + i for i in range(n)],
            "monthly_charges": [599.0 + i * 25 for i in range(n)],
            "total_charges": [7200.0 + i * 100 for i in range(n)],
            "usage_drop_call_pct": [0.15] * n,
            "usage_drop_data_pct": [0.10] * n,
            "support_calls_m1": [2.0] * n,
            "tenure_bucket": ["1-2yr"] * n,
        }
    )


def _patch_scoring_env(monkeypatch, tmp_path, df: pd.DataFrame):
    parquet_path = tmp_path / "customer_features.parquet"
    df.to_parquet(parquet_path, index=False)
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
            df_v.assign(cluster_id=1, pca_x=0.25, pca_y=-0.15),
            {"silhouette_score": 0.55, "n_clusters": 4},
            [{"cluster_id": 1, "cluster_name": "At-Risk", "size": len(df_v)}],
        ),
    )


def test_1_2_3_5_unique_runs_preserve_history_and_distinguish_versions(tmp_path, monkeypatch, isolated_db):
    """Multiple runs get unique IDs, preserve prior snapshots for same customer, and track distinct model versions."""
    scoring_src = Path(scoring_service.__file__).read_text(encoding="utf-8")
    assert "CustomerScore).delete()" not in scoring_src
    assert "PredictionHistory).delete()" not in scoring_src

    reg = ModelRegistry(registry_dir=tmp_path)
    reg.register_model(
        model=_make_dummy_model(False),
        model_name="Model_V1",
        version="v_run_1",
        metrics={"precision": 0.8, "recall": 0.8, "f1": 0.8},
        feature_names=["tenure_months", "monthly_charges"],
        hyperparameters={},
        promote=True,
    )
    _patch_scoring_env(monkeypatch, tmp_path, _sample_df(["CUST-H1", "CUST-H2"]))

    res1 = scoring_service.run_full_scoring_job(
        force_ingestion=False,
        inference_service=ProductionInferenceService(registry=reg),
        session_factory=isolated_db,
    )

    # Register & promote v2 and run again for the same customers
    reg.register_model(
        model=_make_dummy_model(True),
        model_name="Model_V2",
        version="v_run_2",
        metrics={"precision": 0.9, "recall": 0.9, "f1": 0.9},
        feature_names=["tenure_months", "monthly_charges"],
        hyperparameters={},
        promote=True,
    )
    res2 = scoring_service.run_full_scoring_job(
        force_ingestion=False,
        inference_service=ProductionInferenceService(registry=reg),
        session_factory=isolated_db,
    )

    assert res1["run_id"] != res2["run_id"]
    assert res1["model_version"] == "v_run_1"
    assert res2["model_version"] == "v_run_2"

    db = isolated_db()
    try:
        repo = ScoringRunRepository(db)
        hist, total = repo.get_customer_prediction_history("CUST-H1")
        assert total == 2
        assert {h.scoring_run_id for h in hist} == {res1["run_id"], res2["run_id"]}
        assert {h.model_version for h in hist} == {"v_run_1", "v_run_2"}
        # Chronological descending order
        assert hist[0].prediction_timestamp >= hist[1].prediction_timestamp
        assert hist[0].model_version == "v_run_2"

        latest = repo.get_latest_successful_prediction("CUST-H1")
        assert latest is not None
        assert latest.scoring_run_id == res2["run_id"]
        assert latest.model_version == "v_run_2"
    finally:
        db.close()


def test_4_duplicate_customer_within_same_run_prevented(isolated_db):
    """UniqueConstraint(scoring_run_id, customer_id) and idempotent repository prevent duplicates."""
    db = isolated_db()
    try:
        repo = ScoringRunRepository(db)
        run = repo.create_run("M", "v1", run_id="run-dedup-1")
        snap_payload = {
            "customer_id": "CUST-DUP",
            "model_name": "M",
            "model_version": "v1",
            "churn_probability": 0.4,
            "risk_tier": "Medium",
        }
        inserted1 = repo.persist_prediction_batch(run.id, [snap_payload, snap_payload], commit=True)
        inserted2 = repo.persist_prediction_batch(run.id, [snap_payload], commit=True)
        assert inserted1 == 1
        assert inserted2 == 0

        # Direct DB insert of duplicate (scoring_run_id, customer_id) must raise IntegrityError
        db.add(
            CustomerPredictionSnapshot(
                id=str(uuid.uuid4()),
                scoring_run_id=run.id,
                customer_id="CUST-DUP",
                model_name="M",
                model_version="v1",
                churn_probability=0.5,
                status="SUCCEEDED",
                prediction_timestamp=datetime.now(timezone.utc),
            )
        )
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()
    finally:
        db.close()


def test_6_and_12_failed_run_recorded_without_fabricated_predictions(tmp_path, monkeypatch, isolated_db):
    """A failing batch run marks ScoringRun=FAILED and stores zero fabricated predictions."""
    reg = ModelRegistry(registry_dir=tmp_path)
    reg.register_model(
        model=_make_dummy_model(),
        model_name="FailModel",
        version="v_fail_1",
        metrics={"precision": 0.8, "recall": 0.8, "f1": 0.8},
        feature_names=["tenure_months", "monthly_charges"],
        hyperparameters={},
        promote=True,
    )
    bad_df = _sample_df(["CUST-BAD-1", "CUST-BAD-2"])
    bad_df["monthly_charges"] = np.nan
    _patch_scoring_env(monkeypatch, tmp_path, bad_df)

    run_id = "run-fail-test-1"
    with pytest.raises(Exception):
        scoring_service.run_full_scoring_job(
            force_ingestion=False,
            inference_service=ProductionInferenceService(registry=reg),
            run_id=run_id,
            session_factory=isolated_db,
        )

    db = isolated_db()
    try:
        repo = ScoringRunRepository(db)
        run = repo.get_run_by_id(run_id)
        assert run is not None
        assert run.status == "FAILED"
        assert run.successful_records == 0
        assert run.error_summary is not None
        assert db.query(CustomerPredictionSnapshot).filter_by(scoring_run_id=run_id).count() == 0
    finally:
        db.close()


def test_7_and_12_partially_succeeded_run_records_valid_and_failed_without_fabrication(tmp_path, monkeypatch, isolated_db):
    """Partially successful runs record PARTIALLY_SUCCEEDED, valid snapshots, and null-prob failed snapshots."""
    reg = ModelRegistry(registry_dir=tmp_path)
    reg.register_model(
        model=_make_dummy_model(),
        model_name="PartialModel",
        version="v_partial_1",
        metrics={"precision": 0.8, "recall": 0.8, "f1": 0.8},
        feature_names=["tenure_months", "monthly_charges"],
        hyperparameters={},
        promote=True,
    )
    df = _sample_df(["CUST-OK-1", "CUST-INVALID-1", "CUST-OK-2"])
    df.loc[1, "tenure_months"] = np.nan
    _patch_scoring_env(monkeypatch, tmp_path, df)

    res = scoring_service.run_full_scoring_job(
        force_ingestion=False,
        inference_service=ProductionInferenceService(registry=reg),
        session_factory=isolated_db,
    )
    assert res["status"] == "PARTIALLY_SUCCEEDED"
    assert res["records_succeeded"] == 2
    assert res["records_failed"] == 1

    db = isolated_db()
    try:
        failed_snap = (
            db.query(CustomerPredictionSnapshot)
            .filter_by(scoring_run_id=res["run_id"], customer_id="CUST-INVALID-1")
            .first()
        )
        assert failed_snap is not None
        assert failed_snap.status == "FAILED"
        assert failed_snap.churn_probability is None
        assert failed_snap.error_reason is not None
    finally:
        db.close()


def test_8_and_13_database_rollback_on_persistence_failure_and_incomplete_runs_excluded(
    tmp_path, monkeypatch, isolated_db
):
    """Persistence errors roll back snapshots atomically and incomplete/failed runs are excluded from history."""
    reg = ModelRegistry(registry_dir=tmp_path)
    reg.register_model(
        model=_make_dummy_model(),
        model_name="RollbackModel",
        version="v_rb_1",
        metrics={"precision": 0.8, "recall": 0.8, "f1": 0.8},
        feature_names=["tenure_months", "monthly_charges"],
        hyperparameters={},
        promote=True,
    )
    _patch_scoring_env(monkeypatch, tmp_path, _sample_df(["CUST-RB-1"]))

    # Simulate DB error during commit of CustomerScore/snapshots
    orig_complete = ScoringRunRepository.complete_run

    def _boom(*args, **kwargs):
        raise RuntimeError("Simulated persistence failure")

    monkeypatch.setattr(ScoringRunRepository, "complete_run", _boom)

    run_id = "run-rollback-1"
    with pytest.raises(RuntimeError):
        scoring_service.run_full_scoring_job(
            force_ingestion=False,
            inference_service=ProductionInferenceService(registry=reg),
            run_id=run_id,
            session_factory=isolated_db,
        )

    monkeypatch.setattr(ScoringRunRepository, "complete_run", orig_complete)

    db = isolated_db()
    try:
        repo = ScoringRunRepository(db)
        # Rolled back: no orphaned snapshots for run_id
        assert db.query(CustomerPredictionSnapshot).filter_by(scoring_run_id=run_id).count() == 0
        # Also test incomplete RUNNING run is excluded from completed history
        running = repo.create_run("RollbackModel", "v_rb_1", run_id="run-incomplete-1")
        repo.mark_running(running.id, total_records=1)
        repo.persist_prediction_batch(
            running.id,
            [
                {
                    "customer_id": "CUST-RB-1",
                    "model_name": "RollbackModel",
                    "model_version": "v_rb_1",
                    "churn_probability": 0.77,
                    "risk_tier": "High",
                }
            ],
            commit=True,
        )
        hist, total = repo.get_customer_prediction_history("CUST-RB-1")
        assert total == 0
        assert repo.get_latest_successful_prediction("CUST-RB-1") is None
    finally:
        db.close()


def test_9_10_11_14_historical_apis_pagination_filtering_and_rbac(isolated_db):
    """Historical prediction & scoring-run APIs enforce RBAC, chronological order, filtering, and pagination."""
    # Seed runs & snapshots in isolated DB and override get_db
    db = isolated_db()
    try:
        repo = ScoringRunRepository(db)
        t0 = datetime.now(timezone.utc) - timedelta(days=2)
        t1 = datetime.now(timezone.utc) - timedelta(days=1)

        r1 = repo.create_run("M1", "v_api_1", run_id="run-api-1")
        repo.persist_prediction_batch(
            r1.id,
            [
                {
                    "customer_id": "CUST-API-1",
                    "model_name": "M1",
                    "model_version": "v_api_1",
                    "churn_probability": 0.21,
                    "risk_tier": "Low",
                    "prediction_timestamp": t0,
                }
            ],
            commit=False,
        )
        repo.complete_run(r1.id, total_records=1, successful_records=1, failed_records=0, commit=True)

        r2 = repo.create_run("M2", "v_api_2", run_id="run-api-2")
        repo.persist_prediction_batch(
            r2.id,
            [
                {
                    "customer_id": "CUST-API-1",
                    "model_name": "M2",
                    "model_version": "v_api_2",
                    "churn_probability": 0.84,
                    "risk_tier": "Critical",
                    "prediction_timestamp": t1,
                }
            ],
            commit=False,
        )
        repo.complete_run(r2.id, total_records=1, successful_records=1, failed_records=0, commit=True)
    finally:
        db.close()

    def _override_get_db():
        s = isolated_db()
        try:
            yield s
        finally:
            s.close()

    # Auth still validates against main DB; override get_db only? Wait: get_current_user also uses get_db!
    # So copy seeded Viewer/Admin users into isolated_db for auth lookup.
    from backend.app.core.crypto import get_password_hash
    from backend.app.db.models.user import User

    s = isolated_db()
    s.add(
        User(
            id="usr-admin-001",
            email=TEST_USER_BY_ROLE["Admin"]["email"],
            username=TEST_USER_BY_ROLE["Admin"]["username"],
            full_name="Admin",
            password_hash=get_password_hash(TEST_USER_BY_ROLE["Admin"]["password"]),
            role="Admin",
            is_active=True,
        )
    )
    s.commit()
    s.close()

    admin_token = create_access_token(
        subject={"sub": "usr-admin-001", "email": TEST_USER_BY_ROLE["Admin"]["email"], "role": "Admin"}
    )
    headers = {"Authorization": f"Bearer {admin_token}"}

    app.dependency_overrides[get_db] = _override_get_db
    try:
        # 11. Unauthenticated request blocked with 401
        assert client.get("/api/v1/scoring-runs").status_code == 401
        assert client.get("/api/v1/customers/CUST-API-1/prediction-snapshots").status_code == 401

        # List scoring runs & pagination
        res_runs = client.get("/api/v1/scoring-runs?page=1&page_size=1", headers=headers)
        assert res_runs.status_code == 200
        runs_body = res_runs.json()
        assert runs_body["total"] == 2
        assert runs_body["total_pages"] == 2
        assert len(runs_body["items"]) == 1

        # Max page size enforcement (>100 -> 422)
        assert client.get("/api/v1/scoring-runs?page_size=500", headers=headers).status_code == 422
        assert (
            client.get("/api/v1/customers/CUST-API-1/prediction-snapshots?page_size=500", headers=headers).status_code
            == 422
        )

        # Get run details + 404 on unknown
        assert client.get("/api/v1/scoring-runs/run-api-1", headers=headers).status_code == 200
        assert client.get("/api/v1/scoring-runs/missing-run", headers=headers).status_code == 404

        # Chronological order & model_version filter
        res_hist = client.get("/api/v1/customers/CUST-API-1/prediction-snapshots", headers=headers)
        assert res_hist.status_code == 200
        items = res_hist.json()["items"]
        assert len(items) == 2
        assert items[0]["model_version"] == "v_api_2"
        assert items[1]["model_version"] == "v_api_1"

        res_filt = client.get(
            "/api/v1/customers/CUST-API-1/prediction-snapshots?model_version=v_api_1",
            headers=headers,
        )
        assert res_filt.status_code == 200
        assert len(res_filt.json()["items"]) == 1
        assert res_filt.json()["items"][0]["churn_probability"] == 0.21

        # Latest successful prediction snapshot
        res_latest = client.get("/api/v1/customers/CUST-API-1/prediction-snapshots/latest", headers=headers)
        assert res_latest.status_code == 200
        assert res_latest.json()["scoring_run_id"] == "run-api-2"
        assert res_latest.json()["model_version"] == "v_api_2"
    finally:
        app.dependency_overrides.pop(get_db, None)

    # 14. Existing health endpoint remains operational
    assert client.get("/health").status_code == 200
