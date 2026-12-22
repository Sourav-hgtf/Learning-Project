"""Batch Scoring Service Orchestrator (TICKET-506, TASK 3 & TASK 4 Hardened).

Coordinates data loading, dedicated production inference, versioned ScoringRun
tracking, immutable CustomerPredictionSnapshot persistence, SHAP explanations,
customer segmentation, and business risk scoring.

Strictly separated from model training and never deletes historical predictions.
"""

from datetime import datetime, timezone
import json
from typing import Any, Callable
import uuid

import pandas as pd

from backend.app.core.logger import get_logger
from backend.app.db.repositories.scoring_run_repo import ScoringRunRepository
from business_engine.recommendations import get_recommended_action
from business_engine.risk_scoring import calculate_risk_scores
from ml_engine.config import PROCESSED_DATA_DIR
from ml_engine.pipelines.clustering import (
    compute_2d_projections,
    compute_cluster_profiles,
    compute_clustering_quality_metrics,
    prepare_and_scale_features,
    run_kmeans_clustering,
    save_segmentation_artifacts,
)
from ml_engine.pipelines.explainability import compute_shap_explanations
from ml_engine.pipelines.inference import (
    FeatureSchemaError,
    InferenceServiceError,
    LoadedModelHandle,
    ProductionInferenceService,
)
from ml_engine.pipelines.ingestion import run_batch_ingestion
from ml_engine.schema import FEATURE_CONTRACT_VERSION, SCHEMA_VERSION

logger = get_logger("telecom_churn.scoring_service")


def _run_segmentation_stage(df_valid: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    """Execute K-Means customer segmentation and 2D PCA projection separately from classification inference."""
    X_scaled, scaler, _ = prepare_and_scale_features(df_valid)
    cluster_labels, _, kmeans = run_kmeans_clustering(X_scaled, k=4)
    coords_2d, pca = compute_2d_projections(X_scaled)
    quality_metrics = compute_clustering_quality_metrics(X_scaled, cluster_labels)
    cluster_profiles = compute_cluster_profiles(df_valid, cluster_labels)

    save_segmentation_artifacts(
        kmeans=kmeans,
        scaler=scaler,
        pca=pca,
        quality_metrics=quality_metrics,
        profiles=cluster_profiles,
    )

    df_seg = df_valid.copy()
    df_seg["cluster_id"] = cluster_labels
    df_seg["pca_x"] = coords_2d[:, 0].round(4)
    df_seg["pca_y"] = coords_2d[:, 1].round(4)
    return df_seg, quality_metrics, cluster_profiles


def run_full_scoring_job(
    force_ingestion: bool = True,
    inference_service: ProductionInferenceService | None = None,
    triggered_by_user_id: str | None = None,
    run_id: str | None = None,
    session_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Execute a versioned batch scoring run with atomic, non-destructive persistence."""
    from backend.app.db.models.customer import CustomerScore
    from backend.app.db.models.segment import SegmentProfile
    from backend.app.db.session import SessionLocal

    make_session = session_factory or SessionLocal
    scoring_run_id = run_id or str(uuid.uuid4())

    # Step 1: Load & pin ONE verified production model before creating the run
    service = inference_service or ProductionInferenceService()
    model_handle: LoadedModelHandle = service.load_production_model()

    # Step 2: Create persistent ScoringRun (PENDING -> RUNNING)
    init_db = make_session()
    try:
        run_repo = ScoringRunRepository(init_db)
        existing_run = run_repo.get_run_by_id(scoring_run_id)
        if not existing_run:
            run_repo.create_run(
                model_name=model_handle.model_name,
                model_version=model_handle.model_version,
                triggered_by_user_id=triggered_by_user_id,
                run_id=scoring_run_id,
                schema_version=SCHEMA_VERSION,
                feature_contract_version=FEATURE_CONTRACT_VERSION,
                commit=True,
            )
    finally:
        init_db.close()

    def _mark_failed(summary: str, total: int = 0, succeeded: int = 0, failed: int = 0) -> None:
        fail_db = make_session()
        try:
            ScoringRunRepository(fail_db).fail_run(
                run_id=scoring_run_id,
                error_summary=summary,
                total_records=total,
                successful_records=succeeded,
                failed_records=failed,
                commit=True,
            )
        finally:
            fail_db.close()

    # Step 3: Data Ingestion & Feature Loading
    parquet_path = PROCESSED_DATA_DIR / "customer_features.parquet"
    try:
        if force_ingestion or not parquet_path.exists():
            logger.info("Starting batch ingestion", extra={"scoring_run_id": scoring_run_id, "step": "ingestion"})
            run_batch_ingestion()
        df = pd.read_parquet(parquet_path)
    except Exception as exc:
        _mark_failed(f"Feature dataset load failed: {type(exc).__name__}")
        raise

    run_db = make_session()
    try:
        ScoringRunRepository(run_db).mark_running(scoring_run_id, total_records=len(df), commit=True)
    finally:
        run_db.close()

    # Step 4: Batch Inference via dedicated ProductionInferenceService
    try:
        batch_result = service.predict_batch(df, model_handle=model_handle, id_column="customer_id")
        if batch_result.succeeded_count == 0:
            raise FeatureSchemaError(
                f"Batch scoring run '{scoring_run_id}' produced 0 valid predictions out of {batch_result.processed_count} records."
            )
    except InferenceServiceError as exc:
        _mark_failed(str(exc), total=len(df), succeeded=0, failed=len(df))
        raise

    valid_indices = list(batch_result.probabilities.keys())
    df_valid = df.loc[valid_indices].copy().reset_index(drop=True)
    churn_probs = [batch_result.probabilities[idx] for idx in valid_indices]
    df_valid["churn_probability"] = churn_probs

    # Step 5: SHAP Explainability using the same pinned model
    logger.info("Computing SHAP feature attributions", extra={"scoring_run_id": scoring_run_id, "step": "shap"})
    X_valid = df_valid[list(model_handle.feature_names)]
    shap_results = compute_shap_explanations(model_handle.model, X_valid, top_n=5)

    # Step 6: Business Risk Scoring
    logger.info("Computing business risk scores", extra={"scoring_run_id": scoring_run_id, "step": "risk_scoring"})
    risk_scores = calculate_risk_scores(
        churn_probabilities=df_valid["churn_probability"].to_numpy(),
        monthly_charges=df_valid["monthly_charges"].values,
        tenures=df_valid["tenure_months"].values,
    )
    df_valid["risk_tier"] = [r["risk_tier"] for r in risk_scores]
    df_valid["priority_score"] = [r["priority_score"] for r in risk_scores]
    df_valid["clv"] = [r["clv"] for r in risk_scores]

    # Step 7: Customer Segmentation
    logger.info(
        "Running K-Means customer segmentation",
        extra={"scoring_run_id": scoring_run_id, "step": "clustering", "subscriber_count": len(df_valid)},
    )
    df_valid, quality_metrics, cluster_profiles = _run_segmentation_stage(df_valid)

    # Step 8: Build Current CustomerScore & Immutable PredictionSnapshot payloads
    prediction_ts = datetime.now(timezone.utc)
    scored_records: list[dict[str, Any]] = []
    snapshot_records: list[dict[str, Any]] = []

    for i, row in df_valid.iterrows():
        r_score = risk_scores[i]
        rec = get_recommended_action(
            risk_tier=r_score["risk_tier"],
            churn_prob=r_score["churn_probability"],
            clv=r_score["clv"],
            support_calls_m1=int(row["support_calls_m1"]),
            usage_drop_call_pct=float(row["usage_drop_call_pct"]),
            monthly_charges=float(row["monthly_charges"]),
        )
        shap_payload = shap_results[i]
        shap_str = json.dumps(shap_payload)
        rec_str = json.dumps(rec)

        scored_records.append(
            {
                "customer_id": row["customer_id"],
                "name": row["name"],
                "phone": row["phone"],
                "email": row["email"],
                "region": row["region"],
                "plan_tier": row["plan_tier"],
                "contract_type": row["contract_type"],
                "payment_method": row["payment_method"],
                "tenure_months": int(row["tenure_months"]),
                "monthly_charges": float(row["monthly_charges"]),
                "total_charges": float(row["total_charges"]),
                "churn_probability": r_score["churn_probability"],
                "risk_tier": r_score["risk_tier"],
                "priority_score": r_score["priority_score"],
                "clv": r_score["clv"],
                "usage_drop_call_pct": float(row["usage_drop_call_pct"]),
                "usage_drop_data_pct": float(row["usage_drop_data_pct"]),
                "support_calls_m1": int(row["support_calls_m1"]),
                "cluster_id": int(row["cluster_id"]),
                "pca_x": float(row["pca_x"]),
                "pca_y": float(row["pca_y"]),
                "shap_json": shap_str,
                "recommendation_json": rec_str,
                "actioned": 0,
                "actioned_at": None,
            }
        )
        snapshot_records.append(
            {
                "customer_id": row["customer_id"],
                "model_name": model_handle.model_name,
                "model_version": model_handle.model_version,
                "churn_probability": r_score["churn_probability"],
                "risk_tier": r_score["risk_tier"],
                "priority_score": r_score["priority_score"],
                "clv": r_score["clv"],
                "cluster_id": int(row["cluster_id"]),
                "threshold": 0.50,
                "prediction_timestamp": prediction_ts,
                "metadata_json": {
                    "pca_x": float(row["pca_x"]),
                    "pca_y": float(row["pca_y"]),
                    "confidence_score": round(max(r_score["churn_probability"], 1.0 - r_score["churn_probability"]), 4),
                    "plan_tier": str(row["plan_tier"]),
                },
                "shap_json": shap_str,
                "recommendation_json": rec_str,
            }
        )

    # Step 9: Atomic Transactional Persistence (never delete CustomerScore or PredictionHistory)
    run_status = "SUCCEEDED" if batch_result.failed_count == 0 else "PARTIALLY_SUCCEEDED"
    error_summary = (
        f"{batch_result.failed_count} record(s) failed feature validation."
        if batch_result.failed_count > 0
        else None
    )

    session = make_session()
    try:
        repo = ScoringRunRepository(session)
        repo.persist_prediction_batch(scoring_run_id, snapshot_records, commit=False)
        repo.record_failed_records(
            scoring_run_id=scoring_run_id,
            model_name=model_handle.model_name,
            model_version=model_handle.model_version,
            failed_records=batch_result.failed_records,
            commit=False,
        )
        for r in scored_records:
            session.merge(CustomerScore(**r))
        for p in cluster_profiles:
            session.merge(SegmentProfile(**p))

        completed_run = repo.complete_run(
            run_id=scoring_run_id,
            total_records=batch_result.processed_count,
            successful_records=batch_result.succeeded_count,
            failed_records=batch_result.failed_count,
            status=run_status,
            error_summary=error_summary,
            commit=False,
        )
        session.commit()
        completed_at = completed_run.completed_at if completed_run else datetime.now(timezone.utc)
        started_at = completed_run.started_at if completed_run and completed_run.started_at else prediction_ts
    except Exception as e:
        session.rollback()
        logger.error(
            "Failed to persist scoring run atomically; rolled back transaction",
            extra={"scoring_run_id": scoring_run_id, "error_type": type(e).__name__},
        )
        _mark_failed(
            f"Database persistence failed: {type(e).__name__}",
            total=batch_result.processed_count,
            succeeded=0,
            failed=batch_result.processed_count,
        )
        raise
    finally:
        session.close()

    execution_sec = (completed_at - started_at).total_seconds() if completed_at and started_at else 0.0

    return {
        "run_id": scoring_run_id,
        "scoring_run_id": scoring_run_id,
        "status": run_status,
        "model_name": batch_result.model_name,
        "model_version": batch_result.model_version,
        "schema_version": SCHEMA_VERSION,
        "feature_contract_version": FEATURE_CONTRACT_VERSION,
        "total_records": batch_result.processed_count,
        "successful_records": batch_result.succeeded_count,
        "records_processed": batch_result.processed_count,
        "records_succeeded": batch_result.succeeded_count,
        "records_failed": batch_result.failed_count,
        "failed_records": batch_result.failed_records,
        "started_at": started_at.isoformat() if started_at else None,
        "completed_at": completed_at.isoformat() if completed_at else None,
        "clustering_metrics": quality_metrics,
        "execution_seconds": round(execution_sec, 2),
    }
