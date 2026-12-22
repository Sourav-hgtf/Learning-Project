"""Batch Data Ingestion Pipeline (TICKET-101, TICKET-102, TICKET-103, TASK-21, TASK 6).

Loads raw usage and call logs from source files (CSV/Parquet), validates schema and data quality,
deduplicates customer identifiers, computes validated derived features, records provenance/checksums,
and performs non-destructive idempotent database upserts.
"""

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sqlite3
from typing import Any
import uuid

import pandas as pd

from ml_engine.config import DATABASE_DIR, PROCESSED_DATA_DIR
from ml_engine.pipelines.data_quality import clean_and_impute_missing, validate_and_filter_raw_data
from ml_engine.pipelines.dataset_registry import DatasetRegistry, compute_file_sha256
from ml_engine.pipelines.feature_engineering import compute_derived_features
from ml_engine.pipelines.kaggle_adapter import adapt_cell2cell_to_canonical, validate_cell2cell_schema
from ml_engine.pipelines.synthetic_data_generator import save_synthetic_data
from ml_engine.pipelines.telco_adapter import adapt_telco_to_canonical, validate_telco_schema
from ml_engine.schema import (
    FEATURE_CONTRACT_VERSION,
    PREPROCESSING_VERSION,
    SCHEMA_VERSION,
    DataValidationError,
)

logger = logging.getLogger("telecom_churn.ingestion")


def _extract_invalid_reasons(quality_report: dict[str, Any]) -> list[dict[str, Any]]:
    """Build a PII-safe summary of column-level validation issues."""
    reasons: list[dict[str, Any]] = []
    col_results = quality_report.get("column_results") or []
    items = col_results if isinstance(col_results, list) else [
        {"column": k, **(v if isinstance(v, dict) else {})} for k, v in col_results.items()
    ]
    for col_res in items:
        if isinstance(col_res, dict) and col_res.get("invalid_count", 0) > 0:
            reasons.append(
                {
                    "column": col_res.get("column", "unknown"),
                    "invalid_count": int(col_res["invalid_count"]),
                    "issue": col_res.get("sample_error") or col_res.get("status") or "Validation constraint failed",
                }
            )
    return reasons


def _deduplicate_by_customer_id(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Remove duplicate customer_id rows within a batch, keeping the first occurrence."""
    if "customer_id" not in df.columns or df.empty:
        return df, 0
    dup_mask = df["customer_id"].astype(str).str.strip().duplicated(keep="first")
    dup_count = int(dup_mask.sum())
    if dup_count == 0:
        return df, 0
    return df.loc[~dup_mask].copy(), dup_count


def _is_missing_or_placeholder(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and pd.isna(val):
        return True
    if isinstance(val, str) and val.strip() in ("", "Unknown"):
        return True
    return False


def _persist_ingested_customers(
    df_features: pd.DataFrame,
    db_path: Path | None,
    raw_call_logs_path: Path | None = None,
    missing_fields_by_cid: dict[str, set[str]] | None = None,
) -> None:
    """Persist validated customers non-destructively via field-preserving idempotent upsert."""
    if df_features.empty:
        return
    missing_map = missing_fields_by_cid or {}

    if db_path is not None and str(db_path).endswith(".db"):
        conn = sqlite3.connect(db_path)
        try:
            with conn:
                cursor = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='customers'"
                )
                table_exists = cursor.fetchone() is not None
                if not table_exists:
                    df_features.to_sql("customers", conn, if_exists="fail", index=False)
                else:
                    existing_cols = [
                        row[1] for row in conn.execute("PRAGMA table_info(customers)").fetchall()
                    ]
                    existing_col_set = set(existing_cols)
                    df_to_write = df_features[[c for c in df_features.columns if c in existing_col_set]].copy()
                    cids = [str(cid) for cid in df_to_write["customer_id"].tolist()]
                    placeholders = ",".join("?" for _ in cids)
                    existing_rows = conn.execute(
                        f"SELECT {', '.join(existing_cols)} FROM customers WHERE customer_id IN ({placeholders})",
                        cids,
                    ).fetchall()
                    existing_by_cid = {
                        str(row[existing_cols.index("customer_id")]): dict(zip(existing_cols, row))
                        for row in existing_rows
                    }

                    new_records: list[dict[str, Any]] = []
                    for rec in df_to_write.to_dict(orient="records"):
                        cid = str(rec["customer_id"])
                        prev = existing_by_cid.get(cid)
                        if prev is None:
                            new_records.append(rec)
                        else:
                            update_cols = []
                            update_vals = []
                            row_missing = missing_map.get(cid, set())
                            for col, val in rec.items():
                                if col == "customer_id":
                                    continue
                                if col in row_missing and prev.get(col) is not None:
                                    continue
                                if _is_missing_or_placeholder(val) and not _is_missing_or_placeholder(prev.get(col)):
                                    continue
                                update_cols.append(f"{col} = ?")
                                update_vals.append(None if pd.isna(val) else val)
                            if update_cols:
                                update_vals.append(cid)
                                conn.execute(
                                    f"UPDATE customers SET {', '.join(update_cols)} WHERE customer_id = ?",
                                    update_vals,
                                )

                    if new_records:
                        pd.DataFrame(new_records).to_sql("customers", conn, if_exists="append", index=False)

                if raw_call_logs_path and raw_call_logs_path.exists():
                    df_logs = pd.read_csv(raw_call_logs_path)
                    df_logs.to_sql("call_logs", conn, if_exists="replace", index=False)
        finally:
            conn.close()
        return

    from backend.app.db.models.customer import CallLog, Customer
    from backend.app.db.session import SessionLocal

    session = SessionLocal()
    try:
        valid_cols = {c.name for c in Customer.__table__.columns}
        records = df_features.to_dict(orient="records")
        incoming_cids = [str(r["customer_id"]) for r in records if r.get("customer_id") is not None]
        existing_map: dict[str, Customer] = {}
        if incoming_cids:
            existing_rows = session.query(Customer).filter(Customer.customer_id.in_(incoming_cids)).all()
            existing_map = {str(row.customer_id): row for row in existing_rows}

        for r in records:
            filtered = {k: v for k, v in r.items() if k in valid_cols}
            cid = str(filtered.get("customer_id", ""))
            existing = existing_map.get(cid)
            if existing is not None:
                row_missing = missing_map.get(cid, set())
                for k, v in filtered.items():
                    if k == "customer_id":
                        continue
                    prev_val = getattr(existing, k, None)
                    if k in row_missing and prev_val is not None:
                        continue
                    if _is_missing_or_placeholder(v) and not _is_missing_or_placeholder(prev_val):
                        continue
                    setattr(existing, k, None if pd.isna(v) else v)
            else:
                session.add(Customer(**filtered))

        if raw_call_logs_path and raw_call_logs_path.exists():
            df_logs = pd.read_csv(raw_call_logs_path)
            session.query(CallLog).delete()
            for lr in df_logs.to_dict(orient="records"):
                session.add(CallLog(**lr))

        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def _finalize_ingestion(
    *,
    ingestion_run_id: str,
    source: str,
    raw_path: Path,
    df_canonical: pd.DataFrame,
    total_raw_rows: int,
    db_path: Path | None,
    schedule_type: str,
    dataset_id: str | None = None,
    parquet_copy_name: str | None = None,
    raw_call_logs_path: Path | None = None,
    registry_notes: str = "",
) -> dict[str, Any]:
    """Shared validated ingestion pipeline: DQ -> deduplication -> FE -> atomic parquet/DB upsert."""
    resolved_dataset_id = dataset_id or f"{source}:{raw_path.stem}"
    source_checksum = compute_file_sha256(raw_path)
    dataset_version = f"sha256:{source_checksum[:12]}" if source_checksum else "untracked"

    df_valid, quality_report = validate_and_filter_raw_data(
        df_canonical,
        dataset_id=resolved_dataset_id,
    )
    df_dedup, dup_count = _deduplicate_by_customer_id(df_valid)
    invalid_count = int(quality_report.get("malformed_rows_filtered", 0))
    invalid_reasons = _extract_invalid_reasons(quality_report)

    if df_dedup.empty:
        logger.error(
            "ingestion_failed_no_valid_records",
            extra={
                "ingestion_run_id": ingestion_run_id,
                "dataset_id": resolved_dataset_id,
                "rows_received": total_raw_rows,
                "invalid_records": invalid_count,
            },
        )
        raise DataValidationError(
            f"Ingestion '{ingestion_run_id}' produced 0 valid records from '{resolved_dataset_id}'."
        )

    missing_fields_by_cid: dict[str, set[str]] = {}
    for _, row in df_dedup.iterrows():
        cid = str(row["customer_id"]).strip()
        row_missing = {col for col in df_dedup.columns if pd.isna(row[col])}
        if row_missing:
            missing_fields_by_cid[cid] = row_missing

    df_clean = clean_and_impute_missing(df_dedup)
    df_features = compute_derived_features(df_clean)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    extra_parquet_path: Path | None = None
    if parquet_copy_name:
        extra_parquet_path = PROCESSED_DATA_DIR / parquet_copy_name
        df_features.to_parquet(extra_parquet_path, index=False)

    processed_parquet_path = PROCESSED_DATA_DIR / "customer_features.parquet"
    df_features.to_parquet(processed_parquet_path, index=False)

    dq_report_path = PROCESSED_DATA_DIR / "dq_report.json"
    with open(dq_report_path, "w", encoding="utf-8") as f:
        json.dump(quality_report, f, indent=2)

    try:
        registry = DatasetRegistry()
        registry.register_dataset(
            name=f"{source}_{raw_path.stem}",
            path=raw_path,
            source=source,
            row_count=len(df_features),
            notes=registry_notes or f"Ingested {source} dataset ({dataset_version})",
        )
    except Exception as exc:
        logger.warning(
            "dataset_registry_write_failed",
            extra={"ingestion_run_id": ingestion_run_id, "error_type": type(exc).__name__},
        )

    _persist_ingested_customers(
        df_features=df_features,
        db_path=db_path,
        raw_call_logs_path=raw_call_logs_path,
        missing_fields_by_cid=missing_fields_by_cid,
    )

    overall_status = "PARTIAL_SUCCESS" if (invalid_count > 0 or dup_count > 0) else "SUCCESS"
    summary: dict[str, Any] = {
        "status": overall_status,
        "ingestion_run_id": ingestion_run_id,
        "source": source,
        "dataset_id": resolved_dataset_id,
        "dataset_version": dataset_version,
        "source_checksum": source_checksum,
        "schema_version": SCHEMA_VERSION,
        "feature_contract_version": FEATURE_CONTRACT_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "schedule_type": schedule_type,
        "rows_received": int(total_raw_rows),
        "rows_valid": len(df_dedup),
        "rows_ingested": len(df_features),
        "duplicate_records": dup_count,
        "invalid_records": invalid_count,
        "malformed_rows_filtered": invalid_count,
        "invalid_reasons": invalid_reasons,
        "parquet_output": str(processed_parquet_path),
        "database_output": str(db_path),
        "dq_report_path": str(dq_report_path),
        "quality_status": quality_report["status"],
        "raw_source_file": str(raw_path),
    }
    if extra_parquet_path is not None:
        summary[f"{source}_parquet_output"] = str(extra_parquet_path)

    logger.info(
        "ingestion_completed",
        extra={
            "ingestion_run_id": ingestion_run_id,
            "dataset_id": resolved_dataset_id,
            "status": overall_status,
            "rows_received": int(total_raw_rows),
            "rows_ingested": len(df_features),
            "duplicate_records": dup_count,
            "invalid_records": invalid_count,
        },
    )
    return summary


def run_batch_ingestion(
    raw_usage_path: Path | None = None,
    raw_call_logs_path: Path | None = None,
    db_path: Path | None = DATABASE_DIR / "telecom_churn.db",
    schedule_type: str = "on_demand",
    source: str = "synthetic",
    raw_kaggle_path: Path | None = None,
    raw_telco_path: Path | None = None,
    dataset_id: str | None = None,
) -> dict[str, Any]:
    """Execute batch ingestion pipeline with validation, checksums, and idempotent upsert."""
    ingestion_run_id = f"ing-{uuid.uuid4().hex[:12]}"
    logger.info(
        "ingestion_started",
        extra={"ingestion_run_id": ingestion_run_id, "source": source, "schedule_type": schedule_type},
    )

    if source == "kaggle":
        return _run_kaggle_ingestion(
            raw_kaggle_path=raw_kaggle_path,
            db_path=db_path,
            schedule_type=schedule_type,
            ingestion_run_id=ingestion_run_id,
            dataset_id=dataset_id,
        )

    if source == "telco":
        return _run_telco_ingestion(
            raw_telco_path=raw_telco_path,
            db_path=db_path,
            schedule_type=schedule_type,
            ingestion_run_id=ingestion_run_id,
            dataset_id=dataset_id,
        )

    if raw_usage_path is None or not raw_usage_path.exists():
        raw_usage_path, raw_call_logs_path = save_synthetic_data()

    raw_usage_path = Path(raw_usage_path)
    df_usage = pd.read_parquet(raw_usage_path) if str(raw_usage_path).endswith(".parquet") else pd.read_csv(raw_usage_path)
    return _finalize_ingestion(
        ingestion_run_id=ingestion_run_id,
        source="synthetic",
        raw_path=raw_usage_path,
        df_canonical=df_usage,
        total_raw_rows=len(df_usage),
        db_path=db_path,
        schedule_type=schedule_type,
        dataset_id=dataset_id,
        raw_call_logs_path=raw_call_logs_path,
        registry_notes="Synthetic telecom dataset",
    )


def _run_kaggle_ingestion(
    raw_kaggle_path: Path | None,
    db_path: Path | None,
    schedule_type: str,
    ingestion_run_id: str | None = None,
    dataset_id: str | None = None,
) -> dict[str, Any]:
    if raw_kaggle_path is None:
        raise ValueError("raw_kaggle_path is required when source='kaggle'.")
    raw_kaggle_path = Path(raw_kaggle_path)
    if not raw_kaggle_path.exists():
        raise ValueError(f"Kaggle CSV not found at '{raw_kaggle_path}'.")

    df_raw = pd.read_csv(raw_kaggle_path, low_memory=False)
    is_valid, missing_cols = validate_cell2cell_schema(df_raw)
    if not is_valid:
        raise DataValidationError(f"Cell2Cell schema validation failed. Missing critical columns: {missing_cols}.")

    df_canonical = adapt_cell2cell_to_canonical(df_raw)
    return _finalize_ingestion(
        ingestion_run_id=ingestion_run_id or f"ing-{uuid.uuid4().hex[:12]}",
        source="kaggle",
        raw_path=raw_kaggle_path,
        df_canonical=df_canonical,
        total_raw_rows=len(df_raw),
        db_path=db_path,
        schedule_type=schedule_type,
        dataset_id=dataset_id,
        parquet_copy_name="kaggle_features.parquet",
        registry_notes=f"Cell2Cell Kaggle dataset. Raw file: {raw_kaggle_path.name}",
    )


def _run_telco_ingestion(
    raw_telco_path: Path | None,
    db_path: Path | None,
    schedule_type: str,
    ingestion_run_id: str | None = None,
    dataset_id: str | None = None,
) -> dict[str, Any]:
    if raw_telco_path is None:
        raise ValueError("raw_telco_path is required when source='telco'.")
    raw_telco_path = Path(raw_telco_path)
    if not raw_telco_path.exists():
        raise ValueError(f"Telco CSV not found at '{raw_telco_path}'.")

    df_raw = pd.read_csv(raw_telco_path, low_memory=False)
    is_valid, missing_cols = validate_telco_schema(df_raw)
    if not is_valid:
        raise DataValidationError(f"Telco schema validation failed. Missing critical columns: {missing_cols}.")

    df_canonical = adapt_telco_to_canonical(df_raw)
    return _finalize_ingestion(
        ingestion_run_id=ingestion_run_id or f"ing-{uuid.uuid4().hex[:12]}",
        source="telco",
        raw_path=raw_telco_path,
        df_canonical=df_canonical,
        total_raw_rows=len(df_raw),
        db_path=db_path,
        schedule_type=schedule_type,
        dataset_id=dataset_id,
        parquet_copy_name="telco_features.parquet",
        registry_notes=f"IBM Telco Customer Churn. Raw file: {raw_telco_path.name}",
    )


if __name__ == "__main__":
    run_batch_ingestion()
