"""Data Quality Checks and Schema Validation Pipeline (TICKET-103, TASK 5).

Delegates to the centralized ml_engine.schema contract so ingestion, training,
and inference share identical validation rules without duplicating definitions.
"""

from typing import Any
import pandas as pd

from ml_engine.schema import (
    FEATURE_CONTRACT_VERSION,
    RAW_USAGE_SCHEMA,
    SCHEMA_VERSION,
    DataValidationError,
    validate_dataframe,
)


def validate_and_filter_raw_data(
    df: pd.DataFrame,
    *,
    dataset_id: str = "raw_ingestion",
    strict_unexpected_columns: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate raw schema, detect type/range/duplicate violations, and isolate malformed rows."""
    required_cols = [
        "customer_id",
        "plan_tier",
        "contract_type",
        "tenure_months",
        "monthly_charges",
        "total_charges",
        "call_minutes_m1",
        "call_minutes_m3",
        "data_gb_m1",
        "data_gb_m3",
        "support_calls_m1",
    ]

    dq_report = validate_dataframe(
        df,
        schema_spec=RAW_USAGE_SCHEMA,
        dataset_id=dataset_id,
        strict_unexpected_columns=strict_unexpected_columns,
        require_unique_customer_id=False,
        required_columns_override=required_cols,
    )

    if dq_report["schema_errors"]:
        first_err = dq_report["schema_errors"][0]["message"]
        raise DataValidationError(f"Critical Schema Violation: {first_err}")

    if "customer_id" in df.columns and df["customer_id"].isnull().any():
        raise DataValidationError("Critical Schema Violation: Found null values in 'customer_id' column")

    invalid_indices = set(dq_report["invalid_row_indices"])
    df_clean = df.loc[~df.index.isin(invalid_indices)].copy()

    null_counts = {c: int(df[c].isnull().sum()) for c in required_cols if c in df.columns}
    malformed_count = dq_report["invalid_records"]

    report = {
        "dataset_id": dataset_id,
        "schema_version": SCHEMA_VERSION,
        "feature_contract_version": FEATURE_CONTRACT_VERSION,
        "validation_timestamp": dq_report["validation_timestamp"],
        "total_rows_received": dq_report["total_records"],
        "valid_rows_passed": len(df_clean),
        "malformed_rows_filtered": malformed_count,
        "duplicate_records": dq_report["duplicate_records"],
        "missing_value_pct": dq_report["missing_value_pct"],
        "invalid_value_pct": dq_report["invalid_value_pct"],
        "null_counts": null_counts,
        "column_results": dq_report["column_results"],
        "schema_validation": "PASSED",
        "status": "PASSED" if malformed_count == 0 else "PASSED_WITH_WARNINGS",
    }

    return df_clean, report


def clean_and_impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Clean optional non-critical columns using deterministic contract defaults (never batch medians)."""
    df_clean = df.copy()
    critical_fields = {
        name for name, spec in RAW_USAGE_SCHEMA.items() if spec.required and not spec.nullable
    }
    pii_and_id_fields = {"customer_id", "name", "phone", "email"}

    num_cols = df_clean.select_dtypes(include=["float64", "int64", "float32", "int32"]).columns
    for col in num_cols:
        if col in critical_fields or col in pii_and_id_fields:
            continue
        spec = RAW_USAGE_SCHEMA.get(col)
        if spec is not None and spec.dtype == "string":
            continue
        if col in df_clean.columns and df_clean[col].isnull().sum() > 0:
            df_clean[col] = df_clean[col].fillna(0.0)

    cat_cols = df_clean.select_dtypes(include=["object", "string"]).columns
    for col in cat_cols:
        if col in critical_fields or col in pii_and_id_fields:
            continue
        if col in df_clean.columns and df_clean[col].isnull().sum() > 0:
            df_clean[col] = df_clean[col].fillna("Unknown")

    return df_clean

