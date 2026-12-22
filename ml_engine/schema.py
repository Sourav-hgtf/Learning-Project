"""Centralized Version-Controlled Data Schema & Feature Contract (TASK 5).

Single authoritative source of truth for:
  - Schema version and feature contract version
  - Required / optional fields, nullability, and expected data types
  - Customer identifier validation rules
  - Permitted categorical values and numeric range / business constraints
  - Reusable DataFrame validation with PII-safe structured reporting
  - Schema & feature contract compatibility verification
"""

from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import re
from typing import Any, Literal

import numpy as np
import pandas as pd

from ml_engine.config import (
    CATEGORICAL_FEATURES,
    DERIVED_FEATURES,
    MODEL_FEATURE_SET,
    NUMERICAL_FEATURES,
    TARGET_COL,
)

logger = logging.getLogger("telecom_churn.schema")

SCHEMA_VERSION = "2.0.0"
FEATURE_CONTRACT_VERSION = "2.0.0"
PREPROCESSING_VERSION = "1.0.0"

CUSTOMER_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_-]{1,63}$"
_CUSTOMER_ID_REGEX = re.compile(CUSTOMER_ID_PATTERN)
_SEMVER_REGEX = re.compile(r"^\d+\.\d+\.\d+$")


class SchemaCompatibilityError(ValueError):
    """Raised when dataset or model schema/feature contract versions are incompatible."""


class DataValidationError(ValueError):
    """Raised when critical schema or dataset validation checks fail."""


@dataclass(frozen=True)
class FieldSpec:
    """Declarative specification for a single dataset or feature column."""

    name: str
    dtype: Literal["string", "int", "float"]
    required: bool = True
    nullable: bool = False
    hard_min: float | None = 0.0
    hard_max: float | None = None
    min_value: float | None = 0.0
    max_value: float | None = None
    allowed_values: tuple[str, ...] | None = None
    pattern: str | None = None
    is_feature: bool = True
    is_pii: bool = False


PERMITTED_PLAN_TIERS = (
    "Prepaid Basic",
    "Prepaid Unlimited",
    "Postpaid Standard",
    "Postpaid Premium",
    "Basic",
    "Standard",
    "Premium",
    "Enterprise",
    "Gold",
    "No Internet",
    "Unknown",
)

PERMITTED_CONTRACT_TYPES = (
    "Month-to-Month",
    "Month-to-month",
    "One Year",
    "One year",
    "1-Year",
    "Two Year",
    "Two year",
    "2-Year",
    "Unknown",
)

PERMITTED_PAYMENT_METHODS = (
    "Auto-Debit",
    "UPI",
    "UPI/Credit Card",
    "Credit Card",
    "Credit card (automatic)",
    "Bank Transfer",
    "Bank transfer (automatic)",
    "Electronic Check",
    "Electronic check",
    "Mailed Check",
    "Mailed check",
    "Net Banking",
    "Unknown",
)

PERMITTED_REGIONS = (
    "North",
    "South",
    "East",
    "West",
    "Central",
    "Unknown",
)

PERMITTED_TENURE_BUCKETS = (
    "0-12m",
    "12-24m",
    "24-48m",
    "48m+",
    "1-2yr",
    "Unknown",
)


RAW_USAGE_SCHEMA: dict[str, FieldSpec] = {
    "customer_id": FieldSpec(
        name="customer_id",
        dtype="string",
        required=True,
        nullable=False,
        hard_min=None,
        min_value=None,
        pattern=CUSTOMER_ID_PATTERN,
        is_feature=False,
    ),
    "name": FieldSpec(name="name", dtype="string", required=False, nullable=True, hard_min=None, min_value=None, is_feature=False, is_pii=True),
    "phone": FieldSpec(name="phone", dtype="string", required=False, nullable=True, hard_min=None, min_value=None, is_feature=False, is_pii=True),
    "email": FieldSpec(name="email", dtype="string", required=False, nullable=True, hard_min=None, min_value=None, is_feature=False, is_pii=True),
    "region": FieldSpec(name="region", dtype="string", required=False, nullable=True, hard_min=None, min_value=None, allowed_values=PERMITTED_REGIONS),
    "plan_tier": FieldSpec(name="plan_tier", dtype="string", required=True, nullable=False, hard_min=None, min_value=None, allowed_values=PERMITTED_PLAN_TIERS),
    "contract_type": FieldSpec(name="contract_type", dtype="string", required=True, nullable=False, hard_min=None, min_value=None, allowed_values=PERMITTED_CONTRACT_TYPES),
    "payment_method": FieldSpec(name="payment_method", dtype="string", required=False, nullable=True, hard_min=None, min_value=None, allowed_values=PERMITTED_PAYMENT_METHODS),
    "tenure_months": FieldSpec(name="tenure_months", dtype="float", required=True, nullable=False, hard_min=0.0, hard_max=240.0, min_value=0.0, max_value=120.0),
    "monthly_charges": FieldSpec(name="monthly_charges", dtype="float", required=True, nullable=False, hard_min=0.0, hard_max=100000.0, min_value=0.0, max_value=10000.0),
    "total_charges": FieldSpec(name="total_charges", dtype="float", required=True, nullable=False, hard_min=0.0, hard_max=10000000.0, min_value=0.0, max_value=1000000.0),
    "call_minutes_m1": FieldSpec(name="call_minutes_m1", dtype="float", required=True, nullable=False, hard_min=0.0, min_value=0.0),
    "call_minutes_m2": FieldSpec(name="call_minutes_m2", dtype="float", required=False, nullable=True, hard_min=0.0, min_value=0.0),
    "call_minutes_m3": FieldSpec(name="call_minutes_m3", dtype="float", required=True, nullable=False, hard_min=0.0, min_value=0.0),
    "data_gb_m1": FieldSpec(name="data_gb_m1", dtype="float", required=True, nullable=False, hard_min=0.0, min_value=0.0),
    "data_gb_m2": FieldSpec(name="data_gb_m2", dtype="float", required=False, nullable=True, hard_min=0.0, min_value=0.0),
    "data_gb_m3": FieldSpec(name="data_gb_m3", dtype="float", required=True, nullable=False, hard_min=0.0, min_value=0.0),
    "recharge_count_m1": FieldSpec(name="recharge_count_m1", dtype="float", required=False, nullable=True, hard_min=0.0, min_value=0.0),
    "recharge_count_m2": FieldSpec(name="recharge_count_m2", dtype="float", required=False, nullable=True, hard_min=0.0, min_value=0.0),
    "recharge_count_m3": FieldSpec(name="recharge_count_m3", dtype="float", required=False, nullable=True, hard_min=0.0, min_value=0.0),
    "support_calls_m1": FieldSpec(name="support_calls_m1", dtype="float", required=True, nullable=False, hard_min=0.0, min_value=0.0),
    "support_calls_m2": FieldSpec(name="support_calls_m2", dtype="float", required=False, nullable=True, hard_min=0.0, min_value=0.0),
    "support_calls_m3": FieldSpec(name="support_calls_m3", dtype="float", required=False, nullable=True, hard_min=0.0, min_value=0.0),
    TARGET_COL: FieldSpec(name=TARGET_COL, dtype="int", required=False, nullable=True, hard_min=0.0, hard_max=1.0, min_value=0.0, max_value=1.0, is_feature=False),
}

DERIVED_FEATURE_SCHEMA: dict[str, FieldSpec] = {
    "usage_drop_call_pct": FieldSpec(name="usage_drop_call_pct", dtype="float", required=True, nullable=False, hard_min=-1.0, hard_max=1.0, min_value=-1.0, max_value=1.0),
    "usage_drop_data_pct": FieldSpec(name="usage_drop_data_pct", dtype="float", required=True, nullable=False, hard_min=-1.0, hard_max=1.0, min_value=-1.0, max_value=1.0),
    "support_call_trend": FieldSpec(name="support_call_trend", dtype="float", required=True, nullable=False, hard_min=-1000.0, hard_max=1000.0, min_value=-100.0, max_value=100.0),
    "avg_monthly_recharges": FieldSpec(name="avg_monthly_recharges", dtype="float", required=True, nullable=False, hard_min=0.0, min_value=0.0),
    "tenure_bucket": FieldSpec(name="tenure_bucket", dtype="string", required=True, nullable=False, hard_min=None, min_value=None, allowed_values=PERMITTED_TENURE_BUCKETS),
}

PROCESSED_FEATURE_SCHEMA: dict[str, FieldSpec] = {
    **RAW_USAGE_SCHEMA,
    **DERIVED_FEATURE_SCHEMA,
}

NUMERIC_FEATURE_SET = set(NUMERICAL_FEATURES) | {f for f in DERIVED_FEATURES if f != "tenure_bucket"}
CATEGORICAL_FEATURE_SET = set(CATEGORICAL_FEATURES) | {"tenure_bucket"}


def get_schema_contract_metadata() -> dict[str, Any]:
    """Return versioned schema and feature contract metadata."""
    return {
        "schema_version": SCHEMA_VERSION,
        "feature_contract_version": FEATURE_CONTRACT_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "categorical_features": list(CATEGORICAL_FEATURES),
        "numerical_features": list(NUMERICAL_FEATURES),
        "derived_features": list(DERIVED_FEATURES),
        "model_feature_set": list(MODEL_FEATURE_SET),
        "customer_id_pattern": CUSTOMER_ID_PATTERN,
    }


def check_schema_compatibility(
    schema_version: str | None,
    feature_contract_version: str | None = None,
    expected_features: list[str] | tuple[str, ...] | None = None,
    *,
    allow_legacy_unversioned: bool = False,
) -> tuple[bool, str]:
    """Check whether a dataset/model schema and feature contract are compatible with current runtime.

    By default (allow_legacy_unversioned=False), missing, None, empty, or malformed
    schema_version / feature_contract_version metadata fails closed.
    """
    current_major = SCHEMA_VERSION.split(".")[0]
    current_fc_major = FEATURE_CONTRACT_VERSION.split(".")[0]

    def _validate_semver(val: str | None, label: str, expected_major: str) -> tuple[bool, str]:
        if val is None or not isinstance(val, str) or not val.strip():
            if allow_legacy_unversioned:
                return True, ""
            return (
                False,
                f"Missing or empty {label}; unversioned legacy models are not permitted.",
            )
        norm = val.strip()
        if not _SEMVER_REGEX.match(norm):
            return (
                False,
                f"Malformed {label} '{val}'; expected semantic version MAJOR.MINOR.PATCH.",
            )
        if norm.split(".")[0] != expected_major:
            return (
                False,
                f"Incompatible {label} major version '{norm}' (expected {expected_major}.x).",
            )
        return True, ""

    ok_schema, msg_schema = _validate_semver(schema_version, "schema_version", current_major)
    if not ok_schema:
        return False, msg_schema

    ok_fc, msg_fc = _validate_semver(
        feature_contract_version, "feature_contract_version", current_fc_major
    )
    if not ok_fc:
        return False, msg_fc

    if expected_features is not None:
        if len(expected_features) == 0:
            return False, "Model feature contract is empty."
        unknown = [f for f in expected_features if f not in PROCESSED_FEATURE_SCHEMA]
        if unknown:
            return False, f"Model feature contract contains unknown features: {unknown}"

    return True, "compatible"


def check_preprocessing_compatibility(
    preprocessing_version: str | None,
    *,
    allow_legacy_unversioned: bool = False,
) -> tuple[bool, str]:
    """Check whether a preprocessing artifact version is compatible with the active runtime."""
    current_major = PREPROCESSING_VERSION.split(".")[0]
    if preprocessing_version is None or not isinstance(preprocessing_version, str) or not preprocessing_version.strip():
        if allow_legacy_unversioned:
            return True, ""
        return (
            False,
            "Missing or empty preprocessing_version; unversioned preprocessing artifacts are not permitted.",
        )
    norm = preprocessing_version.strip()
    if not _SEMVER_REGEX.match(norm):
        return (
            False,
            f"Malformed preprocessing_version '{preprocessing_version}'; expected semantic version MAJOR.MINOR.PATCH.",
        )
    if norm.split(".")[0] != current_major:
        return (
            False,
            f"Incompatible preprocessing_version '{norm}' (major version {norm.split('.')[0]} != {current_major}).",
        )
    return True, ""


def is_valid_customer_id(value: Any) -> bool:
    """Validate customer identifier format without exposing PII."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return False
    cid = str(value).strip()
    return bool(cid and _CUSTOMER_ID_REGEX.match(cid))


def validate_dataframe(
    df: pd.DataFrame,
    schema_spec: dict[str, FieldSpec] = PROCESSED_FEATURE_SCHEMA,
    *,
    dataset_id: str = "dataset",
    strict_unexpected_columns: bool = False,
    require_unique_customer_id: bool = True,
    require_target: bool = False,
    required_columns_override: list[str] | None = None,
) -> dict[str, Any]:
    """Validate a DataFrame against the authoritative schema contract.

    Returns a structured, PII-safe data quality report with schema_errors,
    quality_warnings, column_results, row-level validity mask, and summary metrics.
    """
    now_iso = datetime.now(timezone.utc).isoformat()
    if not isinstance(df, pd.DataFrame):
        raise DataValidationError("Input dataset must be a pandas DataFrame.")

    schema_errors: list[dict[str, Any]] = []
    quality_warnings: list[dict[str, Any]] = []

    required_cols = (
        list(required_columns_override)
        if required_columns_override is not None
        else [name for name, spec in schema_spec.items() if spec.required]
    )
    if require_target and TARGET_COL not in required_cols:
        required_cols.append(TARGET_COL)

    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        schema_errors.append(
            {
                "type": "missing_required_columns",
                "columns": missing_cols,
                "message": f"Missing required columns: {missing_cols}",
            }
        )

    unexpected_cols = [c for c in df.columns if c not in schema_spec]
    if unexpected_cols:
        entry = {
            "type": "unexpected_columns",
            "columns": unexpected_cols,
            "message": f"Unexpected columns not in schema contract v{SCHEMA_VERSION}: {unexpected_cols}",
        }
        if strict_unexpected_columns:
            schema_errors.append(entry)
        else:
            quality_warnings.append(entry)

    total_records = len(df)
    if schema_errors:
        report = {
            "dataset_id": dataset_id,
            "schema_version": SCHEMA_VERSION,
            "feature_contract_version": FEATURE_CONTRACT_VERSION,
            "validation_timestamp": now_iso,
            "total_records": total_records,
            "valid_records": 0,
            "invalid_records": total_records,
            "duplicate_records": 0,
            "missing_value_pct": 100.0 if total_records > 0 else 0.0,
            "invalid_value_pct": 100.0 if total_records > 0 else 0.0,
            "schema_errors": schema_errors,
            "quality_warnings": quality_warnings,
            "column_results": [],
            "invalid_row_indices": list(range(total_records)),
            "overall_status": "FAILED",
        }
        logger.warning(
            "schema_validation_failed",
            extra={
                "dataset_id": dataset_id,
                "schema_version": SCHEMA_VERSION,
                "error_count": len(schema_errors),
            },
        )
        return report

    if total_records == 0:
        return {
            "dataset_id": dataset_id,
            "schema_version": SCHEMA_VERSION,
            "feature_contract_version": FEATURE_CONTRACT_VERSION,
            "validation_timestamp": now_iso,
            "total_records": 0,
            "valid_records": 0,
            "invalid_records": 0,
            "duplicate_records": 0,
            "missing_value_pct": 0.0,
            "invalid_value_pct": 0.0,
            "schema_errors": [],
            "quality_warnings": quality_warnings,
            "column_results": [],
            "invalid_row_indices": [],
            "overall_status": "PASSED_WITH_WARNINGS" if quality_warnings else "PASSED",
        }

    row_critical_invalid = pd.Series(False, index=df.index)
    column_results: list[dict[str, Any]] = []
    total_missing_cells = 0
    total_invalid_cells = 0
    checked_cols = [c for c in df.columns if c in schema_spec]

    # Duplicate customer_id check
    duplicate_records = 0
    if "customer_id" in df.columns:
        cid_norm = df["customer_id"].astype(str).str.strip()
        dup_mask = df["customer_id"].notna() & cid_norm.duplicated(keep="first")
        duplicate_records = int(dup_mask.sum())
        if duplicate_records > 0:
            msg = f"Detected {duplicate_records} duplicate customer_id record(s)."
            if require_unique_customer_id:
                row_critical_invalid |= dup_mask
            quality_warnings.append({"type": "duplicate_customer_id", "count": duplicate_records, "message": msg})

    for col in checked_cols:
        spec = schema_spec[col]
        series = df[col]
        null_mask = series.isna()
        if series.dtype == object or str(series.dtype) == "string":
            null_mask = null_mask | (series.astype(str).str.strip() == "")

        missing_count = int(null_mask.sum())
        total_missing_cells += missing_count

        invalid_mask = pd.Series(False, index=df.index)
        warning_mask = pd.Series(False, index=df.index)
        col_messages: list[str] = []

        is_req = spec.required or (require_target and col == TARGET_COL) or (col in required_cols)
        if not spec.nullable and is_req and missing_count > 0:
            invalid_mask |= null_mask
            col_messages.append(f"{missing_count} missing/null value(s) in non-nullable field")

        non_null = series[~null_mask]
        if len(non_null) > 0:
            if spec.dtype in ("float", "int"):
                coerced = pd.to_numeric(non_null, errors="coerce")
                type_bad = coerced.isna()
                if type_bad.any():
                    bad_idx = non_null.index[type_bad]
                    invalid_mask.loc[bad_idx] = True
                    col_messages.append(f"{int(type_bad.sum())} non-numeric value(s)")

                valid_num = coerced[~type_bad]
                if len(valid_num) > 0:
                    arr = valid_num.to_numpy(dtype=float)
                    inf_bad = ~np.isfinite(arr)
                    if inf_bad.any():
                        invalid_mask.loc[valid_num.index[inf_bad]] = True
                        col_messages.append(f"{int(inf_bad.sum())} NaN/Inf value(s)")

                    finite_num = valid_num[~inf_bad]
                    if spec.hard_min is not None:
                        hard_low = finite_num < spec.hard_min
                        if hard_low.any():
                            invalid_mask.loc[finite_num.index[hard_low]] = True
                            col_messages.append(f"{int(hard_low.sum())} value(s) below hard minimum {spec.hard_min}")

                    if spec.hard_max is not None:
                        hard_high = finite_num > spec.hard_max
                        if hard_high.any():
                            invalid_mask.loc[finite_num.index[hard_high]] = True
                            col_messages.append(f"{int(hard_high.sum())} value(s) above hard maximum {spec.hard_max}")

                    if spec.min_value is not None:
                        soft_low = finite_num < spec.min_value
                        if soft_low.any():
                            warning_mask.loc[finite_num.index[soft_low]] = True
                    if spec.max_value is not None:
                        soft_high = finite_num > spec.max_value
                        if soft_high.any():
                            warning_mask.loc[finite_num.index[soft_high]] = True

            elif spec.dtype == "string":
                str_vals = non_null.astype(str).str.strip()
                if spec.pattern:
                    pat_bad = ~str_vals.str.match(spec.pattern)
                    if pat_bad.any():
                        invalid_mask.loc[non_null.index[pat_bad]] = True
                        col_messages.append(f"{int(pat_bad.sum())} value(s) failed format validation")

                if spec.allowed_values:
                    allowed_lower = {v.lower() for v in spec.allowed_values}
                    cat_bad = ~str_vals.str.lower().isin(allowed_lower)
                    if cat_bad.any():
                        warning_mask.loc[non_null.index[cat_bad]] = True
                        col_messages.append(f"{int(cat_bad.sum())} unrecognized category value(s)")

        col_invalid_count = int(invalid_mask.sum())
        col_warning_count = int(warning_mask.sum())
        total_invalid_cells += col_invalid_count
        row_critical_invalid |= invalid_mask

        col_status = "FAILED" if col_invalid_count > 0 else ("WARNING" if col_warning_count > 0 else "PASSED")
        column_results.append(
            {
                "column": col,
                "dtype": spec.dtype,
                "required": is_req,
                "nullable": spec.nullable,
                "missing_count": missing_count,
                "invalid_count": col_invalid_count,
                "warning_count": col_warning_count,
                "status": col_status,
                "message": "; ".join(col_messages) if col_messages else "Valid",
            }
        )

    invalid_records = int(row_critical_invalid.sum())
    valid_records = total_records - invalid_records
    total_cells = max(1, total_records * max(1, len(checked_cols)))
    missing_value_pct = round((total_missing_cells / total_cells) * 100.0, 2)
    invalid_value_pct = round((total_invalid_cells / total_cells) * 100.0, 2)

    has_warnings = bool(quality_warnings) or any(c["warning_count"] > 0 for c in column_results)
    if invalid_records > 0:
        overall_status = "PASSED_WITH_WARNINGS" if valid_records > 0 else "FAILED"
    elif has_warnings:
        overall_status = "PASSED_WITH_WARNINGS"
    else:
        overall_status = "PASSED"

    # Log strictly non-PII summary statistics
    logger.info(
        "dataset_validation_completed",
        extra={
            "dataset_id": dataset_id,
            "schema_version": SCHEMA_VERSION,
            "total_records": total_records,
            "valid_records": valid_records,
            "invalid_records": invalid_records,
            "duplicate_records": duplicate_records,
            "overall_status": overall_status,
        },
    )

    return {
        "dataset_id": dataset_id,
        "schema_version": SCHEMA_VERSION,
        "feature_contract_version": FEATURE_CONTRACT_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "validation_timestamp": now_iso,
        "total_records": total_records,
        "valid_records": valid_records,
        "invalid_records": invalid_records,
        "duplicate_records": duplicate_records,
        "missing_value_pct": missing_value_pct,
        "invalid_value_pct": invalid_value_pct,
        "schema_errors": schema_errors,
        "quality_warnings": quality_warnings,
        "column_results": column_results,
        "invalid_row_indices": list(df.index[row_critical_invalid]),
        "overall_status": overall_status,
    }
