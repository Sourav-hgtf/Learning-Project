"""Data Quality Monitoring and Input Validation API Endpoints (TASK 11)."""

from typing import Any
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.app.core.rate_limiter import rate_limit_read
from backend.app.core.rbac import UserContext, require_roles
from backend.app.db.session import get_db
from backend.app.services.data_quality import DataQualityEngine
from ml_engine.schema import get_schema_contract_metadata

router = APIRouter(dependencies=[Depends(rate_limit_read)])



class DataQualityIssueItem(BaseModel):
    field: str
    issue_type: str
    severity: str
    message: str
    value: Any = None


class CustomerValidationResponse(BaseModel):
    customer_id: str
    is_valid: bool
    has_critical_errors: bool
    can_proceed_to_inference: bool
    quality_score: float
    quality_status: str
    issues: list[DataQualityIssueItem] = []
    issue_count: int
    timestamp: str


class FieldIssueSummary(BaseModel):
    field: str
    issue_type: str
    severity: str
    affected_count: int
    sample_message: str


class ColumnValidationResult(BaseModel):
    column: str
    dtype: str
    required: bool
    nullable: bool
    missing_count: int
    invalid_count: int
    warning_count: int
    status: str
    message: str


class DataQualityReportResponse(BaseModel):
    dataset_id: str | None = None
    schema_version: str | None = None
    feature_contract_version: str | None = None
    validation_timestamp: str | None = None
    overall_quality_score: float
    quality_status: str
    total_records: int
    valid_records: int
    invalid_records: int
    duplicate_count: int
    missing_values_count: int
    missing_value_pct: float | None = None
    invalid_value_pct: float | None = None
    field_issues: list[FieldIssueSummary] = []
    column_results: list[ColumnValidationResult] = []
    timestamp: str
    alerts: list[dict[str, Any]] = []


class BatchValidationRequest(BaseModel):
    dataset_id: str = Field(default="api_batch", min_length=1, max_length=128)
    records: list[dict[str, Any]] = Field(..., min_length=1, max_length=5000)
    strict_unexpected_columns: bool = False


class BatchValidationReportResponse(BaseModel):
    dataset_id: str
    schema_version: str
    feature_contract_version: str
    validation_timestamp: str
    total_records: int
    valid_records: int
    invalid_records: int
    duplicate_records: int
    missing_value_pct: float
    invalid_value_pct: float
    schema_errors: list[dict[str, Any]] = []
    quality_warnings: list[dict[str, Any]] = []
    column_results: list[ColumnValidationResult] = []
    overall_status: str


@router.get("/data-quality/schema")
def get_data_quality_schema_contract(
    current_user: UserContext = Depends(require_roles(["Admin", "Analyst", "RetentionManager", "ModelManager", "Operations", "Viewer"])),
):
    """GET /api/v1/data-quality/schema — Return authoritative schema and feature contract versions."""
    return get_schema_contract_metadata()


@router.post("/data-quality/validate-batch", response_model=BatchValidationReportResponse)
def validate_batch_dataset(
    payload: BatchValidationRequest,
    current_user: UserContext = Depends(require_roles(["Admin", "Analyst", "RetentionManager", "ModelManager", "Operations"])),
):
    """POST /api/v1/data-quality/validate-batch — Validate a batch dataset against the schema contract without PII."""
    import pandas as pd

    df = pd.DataFrame(payload.records)
    engine = DataQualityEngine()
    report = engine.validate_dataset(
        df,
        dataset_id=payload.dataset_id,
        strict_unexpected_columns=payload.strict_unexpected_columns,
    )
    return BatchValidationReportResponse(**{k: v for k, v in report.items() if k != "invalid_row_indices"})


@router.get("/data-quality", response_model=DataQualityReportResponse)
@router.get("/monitoring/data-quality", response_model=DataQualityReportResponse)
def get_data_quality_report(
    current_user: UserContext = Depends(require_roles(["Admin", "Analyst", "RetentionManager", "ModelManager", "Operations", "Viewer"])),
):
    """GET /api/v1/data-quality — Return database-wide Data Quality audit and metrics."""
    engine = DataQualityEngine()
    report = engine.audit_database_quality()
    return DataQualityReportResponse(**report)


@router.post("/data-quality/validate", response_model=CustomerValidationResponse)
def validate_customer_data(
    payload: dict[str, Any],
    current_user: UserContext = Depends(require_roles(["Admin", "Analyst", "RetentionManager", "ModelManager", "Operations", "Viewer"])),
):
    """POST /api/v1/data-quality/validate — Validate customer input data without invoking model inference."""
    engine = DataQualityEngine()
    res = engine.validate_record(payload)
    return CustomerValidationResponse(**res)


@router.get("/data-quality/customer/{customer_id}", response_model=CustomerValidationResponse)
def get_customer_data_quality(
    customer_id: str,
    current_user: UserContext = Depends(require_roles(["Admin", "Analyst", "RetentionManager", "ModelManager", "Operations", "Viewer"])),
    db: Session = Depends(get_db),
):
    """GET /api/v1/data-quality/customer/{customer_id} — Check data quality score for a stored subscriber."""
    from backend.app.db.models.customer import Customer, CustomerScore
    from sqlalchemy import func

    cid_clean = customer_id.strip()
    cust = db.query(Customer).filter(func.lower(Customer.customer_id) == cid_clean.lower()).first()
    if not cust:
        cust = db.query(CustomerScore).filter(func.lower(CustomerScore.customer_id) == cid_clean.lower()).first()

    if not cust:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Customer record '{customer_id}' not found.",
        )

    row_dict = {col.name: getattr(cust, col.name) for col in cust.__table__.columns}
    engine = DataQualityEngine()
    res = engine.validate_record(row_dict)
    return CustomerValidationResponse(**res)

