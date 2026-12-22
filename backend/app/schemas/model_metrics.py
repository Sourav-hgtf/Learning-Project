"""Pydantic Schemas for Model Monitoring Endpoints."""

from typing import Optional
from pydantic import BaseModel


class ConfusionMatrixData(BaseModel):
    tn: int
    fp: int
    fn: int
    tp: int


class MetricRun(BaseModel):
    version: str
    model_name: str
    registered_at: str
    status: str
    evaluation_status: str = "EVALUATED"  # EVALUATED | NOT_EVALUATED
    evaluation_run_id: Optional[str] = None
    integrity_verified: bool = False
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1: Optional[float] = None
    roc_auc: Optional[float] = None
    pr_auc: Optional[float] = None
    confusion_matrix: Optional[ConfusionMatrixData] = None


class FeatureDriftItem(BaseModel):
    feature_name: str
    baseline_mean: float
    current_mean: float
    drift_score: float
    status: str  # STABLE / DRIFTING


class ModelMetricsResponse(BaseModel):
    current_model_version: Optional[str] = None
    promoted_model_name: Optional[str] = None
    registry_status: str = "HEALTHY"  # HEALTHY | INTEGRITY_FAILED | NO_ACTIVE_MODEL | REGISTRY_CORRUPTED
    integrity_verified: bool = False
    offline_evaluation: Optional[MetricRun] = None
    history: list[MetricRun]
    drift_report: list[FeatureDriftItem]
