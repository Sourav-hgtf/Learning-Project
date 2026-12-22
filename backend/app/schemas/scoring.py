"""Pydantic Schemas for Batch Scoring Job Triggers & Real-time Predictions (TASK 13)."""

from pydantic import BaseModel, Field


class ScoringJobTriggerRequest(BaseModel):
    job_type: str = "BATCH_SCORING"  # BATCH_SCORING or RETRAIN_AND_SCORE
    force_ingestion: bool = False


class ScoringJobResponse(BaseModel):
    job_id: str
    job_type: str
    status: str  # QUEUED, RUNNING, SUCCEEDED, PARTIAL_SUCCESS, FAILED
    started_at: str
    completed_at: str | None = None
    records_processed: int = 0
    records_succeeded: int = 0
    records_failed: int = 0
    scoring_run_id: str | None = None
    model_version: str | None = None
    message: str = ""


class PredictRequest(BaseModel):
    customer_id: str


class FeatureAttributionItem(BaseModel):
    feature_name: str
    display_name: str = ""
    feature_value: str | float | int = ""
    contribution: float
    impact: str = "Increase"  # "Increase" or "Decrease"
    direction: str = "INCREASES_CHURN"  # "INCREASES_CHURN" or "DECREASES_CHURN"
    effect: str = "Increases churn risk"  # "Increases churn risk" or "Reduces churn risk"
    category: str = "General"
    importance: float | None = None


class DetailedExplanation(BaseModel):
    explanation_status: str = "AVAILABLE"  # "AVAILABLE" or "UNAVAILABLE"
    base_value: float = 0.50
    top_positive_drivers: list[FeatureAttributionItem] = Field(default_factory=list)
    top_negative_drivers: list[FeatureAttributionItem] = Field(default_factory=list)
    all_drivers: list[FeatureAttributionItem] = Field(default_factory=list)
    summary: str = ""
    disclaimer: str = "Feature contribution explains the model's prediction; it does not prove causation."


class PredictResponse(BaseModel):
    prediction_id: str = ""
    customer_id: str
    churn_probability: float
    risk_tier: str
    confidence_score: float
    threshold: float = 0.50
    decision: str = "RETENTION_INTERVENTION_RECOMMENDED"
    decision_reason: str = ""
    model_name: str
    model_version: str
    scoring_run_id: str | None = None
    prediction_source: str = "STORED_SNAPSHOT"
    prediction_timestamp: str
    top_features: list[FeatureAttributionItem] = Field(default_factory=list)
    recommended_action: str = ""
    explanation: DetailedExplanation = Field(default_factory=DetailedExplanation)


class PredictionHistoryItem(BaseModel):
    prediction_id: str
    customer_id: str
    churn_probability: float
    prediction: int
    risk_tier: str
    confidence_score: float
    threshold: float = 0.50
    decision: str = "RETENTION_INTERVENTION_RECOMMENDED"
    decision_reason: str = ""
    model_name: str
    model_version: str
    prediction_timestamp: str
    recommended_action: str | None = None
    top_features: list[FeatureAttributionItem] = Field(default_factory=list)
    explanation: DetailedExplanation = Field(default_factory=DetailedExplanation)


class PredictionHistoryPaginatedResponse(BaseModel):
    items: list[PredictionHistoryItem]
    total: int
    page: int
    page_size: int
    total_pages: int


class ScoringRunSummary(BaseModel):
    run_id: str
    status: str
    model_name: str
    model_version: str
    schema_version: str | None = None
    feature_contract_version: str | None = None
    total_records: int
    successful_records: int
    failed_records: int
    error_summary: str | None = None
    triggered_by_user_id: str | None = None
    started_at: str | None = None
    completed_at: str | None = None


class ScoringRunListResponse(BaseModel):
    items: list[ScoringRunSummary]
    total: int
    page: int
    page_size: int
    total_pages: int


class CustomerPredictionSnapshotItem(BaseModel):
    snapshot_id: str
    scoring_run_id: str
    customer_id: str
    model_name: str
    model_version: str
    churn_probability: float | None = None
    risk_tier: str | None = None
    priority_score: float | None = None
    clv: float | None = None
    cluster_id: int | None = None
    threshold: float = 0.50
    status: str
    error_reason: str | None = None
    prediction_timestamp: str
    metadata: dict | None = None
    shap_explanation: list | dict | None = None
    recommendation: dict | None = None


class CustomerPredictionHistoryResponse(BaseModel):
    customer_id: str
    items: list[CustomerPredictionSnapshotItem]
    total: int
    page: int
    page_size: int
    total_pages: int

