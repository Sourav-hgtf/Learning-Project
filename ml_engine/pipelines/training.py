"""Classification Training Pipeline (TICKET-201, TICKET-202, TICKET-203, TICKET-204, TASK 6).

Trains Logistic Regression baseline and candidate models (Random Forest, Gradient Boosting)
using stratified splits, centralized preprocessing fitted strictly on X_train, and SMOTE
applied strictly on the training partition.
"""

from datetime import datetime, timezone
import logging
from pathlib import Path
import platform
import subprocess
from typing import Any

import imblearn
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from ml_engine.config import (
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    SMOTE_SAMPLING_STRATEGY,
    TARGET_COL,
    TEST_SIZE,
)
from ml_engine.pipelines.evaluation import evaluate_classifier
from ml_engine.pipelines.preprocessing import (
    FittedPreprocessorBundle,
    build_preprocessor,
    validate_predictive_feature_columns,
)
from ml_engine.registry.model_registry import ModelRegistry, compute_file_sha256
from ml_engine.schema import (
    FEATURE_CONTRACT_VERSION,
    PREPROCESSING_VERSION,
    PROCESSED_FEATURE_SCHEMA,
    SCHEMA_VERSION,
    DataValidationError,
    validate_dataframe,
)

logger = logging.getLogger("telecom_churn.training")


def _get_git_commit_sha() -> str | None:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return None


def _get_dependency_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "imbalanced_learn": imblearn.__version__,
        "joblib": joblib.__version__,
    }


def train_churn_classification_pipeline(
    processed_data_path: str | Path | None = None,
    promote_best: bool = True,
    data_source: str = "synthetic",
    dataset_id: str | None = None,
    dataset_version: str | None = None,
    register_best: bool | None = None,
) -> dict[str, Any]:
    """Execute complete supervised training workflow with centralized preprocessing & traceability."""
    if processed_data_path is None:
        processed_data_path = PROCESSED_DATA_DIR / "customer_features.parquet"
    data_path = Path(processed_data_path)
    training_timestamp = datetime.now(timezone.utc).isoformat()
    resolved_dataset_id = dataset_id or f"training:{data_source}"
    dataset_checksum = compute_file_sha256(data_path) if data_path.exists() else None
    resolved_dataset_version = dataset_version or (
        f"sha256:{dataset_checksum[:12]}" if dataset_checksum else "untracked"
    )

    try:
        df = pd.read_parquet(data_path)
    except Exception as exc:
        logger.error("training_data_load_failed", extra={"dataset_id": resolved_dataset_id})
        raise DataValidationError(f"Failed to load training dataset '{data_path.name}'.") from exc

    # TASK 5 & 6: Validate training dataset against centralized schema before training
    validation_report = validate_dataframe(
        df,
        schema_spec=PROCESSED_FEATURE_SCHEMA,
        dataset_id=resolved_dataset_id,
        strict_unexpected_columns=False,
        require_unique_customer_id=True,
        require_target=True,
    )
    if validation_report["schema_errors"] or validation_report["invalid_records"] > 0:
        logger.warning(
            "training_validation_rejected",
            extra={
                "dataset_id": resolved_dataset_id,
                "invalid_records": validation_report["invalid_records"],
            },
        )
        raise DataValidationError(
            f"Training dataset failed schema validation (status={validation_report['overall_status']}, "
            f"invalid_records={validation_report['invalid_records']}, "
            f"schema_errors={validation_report['schema_errors']})."
        )

    # Explicitly exclude identifiers/PII/target and validate against MODEL_FEATURE_SET
    raw_feature_cols = [c for c in df.columns if c not in ["customer_id", "name", "phone", "email", TARGET_COL]]
    feature_cols = validate_predictive_feature_columns(raw_feature_cols)
    X = df[feature_cols]
    y = df[TARGET_COL].values

    # TASK 8.6: Hold out an untouched final test set BEFORE any model or threshold selection.
    # X_train_full (80%) is split into train (60% overall) and validation (20% overall) for model selection;
    # X_test (20% overall) is evaluated once after selection and final refit on X_train_full.
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.25, random_state=RANDOM_STATE, stratify=y_train_full
    )

    models_to_evaluate = {
        "Baseline_LogisticRegression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Candidate_RandomForest": RandomForestClassifier(n_estimators=100, max_depth=8, random_state=RANDOM_STATE),
        "Candidate_GradientBoosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=RANDOM_STATE),
    }

    registry = ModelRegistry()
    selection_metrics: dict[str, Any] = {}
    best_model_name = None
    best_score = -1.0

    for model_name, clf in models_to_evaluate.items():
        preprocessor = build_preprocessor(feature_cols)
        smote = SMOTE(sampling_strategy=SMOTE_SAMPLING_STRATEGY, random_state=RANDOM_STATE)

        # Imbalance-learn pipeline fits preprocessor & SMOTE ONLY on training fold
        val_pipeline = ImbPipeline([
            ("preprocessor", preprocessor),
            ("smote", smote),
            ("classifier", clf),
        ])
        val_pipeline.fit(X_train, y_train)

        # Model selection strictly on validation split (X_test remains untouched)
        y_val_pred = val_pipeline.predict(X_val)
        y_val_proba = val_pipeline.predict_proba(X_val)[:, 1]
        val_metrics = evaluate_classifier(y_val, y_val_pred, y_val_proba)
        selection_metrics[model_name] = val_metrics

        composite_score = 0.6 * val_metrics["recall"] + 0.4 * val_metrics["pr_auc"]
        if composite_score > best_score:
            best_score = composite_score
            best_model_name = model_name

    # Refit the selected winner (and evaluate candidates on untouched X_test for reporting)
    eval_results: dict[str, Any] = {}
    best_pipeline = None
    for model_name, clf in models_to_evaluate.items():
        final_preprocessor = build_preprocessor(feature_cols)
        final_smote = SMOTE(sampling_strategy=SMOTE_SAMPLING_STRATEGY, random_state=RANDOM_STATE)
        final_pipeline = ImbPipeline([
            ("preprocessor", final_preprocessor),
            ("smote", final_smote),
            ("classifier", clf),
        ])
        final_pipeline.fit(X_train_full, y_train_full)

        y_test_pred = final_pipeline.predict(X_test)
        y_test_proba = final_pipeline.predict_proba(X_test)[:, 1]
        eval_results[model_name] = evaluate_classifier(y_test, y_test_pred, y_test_proba)
        if model_name == best_model_name:
            best_pipeline = final_pipeline

    version_str = f"v{int(pd.Timestamp.now().timestamp())}"
    git_sha = _get_git_commit_sha()
    dep_versions = _get_dependency_versions()

    should_register = promote_best if register_best is None else register_best
    if should_register and best_pipeline is not None and best_model_name is not None:
        fitted_preprocessor = best_pipeline.named_steps["preprocessor"]
        preprocessor_bundle = FittedPreprocessorBundle(
            preprocessor=fitted_preprocessor,
            feature_names=tuple(feature_cols),
            preprocessing_version=PREPROCESSING_VERSION,
            schema_version=SCHEMA_VERSION,
            feature_contract_version=FEATURE_CONTRACT_VERSION,
        )
        registry.register_model(
            model=best_pipeline,
            model_name=best_model_name,
            version=version_str,
            metrics=eval_results[best_model_name],
            feature_names=feature_cols,
            hyperparameters={
                "random_state": RANDOM_STATE,
                "test_size": TEST_SIZE,
                "data_source": data_source,
            },
            promote=promote_best,
            schema_version=SCHEMA_VERSION,
            feature_contract_version=FEATURE_CONTRACT_VERSION,
            preprocessor=preprocessor_bundle,
            preprocessing_version=PREPROCESSING_VERSION,
            dataset_id=resolved_dataset_id,
            dataset_version=resolved_dataset_version,
            dataset_checksum=dataset_checksum,
            training_timestamp=training_timestamp,
            git_commit_sha=git_sha,
            dependency_versions=dep_versions,
        )

    logger.info(
        "training_completed",
        extra={
            "model_name": best_model_name,
            "model_version": version_str,
            "dataset_id": resolved_dataset_id,
            "schema_version": SCHEMA_VERSION,
            "feature_contract_version": FEATURE_CONTRACT_VERSION,
            "preprocessing_version": PREPROCESSING_VERSION,
        },
    )

    return {
        "status": "SUCCESS",
        "best_model_name": best_model_name,
        "registered_version": version_str if should_register else None,
        "promoted_version": version_str if promote_best else None,
        "data_source": data_source,
        "dataset_id": resolved_dataset_id,
        "dataset_version": resolved_dataset_version,
        "dataset_checksum": dataset_checksum,
        "schema_version": SCHEMA_VERSION,
        "feature_contract_version": FEATURE_CONTRACT_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "training_timestamp": training_timestamp,
        "git_commit_sha": git_sha,
        "dependency_versions": dep_versions,
        "selection_metrics_summary": selection_metrics,
        "metrics_summary": eval_results,
    }


if __name__ == "__main__":
    train_churn_classification_pipeline()
