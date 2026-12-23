"""Dedicated Production ML Inference Service.

Strictly separated from model training, evaluation, and customer segmentation.
Responsibilities:
  - Resolve the authoritative active production model from ModelRegistry
  - Verify SHA-256 artifact integrity before loading
  - Validate expected feature names, column ordering, data types, and invalid values
  - Execute predict_proba() safely and return probabilities with exact model version
  - Never trigger or fall back to model training
"""

from dataclasses import dataclass, field
import logging
from typing import Any

import numpy as np
import pandas as pd

from ml_engine.config import MODEL_REGISTRY_DIR
from ml_engine.pipelines.preprocessing import FittedPreprocessorBundle
from ml_engine.registry.model_registry import (
    ModelNotFoundError,
    ModelRegistry,
    RegistryCorruptedError,
    model_requires_separate_preprocessor,
)
from ml_engine.schema import (
    CATEGORICAL_FEATURE_SET,
    NUMERIC_FEATURE_SET,
    PROCESSED_FEATURE_SCHEMA,
    DataValidationError,
    check_preprocessing_compatibility,
    check_schema_compatibility,
)

logger = logging.getLogger("telecom_churn.inference")


class InferenceServiceError(Exception):
    """Base error for controlled production inference failures."""


class ModelUnavailableError(InferenceServiceError):
    """Raised when no approved production model is available."""


class ModelIntegrityError(InferenceServiceError):
    """Raised when model artifact integrity verification or loading fails."""


class FeatureSchemaError(InferenceServiceError):
    """Raised when input features violate the model's expected schema or types."""


class PreprocessingCompatibilityError(FeatureSchemaError):
    """Raised when a model's preprocessing artifact or version is incompatible."""


class PredictionExecutionError(InferenceServiceError):
    """Raised when model inference fails during predict_proba execution."""


@dataclass(frozen=True)
class LoadedModelHandle:
    """Immutable snapshot of a verified production model pinned for a request or batch run."""

    model: Any
    model_name: str
    model_version: str
    lifecycle_stage: str
    feature_names: tuple[str, ...]
    metadata: dict[str, Any]
    preprocessor: Any | None = None


@dataclass
class SingleInferenceResult:
    churn_probability: float
    model_name: str
    model_version: str


@dataclass
class BatchInferenceResult:
    model_name: str
    model_version: str
    probabilities: dict[int, float]
    processed_count: int
    succeeded_count: int
    failed_count: int
    failed_records: list[dict[str, str]] = field(default_factory=list)


class ProductionInferenceService:
    """Authoritative production inference service (no training or fallback logic)."""

    def __init__(self, registry: ModelRegistry | None = None):
        self._registry = registry

    def _get_registry(self) -> ModelRegistry:
        return self._registry if self._registry is not None else ModelRegistry()

    def load_production_model(self, version: str | None = None) -> LoadedModelHandle:
        """Load and integrity-verify the active production (or pinned) model."""
        registry = self._get_registry()
        try:
            if version is None:
                model_info = registry.get_active_model_info()
                resolved_version = model_info["version"]
            else:
                _, model_info = registry.get_model(version=version)
                resolved_version = model_info["version"]
        except ModelNotFoundError as exc:
            raise ModelUnavailableError(f"No active production model is available: {exc}") from exc
        except RegistryCorruptedError as exc:
            raise ModelIntegrityError(f"Model registry metadata is corrupted: {exc}") from exc
        except FileNotFoundError as exc:
            raise ModelIntegrityError("Production model artifact is missing.") from exc

        lifecycle_stage = registry.resolve_lifecycle_stage(model_info)
        if version is None and lifecycle_stage != "PRODUCTION":
            raise ModelUnavailableError(
                f"Active model '{resolved_version}' is in stage '{lifecycle_stage}', not PRODUCTION."
            )

        if not registry.verify_integrity(resolved_version):
            raise ModelIntegrityError(
                f"Artifact integrity verification failed for model version '{resolved_version}'."
            )

        feature_names = model_info.get("feature_names")
        if not isinstance(feature_names, list) or not feature_names or not all(
            isinstance(f, str) and f.strip() for f in feature_names
        ):
            raise FeatureSchemaError(
                f"Model '{resolved_version}' has an invalid or missing feature schema."
            )

        is_compat, compat_msg = check_schema_compatibility(
            schema_version=model_info.get("schema_version"),
            feature_contract_version=model_info.get("feature_contract_version"),
            expected_features=feature_names,
            allow_legacy_unversioned=False,
        )
        if not is_compat:
            logger.warning(
                "inference_schema_incompatible",
                extra={"model_version": resolved_version},
            )
            raise FeatureSchemaError(
                f"Model '{resolved_version}' schema/feature contract is incompatible: {compat_msg}"
            )

        if "preprocessing_version" in model_info or model_info.get("preprocessor_path"):
            prep_ok, prep_msg = check_preprocessing_compatibility(
                model_info.get("preprocessing_version"),
                allow_legacy_unversioned=False,
            )
            if not prep_ok:
                logger.warning(
                    "inference_preprocessing_incompatible",
                    extra={"model_version": resolved_version},
                )
                raise PreprocessingCompatibilityError(
                    f"Model '{resolved_version}' preprocessing version is incompatible: {prep_msg}"
                )

        try:
            model, _ = registry.get_model(version=resolved_version)
            preprocessor, _ = registry.get_preprocessor(version=resolved_version)
        except (FileNotFoundError, RegistryCorruptedError) as exc:
            raise ModelIntegrityError(f"Unable to load verified model artifact '{resolved_version}'.") from exc
        except Exception as exc:
            raise PredictionExecutionError(
                f"Failed to deserialize production model '{resolved_version}'."
            ) from exc

        is_isolated_test_registry = registry.registry_dir.resolve() != MODEL_REGISTRY_DIR.resolve() if hasattr(registry, "registry_dir") else False
        if preprocessor is None and model_requires_separate_preprocessor(model, allow_dummy_double=is_isolated_test_registry):
            raise PreprocessingCompatibilityError(
                f"Standalone model '{resolved_version}' requires a persisted fitted preprocessing artifact."
            )

        if isinstance(preprocessor, FittedPreprocessorBundle):
            try:
                preprocessor.validate_compatibility(allow_legacy_unversioned=False)
            except DataValidationError as exc:
                raise PreprocessingCompatibilityError(str(exc)) from exc
            if tuple(preprocessor.feature_names) != tuple(feature_names):
                raise PreprocessingCompatibilityError(
                    f"Model '{resolved_version}' preprocessor feature contract does not match model features."
                )

        if not hasattr(model, "predict_proba"):
            raise PredictionExecutionError(
                f"Loaded model '{resolved_version}' does not support probability inference."
            )

        return LoadedModelHandle(
            model=model,
            model_name=str(model_info["model_name"]),
            model_version=str(resolved_version),
            lifecycle_stage=lifecycle_stage,
            feature_names=tuple(feature_names),
            metadata=model_info,
            preprocessor=preprocessor,
        )

    def validate_features(
        self,
        data: pd.DataFrame | dict[str, Any],
        expected_features: tuple[str, ...] | list[str],
        strict_unexpected_columns: bool = False,
        strict_column_order: bool = False,
    ) -> pd.DataFrame:
        """Validate presence, order, types, bounds, and non-null/finite values of model input features."""
        if isinstance(data, dict):
            df = pd.DataFrame([data])
        elif isinstance(data, pd.DataFrame):
            df = data.copy()
        else:
            raise FeatureSchemaError("Input features must be a DataFrame or mapping.")

        if df.empty:
            raise FeatureSchemaError("Input feature dataset is empty.")

        if df.columns.duplicated().any():
            dups = [str(c) for c in df.columns[df.columns.duplicated()].unique()]
            raise FeatureSchemaError(f"Duplicate feature columns are not permitted: {dups}")

        expected = list(expected_features)
        if strict_unexpected_columns:
            unexpected_cols = [col for col in df.columns if col not in expected]
            if unexpected_cols:
                raise FeatureSchemaError(f"Unexpected input feature columns: {unexpected_cols}")

        missing_cols = [col for col in expected if col not in df.columns]
        if missing_cols:
            raise FeatureSchemaError(
                f"Missing required model features: {missing_cols}"
            )

        if strict_column_order and isinstance(data, pd.DataFrame):
            relevant_cols = [col for col in df.columns if col in expected]
            if relevant_cols != expected:
                raise FeatureSchemaError(
                    "Input feature column order does not match the expected model feature contract."
                )

        # Enforce exact column order expected by the trained model
        ordered = df[expected].copy()

        for col in expected:
            series = ordered[col]
            if series.isna().any():
                raise FeatureSchemaError(f"Feature '{col}' contains missing or null values.")

            spec = PROCESSED_FEATURE_SCHEMA.get(col)
            if col in NUMERIC_FEATURE_SET or (spec and spec.dtype in ("float", "int")):
                numeric_series = pd.to_numeric(series, errors="coerce")
                if numeric_series.isna().any():
                    raise FeatureSchemaError(f"Numeric feature '{col}' contains non-numeric values.")
                arr = numeric_series.to_numpy(dtype=float)
                if not np.isfinite(arr).all():
                    raise FeatureSchemaError(f"Numeric feature '{col}' contains non-finite values.")
                if spec and spec.hard_min is not None and (arr < spec.hard_min).any():
                    raise FeatureSchemaError(f"Numeric feature '{col}' is below minimum allowed value ({spec.hard_min}).")
                if spec and spec.hard_max is not None and (arr > spec.hard_max).any():
                    raise FeatureSchemaError(f"Numeric feature '{col}' exceeds maximum allowed value ({spec.hard_max}).")
                ordered[col] = numeric_series.astype(float)
            elif col in CATEGORICAL_FEATURE_SET or (spec and spec.dtype == "string"):
                str_series = series.astype(str).str.strip()
                if (str_series == "").any():
                    raise FeatureSchemaError(f"Categorical feature '{col}' contains empty values.")
                ordered[col] = str_series

        return ordered

    def _prepare_model_input(self, X: pd.DataFrame, handle: LoadedModelHandle) -> Any:
        """Apply standalone persisted preprocessor when model is not an end-to-end Pipeline."""
        if handle.preprocessor is None or hasattr(handle.model, "named_steps"):
            return X
        try:
            if isinstance(handle.preprocessor, FittedPreprocessorBundle):
                return handle.preprocessor.transform(X, strict_column_order=True)
            return handle.preprocessor.transform(X)
        except Exception as exc:
            logger.error(
                "inference_preprocessing_failed",
                extra={"model_version": handle.model_version, "error_type": type(exc).__name__},
            )
            raise FeatureSchemaError(f"Inference preprocessing failed: {exc}") from exc

    def predict_single(
        self,
        features: dict[str, Any] | pd.DataFrame,
        model_handle: LoadedModelHandle | None = None,
        strict_column_order: bool = False,
    ) -> SingleInferenceResult:
        """Validate features and execute single-record probability inference."""
        handle = model_handle or self.load_production_model()
        X = self.validate_features(
            features,
            handle.feature_names,
            strict_column_order=strict_column_order,
        )
        if len(X) != 1:
            raise FeatureSchemaError("predict_single expects exactly one input record.")

        model_input = self._prepare_model_input(X, handle)
        try:
            probs = handle.model.predict_proba(model_input)[:, 1]
            prob = float(probs[0])
        except Exception as exc:
            raise PredictionExecutionError(
                f"Model '{handle.model_version}' failed during probability inference."
            ) from exc

        if not np.isfinite(prob) or prob < 0.0 or prob > 1.0:
            raise PredictionExecutionError(
                f"Model '{handle.model_version}' returned an invalid probability value."
            )

        return SingleInferenceResult(
            churn_probability=prob,
            model_name=handle.model_name,
            model_version=handle.model_version,
        )

    def predict_batch(
        self,
        df: pd.DataFrame,
        model_handle: LoadedModelHandle | None = None,
        id_column: str = "customer_id",
    ) -> BatchInferenceResult:
        """Run batch inference using one pinned model version, isolating invalid rows."""
        if not isinstance(df, pd.DataFrame) or df.empty:
            raise FeatureSchemaError("Batch scoring input DataFrame is empty.")

        handle = model_handle or self.load_production_model()

        # Table-level schema check: missing columns must fail the batch immediately
        missing_cols = [col for col in handle.feature_names if col not in df.columns]
        if missing_cols:
            raise FeatureSchemaError(f"Batch input is missing required model features: {missing_cols}")

        valid_indices: list[int] = []
        valid_rows: list[pd.DataFrame] = []
        failed_records: list[dict[str, str]] = []

        for idx, row in df.iterrows():
            record_id = str(row.get(id_column, idx))
            row_df = pd.DataFrame([row])
            try:
                validated = self.validate_features(row_df, handle.feature_names)
                valid_indices.append(idx)
                valid_rows.append(validated)
            except FeatureSchemaError as exc:
                failed_records.append({"record_id": record_id, "reason": str(exc)})

        probabilities: dict[int, float] = {}
        if valid_rows:
            X_valid = pd.concat(valid_rows, ignore_index=True)
            model_input = self._prepare_model_input(X_valid, handle)
            try:
                raw_probs = handle.model.predict_proba(model_input)[:, 1]
            except Exception as exc:
                raise PredictionExecutionError(
                    f"Model '{handle.model_version}' failed during batch inference."
                ) from exc

            for pos, orig_idx in enumerate(valid_indices):
                prob = float(raw_probs[pos])
                if not np.isfinite(prob) or prob < 0.0 or prob > 1.0:
                    failed_records.append(
                        {
                            "record_id": str(df.loc[orig_idx].get(id_column, orig_idx)),
                            "reason": "Model returned invalid probability.",
                        }
                    )
                else:
                    probabilities[orig_idx] = prob

        return BatchInferenceResult(
            model_name=handle.model_name,
            model_version=handle.model_version,
            probabilities=probabilities,
            processed_count=len(df),
            succeeded_count=len(probabilities),
            failed_count=len(failed_records),
            failed_records=failed_records,
        )
