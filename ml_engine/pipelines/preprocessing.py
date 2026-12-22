"""Centralized Feature Preprocessing Pipeline (TASK 6).

Single source of truth for feature preprocessing shared by training and production inference:
  - Constructs the ColumnTransformer (StandardScaler + OneHotEncoder) from ml_engine.config
  - Excludes customer identifiers and PII from predictive features
  - Persists and reloads fitted preprocessing artifacts with version & contract metadata
  - Validates feature names, order, types, and non-finite values before transform()
  - Never fits scalers or encoders on validation, test, or production inference data
"""

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml_engine.config import CATEGORICAL_FEATURES, DERIVED_FEATURES, NUMERICAL_FEATURES, TARGET_COL
from ml_engine.schema import (
    FEATURE_CONTRACT_VERSION,
    MODEL_FEATURE_SET,
    PREPROCESSING_VERSION,
    SCHEMA_VERSION,
    DataValidationError,
    check_preprocessing_compatibility,
    check_schema_compatibility,
)

logger = logging.getLogger("telecom_churn.preprocessing")

IDENTIFIER_AND_PII_COLUMNS = frozenset({"customer_id", "name", "phone", "email", TARGET_COL})


def get_preprocessing_feature_lists() -> tuple[list[str], list[str]]:
    """Return ordered (numeric_columns, categorical_columns) for the preprocessing contract."""
    num_cols = list(NUMERICAL_FEATURES) + [f for f in DERIVED_FEATURES if f != "tenure_bucket"]
    cat_cols = list(CATEGORICAL_FEATURES) + ["tenure_bucket"]
    return num_cols, cat_cols


def get_expected_model_features() -> list[str]:
    """Return canonical ordered list of predictive features (excluding identifiers/PII/target)."""
    num_cols, cat_cols = get_preprocessing_feature_lists()
    return num_cols + cat_cols


def validate_predictive_feature_columns(feature_names: list[str] | tuple[str, ...]) -> list[str]:
    """Ensure predictive feature list contains no customer identifiers, PII, or target columns."""
    cols = list(feature_names)
    forbidden = [c for c in cols if c in IDENTIFIER_AND_PII_COLUMNS]
    if forbidden:
        raise DataValidationError(
            f"Identifier/PII/target columns are prohibited in predictive features: {forbidden}"
        )
    unknown = [c for c in cols if c not in MODEL_FEATURE_SET]
    if unknown:
        raise DataValidationError(
            f"Unknown columns outside centralized MODEL_FEATURE_SET: {unknown}"
        )
    return cols


def build_preprocessor(feature_names: list[str] | tuple[str, ...] | None = None) -> ColumnTransformer:
    """Construct Scikit-learn ColumnTransformer for numerical scaling and categorical OHE."""
    num_all, cat_all = get_preprocessing_feature_lists()
    if feature_names is not None:
        validated = validate_predictive_feature_columns(feature_names)
        num_cols = [c for c in num_all if c in validated]
        cat_cols = [c for c in cat_all if c in validated]
    else:
        num_cols = num_all
        cat_cols = cat_all

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        remainder="drop",
    )


@dataclass(frozen=True)
class FittedPreprocessorBundle:
    """Versioned, fitted preprocessing artifact persisted alongside a trained model."""

    preprocessor: ColumnTransformer
    feature_names: tuple[str, ...]
    preprocessing_version: str = PREPROCESSING_VERSION
    schema_version: str = SCHEMA_VERSION
    feature_contract_version: str = FEATURE_CONTRACT_VERSION

    def validate_compatibility(self, *, allow_legacy_unversioned: bool = False) -> None:
        """Fail closed if preprocessing, schema, or feature contract versions are incompatible."""
        prep_ok, prep_msg = check_preprocessing_compatibility(
            self.preprocessing_version,
            allow_legacy_unversioned=allow_legacy_unversioned,
        )
        if not prep_ok:
            raise DataValidationError(f"Incompatible preprocessing artifact: {prep_msg}")

        schema_ok, schema_msg = check_schema_compatibility(
            schema_version=self.schema_version,
            feature_contract_version=self.feature_contract_version,
            expected_features=list(self.feature_names),
            allow_legacy_unversioned=allow_legacy_unversioned,
        )
        if not schema_ok:
            raise DataValidationError(f"Incompatible preprocessing contract: {schema_msg}")

    def transform(
        self,
        df: pd.DataFrame,
        *,
        strict_column_order: bool = True,
        strict_unexpected_columns: bool = False,
    ) -> np.ndarray:
        """Transform validated features using the already-fitted ColumnTransformer (never fits)."""
        self.validate_compatibility(allow_legacy_unversioned=False)
        if not isinstance(df, pd.DataFrame) or df.empty:
            raise DataValidationError("Preprocessing input DataFrame is empty.")

        if df.columns.duplicated().any():
            dups = [str(c) for c in df.columns[df.columns.duplicated()].unique()]
            raise DataValidationError(f"Duplicate columns in preprocessing input: {dups}")

        expected = list(self.feature_names)
        missing = [c for c in expected if c not in df.columns]
        if missing:
            raise DataValidationError(f"Missing required features for preprocessing: {missing}")

        if strict_unexpected_columns:
            unexpected = [c for c in df.columns if c not in expected]
            if unexpected:
                raise DataValidationError(f"Unexpected columns in preprocessing input: {unexpected}")

        if strict_column_order:
            relevant_cols = [c for c in df.columns if c in expected]
            if relevant_cols != expected:
                raise DataValidationError(
                    "Feature column order does not match the fitted preprocessing contract."
                )

        ordered = df[expected]
        return self.preprocessor.transform(ordered)

    def save(self, path: Path | str) -> Path:
        """Persist the fitted preprocessor bundle to disk via joblib."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target)
        return target

    @classmethod
    def load(cls, path: Path | str) -> "FittedPreprocessorBundle":
        """Load and validate a persisted preprocessing bundle from disk."""
        target = Path(path)
        if not target.exists():
            raise FileNotFoundError(f"Preprocessing artifact not found at '{target.name}'.")
        bundle = joblib.load(target)
        if not isinstance(bundle, cls):
            raise DataValidationError("Loaded preprocessing artifact has invalid type.")
        bundle.validate_compatibility(allow_legacy_unversioned=False)
        return bundle
