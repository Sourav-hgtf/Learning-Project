"""Feature Engineering Pipeline (TICKET-102, TASK 6).

Computes derived features: usage trend deltas, rolling averages, call frequency, tenure buckets.
All transformations are deterministic, unit-consistent, and validated against the centralized schema.
"""

import logging
from typing import Any

import numpy as np
import pandas as pd

from ml_engine.schema import DataValidationError

logger = logging.getLogger("telecom_churn.feature_engineering")

_REQUIRED_RAW_FEATURE_COLUMNS = (
    "tenure_months",
    "call_minutes_m1",
    "call_minutes_m3",
    "data_gb_m1",
    "data_gb_m3",
    "support_calls_m1",
    "support_calls_m3",
)


def _tenure_bucket(tenure: float) -> str:
    if tenure <= 12:
        return "0-12m"
    if tenure <= 24:
        return "12-24m"
    if tenure <= 48:
        return "24-48m"
    return "48m+"


def compute_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute validated feature engineering transformations on raw usage dataframe."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise DataValidationError("Feature engineering input DataFrame is empty.")

    missing_cols = [c for c in _REQUIRED_RAW_FEATURE_COLUMNS if c not in df.columns]
    if missing_cols:
        logger.warning(
            "feature_engineering_failed_missing_columns",
            extra={"missing_columns": missing_cols, "row_count": len(df)},
        )
        raise DataValidationError(
            f"Feature engineering missing required raw columns: {missing_cols}"
        )

    df_feat = df.copy()

    # Validate finite numeric inputs on all required raw columns
    for col in _REQUIRED_RAW_FEATURE_COLUMNS:
        numeric = pd.to_numeric(df_feat[col], errors="coerce")
        if numeric.isna().any() or not np.isfinite(numeric.to_numpy(dtype=float)).all():
            logger.warning(
                "feature_engineering_failed_non_finite",
                extra={"column": col, "row_count": len(df_feat)},
            )
            raise DataValidationError(
                f"Feature engineering received missing or non-finite values in '{col}'."
            )
        df_feat[col] = numeric

    # 1. Call minutes drop-off ratio (m3 -> m1), bounded to [-1.0, 1.0], 4 decimal places
    m3_calls = np.maximum(df_feat["call_minutes_m3"].to_numpy(dtype=float), 1.0)
    m1_calls = df_feat["call_minutes_m1"].to_numpy(dtype=float)
    df_feat["usage_drop_call_pct"] = np.round(np.clip((m3_calls - m1_calls) / m3_calls, -1.0, 1.0), 4)

    # 2. Data usage drop-off ratio (m3 -> m1), bounded to [-1.0, 1.0], 4 decimal places
    m3_data = np.maximum(df_feat["data_gb_m3"].to_numpy(dtype=float), 0.1)
    m1_data = df_feat["data_gb_m1"].to_numpy(dtype=float)
    df_feat["usage_drop_data_pct"] = np.round(np.clip((m3_data - m1_data) / m3_data, -1.0, 1.0), 4)

    # 3. Support call trend (m1 - m3) in integer call count units
    df_feat["support_call_trend"] = (
        df_feat["support_calls_m1"].astype(float) - df_feat["support_calls_m3"].astype(float)
    ).round(0).astype(int)

    # 4. Average monthly recharges across last 3 months (count/month, 2 decimal places)
    recharge_cols = ("recharge_count_m1", "recharge_count_m2", "recharge_count_m3")
    if all(col in df_feat.columns for col in recharge_cols):
        for col in recharge_cols:
            r_num = pd.to_numeric(df_feat[col], errors="coerce")
            if r_num.isna().any() or not np.isfinite(r_num.to_numpy(dtype=float)).all():
                raise DataValidationError(
                    f"Feature engineering received missing or non-finite values in '{col}'."
                )
            df_feat[col] = r_num
        df_feat["avg_monthly_recharges"] = np.round(
            (df_feat["recharge_count_m1"] + df_feat["recharge_count_m2"] + df_feat["recharge_count_m3"]) / 3.0,
            2,
        )
    elif "avg_monthly_recharges" in df_feat.columns:
        amr = pd.to_numeric(df_feat["avg_monthly_recharges"], errors="coerce")
        if amr.isna().any() or not np.isfinite(amr.to_numpy(dtype=float)).all():
            raise DataValidationError(
                "Feature engineering received missing or non-finite values in 'avg_monthly_recharges'."
            )
        df_feat["avg_monthly_recharges"] = np.round(amr, 2)
    else:
        raise DataValidationError(
            "Feature engineering requires 'recharge_count_m1..m3' or 'avg_monthly_recharges'."
        )

    # 5. Tenure Buckets (months -> ordinal category)
    df_feat["tenure_bucket"] = df_feat["tenure_months"].astype(float).apply(_tenure_bucket)

    logger.info(
        "feature_engineering_completed",
        extra={"row_count": len(df_feat), "derived_feature_count": 5},
    )
    return df_feat


def get_feature_definitions() -> dict[str, Any]:
    """Return structured definitions, units, precision, and formulas for all derived features."""
    return {
        "usage_drop_call_pct": {
            "description": "Relative drop in call minutes from month 3 to month 1",
            "formula": "clip((max(call_minutes_m3, 1.0) - call_minutes_m1) / max(call_minutes_m3, 1.0), -1.0, 1.0)",
            "unit": "ratio",
            "precision": 4,
            "range": [-1.0, 1.0],
        },
        "usage_drop_data_pct": {
            "description": "Relative drop in data usage (GB) from month 3 to month 1",
            "formula": "clip((max(data_gb_m3, 0.1) - data_gb_m1) / max(data_gb_m3, 0.1), -1.0, 1.0)",
            "unit": "ratio",
            "precision": 4,
            "range": [-1.0, 1.0],
        },
        "support_call_trend": {
            "description": "Difference in customer service call count between month 1 and month 3",
            "formula": "support_calls_m1 - support_calls_m3",
            "unit": "calls",
            "precision": 0,
            "range": [-100, 100],
        },
        "avg_monthly_recharges": {
            "description": "Average number of recharges per month over the last 3 months",
            "formula": "(recharge_count_m1 + recharge_count_m2 + recharge_count_m3) / 3.0",
            "unit": "recharges/month",
            "precision": 2,
            "range": [0.0, None],
        },
        "tenure_bucket": {
            "description": "Categorical bucket for customer tenure in months",
            "formula": "0-12m (<=12), 12-24m (<=24), 24-48m (<=48), 48m+ (>48)",
            "unit": "category",
            "allowed_values": ["0-12m", "12-24m", "24-48m", "48m+"],
        },
    }
