"""Hardening Tests for TASK 2 — Production Model Metrics & Registry Consistency.

Verifies:
  1. Missing offline metrics remain unavailable (null / NOT_EVALUATED), never fabricated.
  2. Missing confusion matrices remain null, never replaced with fake counts.
  3. Model names and versions are dynamically resolved from ModelRegistry.
  4. Metrics from different model versions are never mixed.
  5. Missing active model returns controlled API responses.
  6. Corrupted registry metadata is handled safely with controlled HTTP 503 / UNAVAILABLE responses.
  7. Production performance metrics are not computed without ground-truth labels, while
     offline evaluation and production prediction statistics are kept distinct.
  8. SHA-256 integrity verification is enforced before reporting a model as healthy/ready.
  9. Frontend pages contain no hardcoded fallback metrics or model versions.
"""

import json
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import joblib
import pytest
from sklearn.dummy import DummyClassifier

from backend.app.core.security import create_access_token
from backend.app.db.base import Base
from backend.app.db.session import engine
from backend.app.main import app
from tests.test_support import TEST_USER_BY_ROLE, seed_test_users
from ml_engine.monitoring.performance_evaluator import PerformanceEvaluator
from ml_engine.registry.model_registry import ModelRegistry

client = TestClient(app)


@pytest.fixture(autouse=True)
def ensure_db():
    Base.metadata.create_all(bind=engine)
    seed_test_users()
    yield


@pytest.fixture
def admin_headers():
    token = create_access_token(
        subject={"sub": TEST_USER_BY_ROLE["Admin"]["id"], "email": TEST_USER_BY_ROLE["Admin"]["email"], "role": "Admin"}
    )
    return {"Authorization": f"Bearer {token}"}


def _make_dummy_model():
    clf = DummyClassifier(strategy="most_frequent")
    clf.fit([[0.0], [1.0]], [0, 1])
    return clf


def test_missing_metrics_and_confusion_matrix_remain_unavailable(tmp_path, monkeypatch, admin_headers):
    """Models registered without metrics or confusion matrices must return None and NOT_EVALUATED."""
    reg = ModelRegistry(registry_dir=tmp_path)
    reg.register_model(
        model=_make_dummy_model(),
        model_name="UnEvaluated_Model",
        version="v_uneval_001",
        metrics={},
        feature_names=["tenure_months", "monthly_charges"],
        hyperparameters={"strategy": "most_frequent"},
        promote=False,
    )
    m = reg._load_metadata()
    m["models"]["v_uneval_001"]["lifecycle_stage"] = "PRODUCTION"
    m["models"]["v_uneval_001"]["status"] = "PROMOTED"
    m["promoted_version"] = "v_uneval_001"
    reg._save_metadata(m)
    monkeypatch.setattr("backend.app.api.v1.models.ModelRegistry", lambda: ModelRegistry(registry_dir=tmp_path))

    res_metrics = client.get("/api/v1/models/metrics", headers=admin_headers)
    assert res_metrics.status_code == 200
    data = res_metrics.json()
    assert data["current_model_version"] == "v_uneval_001"
    assert data["promoted_model_name"] == "UnEvaluated_Model"
    assert data["integrity_verified"] is True
    assert data["registry_status"] == "HEALTHY"

    run = data["offline_evaluation"]
    assert run["evaluation_status"] == "NOT_EVALUATED"
    assert run["precision"] is None
    assert run["recall"] is None
    assert run["f1"] is None
    assert run["roc_auc"] is None
    assert run["pr_auc"] is None
    assert run["confusion_matrix"] is None

    res_info = client.get("/api/v1/model-info", headers=admin_headers)
    assert res_info.status_code == 200
    info = res_info.json()
    assert info["evaluation_status"] == "NOT_EVALUATED"
    assert info["metrics"] is None


def test_model_versions_come_from_registry_and_metrics_never_mix(tmp_path, monkeypatch, admin_headers):
    """Each model version retains its own metrics and switching promoted version updates all endpoints."""
    reg = ModelRegistry(registry_dir=tmp_path)
    reg.register_model(
        model=_make_dummy_model(),
        model_name="Model_Alpha",
        version="v_alpha_1",
        metrics={
            "precision": 0.71,
            "recall": 0.81,
            "f1": 0.75,
            "roc_auc": 0.84,
            "pr_auc": 0.79,
            "confusion_matrix": {"tn": 40, "fp": 10, "fn": 5, "tp": 25},
        },
        feature_names=["tenure_months"],
        hyperparameters={},
        promote=False,
        evaluation_run_id="eval-alpha-1",
    )
    reg.register_model(
        model=_make_dummy_model(),
        model_name="Model_Beta",
        version="v_beta_2",
        metrics={
            "precision": 0.91,
            "recall": 0.62,
            "f1": 0.74,
            "roc_auc": 0.88,
            "pr_auc": 0.83,
            "confusion_matrix": {"tn": 48, "fp": 2, "fn": 12, "tp": 20},
        },
        feature_names=["tenure_months"],
        hyperparameters={},
        promote=True,
        evaluation_run_id="eval-beta-2",
    )
    monkeypatch.setattr("backend.app.api.v1.models.ModelRegistry", lambda: ModelRegistry(registry_dir=tmp_path))

    res = client.get("/api/v1/models/metrics", headers=admin_headers)
    assert res.status_code == 200
    body = res.json()
    assert body["current_model_version"] == "v_beta_2"
    assert body["promoted_model_name"] == "Model_Beta"

    by_version = {item["version"]: item for item in body["history"]}
    assert by_version["v_alpha_1"]["precision"] == 0.71
    assert by_version["v_alpha_1"]["confusion_matrix"]["tp"] == 25
    assert by_version["v_alpha_1"]["evaluation_run_id"] == "eval-alpha-1"

    assert by_version["v_beta_2"]["precision"] == 0.91
    assert by_version["v_beta_2"]["confusion_matrix"]["tp"] == 20
    assert by_version["v_beta_2"]["evaluation_run_id"] == "eval-beta-2"

    # Promote Alpha and confirm endpoints immediately follow registry
    prom_res = client.post("/api/v1/models/promote/v_alpha_1", headers=admin_headers)
    assert prom_res.status_code == 200
    after = client.get("/api/v1/models/metrics", headers=admin_headers).json()
    assert after["current_model_version"] == "v_alpha_1"
    assert after["promoted_model_name"] == "Model_Alpha"
    assert after["offline_evaluation"]["precision"] == 0.71


def test_missing_active_model_returns_controlled_responses(tmp_path, monkeypatch, admin_headers):
    """Empty registry with no promoted model must return controlled errors/statuses, not fake metadata."""
    ModelRegistry(registry_dir=tmp_path)  # creates empty {"models": {}, "promoted_version": None}
    monkeypatch.setattr("backend.app.api.v1.models.ModelRegistry", lambda: ModelRegistry(registry_dir=tmp_path))
    monkeypatch.setattr(
        "ml_engine.monitoring.performance_evaluator.ModelRegistry",
        lambda: ModelRegistry(registry_dir=tmp_path),
    )

    assert client.get("/api/v1/model-info", headers=admin_headers).status_code == 404
    assert client.get("/api/v1/monitoring/status", headers=admin_headers).status_code == 404

    res_metrics = client.get("/api/v1/models/metrics", headers=admin_headers)
    assert res_metrics.status_code == 200
    m_data = res_metrics.json()
    assert m_data["current_model_version"] is None
    assert m_data["promoted_model_name"] is None
    assert m_data["registry_status"] == "NO_ACTIVE_MODEL"
    assert m_data["integrity_verified"] is False
    assert m_data["offline_evaluation"] is None

    perf = PerformanceEvaluator().evaluate_production_performance()
    assert perf["status"] == "UNAVAILABLE"
    assert perf["registry_status"] == "NO_ACTIVE_MODEL"
    assert perf["model_name"] is None
    assert perf["model_version"] is None
    assert perf["metrics"] is None
    assert perf["confusion_matrix"] is None


def test_corrupted_registry_metadata_handled_safely(tmp_path, monkeypatch, admin_headers):
    """Corrupted registry_metadata.json must return controlled 503/UNAVAILABLE without crashing."""
    reg = ModelRegistry(registry_dir=tmp_path)
    reg.metadata_file.write_text("{corrupted json !!!", encoding="utf-8")

    monkeypatch.setattr("backend.app.api.v1.models.ModelRegistry", lambda: ModelRegistry(registry_dir=tmp_path))
    monkeypatch.setattr(
        "ml_engine.monitoring.performance_evaluator.ModelRegistry",
        lambda: ModelRegistry(registry_dir=tmp_path),
    )

    assert client.get("/api/v1/model-info", headers=admin_headers).status_code == 503
    assert client.get("/api/v1/models/metrics", headers=admin_headers).status_code == 503
    assert client.get("/api/v1/monitoring/status", headers=admin_headers).status_code == 503

    perf = PerformanceEvaluator().evaluate_production_performance()
    assert perf["status"] == "UNAVAILABLE"
    assert perf["registry_status"] == "REGISTRY_CORRUPTED"
    assert perf["metrics"] is None


def test_production_metrics_not_computed_without_ground_truth_labels(tmp_path, monkeypatch):
    """When fewer than 5 ground-truth labels exist, production metrics/CM/deltas must be None."""
    reg = ModelRegistry(registry_dir=tmp_path)
    reg.register_model(
        model=_make_dummy_model(),
        model_name="Eval_Model",
        version="v_eval_gt_1",
        metrics={"precision": 0.85, "recall": 0.90, "f1": 0.87, "roc_auc": 0.92, "pr_auc": 0.88},
        feature_names=["tenure_months"],
        hyperparameters={},
        promote=True,
    )
    monkeypatch.setattr(
        "ml_engine.monitoring.performance_evaluator.ModelRegistry",
        lambda: ModelRegistry(registry_dir=tmp_path),
    )

    # Mock DB session returning 0 ground-truth labeled rows and 3 prediction scores
    mock_session = MagicMock()
    prob_query = MagicMock()
    prob_query.filter.return_value.all.return_value = [(0.2,), (0.6,), (0.8,)]
    joined_query = MagicMock()
    joined_query.join.return_value.filter.return_value.all.return_value = []
    mock_session.query.side_effect = [prob_query, joined_query]
    monkeypatch.setattr("ml_engine.monitoring.performance_evaluator.SessionLocal", lambda: mock_session)

    res = PerformanceEvaluator().evaluate_production_performance(threshold=0.50)
    assert res["status"] == "UNAVAILABLE"
    assert res["evaluation_status"] == "NOT_EVALUATED"
    assert res["ground_truth_available"] is False
    assert res["metrics"] is None
    assert res["confusion_matrix"] is None
    assert res["deltas"] is None
    # Offline baseline and production prediction statistics are kept distinct and intact
    assert res["offline_evaluation"]["model_version"] == "v_eval_gt_1"
    assert res["offline_evaluation"]["precision"] == 0.85
    assert res["prediction_statistics"]["total_scored_subscribers"] == 3
    assert res["prediction_statistics"]["predicted_churn_rate_pct"] == 66.67


def test_integrity_verification_enforced_before_healthy_status(tmp_path, monkeypatch, admin_headers):
    """Missing sha256 or tampered artifact must fail integrity and prevent healthy/ready status."""
    reg = ModelRegistry(registry_dir=tmp_path)
    reg.register_model(
        model=_make_dummy_model(),
        model_name="Tampered_Model",
        version="v_tamper_1",
        metrics={"precision": 0.8, "recall": 0.8, "f1": 0.8},
        feature_names=["tenure_months"],
        hyperparameters={},
        promote=True,
    )
    # Tamper with artifact bytes on disk
    art_path = tmp_path / "Tampered_Model_v_tamper_1.joblib"
    art_path.write_bytes(b"corrupted-model-bytes")

    monkeypatch.setattr("backend.app.api.v1.models.ModelRegistry", lambda: ModelRegistry(registry_dir=tmp_path))
    monkeypatch.setattr("backend.app.api.v1.health.ModelRegistry", lambda: ModelRegistry(registry_dir=tmp_path))

    info = client.get("/api/v1/model-info", headers=admin_headers).json()
    assert info["integrity_verified"] is False
    assert info["model_ready"] is False
    assert info["status"] == "INTEGRITY_FAILED"

    health = client.get("/health").json()
    assert health["artifact_integrity_verified"] is False
    assert health["status"] == "unhealthy"

    # Also verify missing sha256 in metadata fails closed
    meta = json.loads(reg.metadata_file.read_text(encoding="utf-8"))
    meta["models"]["v_tamper_1"].pop("sha256", None)
    reg.metadata_file.write_text(json.dumps(meta), encoding="utf-8")
    assert ModelRegistry(registry_dir=tmp_path).verify_integrity("v_tamper_1") is False


def test_frontend_pages_contain_no_hardcoded_fallback_metrics():
    """Frontend components must not contain hardcoded fallback metrics or model versions."""
    root = Path(__file__).resolve().parent.parent
    dashboard = (root / "frontend/src/pages/Dashboard.tsx").read_text(encoding="utf-8")
    settings_page = (root / "frontend/src/pages/Settings.tsx").read_text(encoding="utf-8")
    monitoring = (root / "frontend/src/pages/ModelMonitoring.tsx").read_text(encoding="utf-8")

    forbidden = ["0.8392", "0.9125", "0.9432", "0.8719", "80.0%", "PR-AUC: 0.68", "v1788203728", "'v1.0.0'"]
    for label, text in [("Dashboard.tsx", dashboard), ("Settings.tsx", settings_page), ("ModelMonitoring.tsx", monitoring)]:
        for token in forbidden:
            assert token not in text, f"Found hardcoded fallback '{token}' in {label}"
        assert "Not evaluated" in text or "Unavailable" in text
