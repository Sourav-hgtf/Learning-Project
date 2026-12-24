"""Verification test suite for TICKET-501 (FastAPI Scaffold, Schemas & OpenAPI docs)."""

import json
from pathlib import Path
import shutil
from fastapi.testclient import TestClient
from backend.app.main import app
from ml_engine.registry.model_registry import ModelRegistry

client = TestClient(app)


def test_health_check_endpoint(tmp_path, monkeypatch):
    """Verify GET /health returns status ok and API version."""
    src_dir = Path("data/models")
    reg_dir = tmp_path / "models"
    reg_dir.mkdir(parents=True, exist_ok=True)
    src_meta = json.loads((src_dir / "registry_metadata.json").read_text(encoding="utf-8"))
    entry = dict(src_meta["models"]["v1797987825"])
    for key in ("artifact_path", "preprocessor_path"):
        fname = Path(entry[key]).name
        shutil.copy2(src_dir / fname, reg_dir / fname)
        entry[key] = str(reg_dir / fname)
    entry["status"] = "PROMOTED"
    entry["lifecycle_stage"] = "PRODUCTION"
    (reg_dir / "registry_metadata.json").write_text(
        json.dumps({"models": {"v1797987825": entry}, "promoted_version": "v1797987825"}, indent=2),
        encoding="utf-8",
    )
    monkeypatch.setattr("backend.app.api.v1.health.ModelRegistry", lambda: ModelRegistry(registry_dir=reg_dir))

    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "version" in data


def test_openapi_docs_rendering():
    """Verify GET /docs renders Swagger UI HTML cleanly."""
    response = client.get("/docs")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Swagger UI" in response.text or "swagger-ui" in response.text.lower()


def test_openapi_schema_completeness():
    """Verify GET /openapi.json registers all required routes and schemas."""
    response = client.get("/openapi.json")
    assert response.status_code == 200
    schema = response.json()

    paths = schema.get("paths", {})
    assert "/health" in paths
    assert "/api/v1/customers" in paths
    assert "/api/v1/customers/{customer_id}" in paths
    assert "/api/v1/segments" in paths
    assert "/api/v1/segments/{segment_id}" in paths
    assert "/api/v1/models/metrics" in paths
    assert "/api/v1/scoring-jobs" in paths
    assert "/api/v1/export/customers" in paths
    assert "/api/v1/auth/login" in paths

    components = schema.get("components", {}).get("schemas", {})
    assert "CustomerListItem" in components
    assert "CustomerDetailResponse" in components
    assert "SegmentProfile" in components
    assert "ModelMetricsResponse" in components
    assert "ScoringJobResponse" in components
