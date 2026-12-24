"""Test FastAPI REST endpoints."""

import json
from pathlib import Path
import shutil
from fastapi.testclient import TestClient
import pytest
from backend.app.db.session import get_db
from backend.app.main import app
from ml_engine.registry.model_registry import ModelRegistry
from tests.test_support import (
    TEST_USER_BY_ROLE,
    create_isolated_sqlite_db,
    seed_synthetic_customer_and_segment_data,
)

client = TestClient(app)


@pytest.fixture(autouse=True)
def _isolated_api_endpoints_db(tmp_path):
    test_engine, TestingSessionLocal = create_isolated_sqlite_db(tmp_path / "api_endpoints.db")
    db = TestingSessionLocal()
    try:
        seed_synthetic_customer_and_segment_data(db, prefix="APIEND")
    finally:
        db.close()

    def _override_get_db():
        s = TestingSessionLocal()
        try:
            yield s
        finally:
            s.close()

    app.dependency_overrides[get_db] = _override_get_db
    try:
        yield
    finally:
        app.dependency_overrides.pop(get_db, None)
        test_engine.dispose()


def test_health_endpoint(tmp_path, monkeypatch):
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

    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"


def test_login_endpoint():
    mgr = TEST_USER_BY_ROLE["RetentionManager"]
    response = client.post(
        "/api/v1/auth/login",
        json={"email": mgr["email"], "password": mgr["password"]},
    )
    assert response.status_code == 200
    data = response.json()
    assert "access_token" in data
    assert data["role"] == "RetentionManager"


def test_customers_list_endpoint():
    mgr = TEST_USER_BY_ROLE["RetentionManager"]
    login_res = client.post(
        "/api/v1/auth/login",
        json={"email": mgr["email"], "password": mgr["password"]},
    )
    assert login_res.status_code == 200
    token = login_res.json()["access_token"]

    response = client.get(
        "/api/v1/customers?page=1&page_size=5",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200
    data = response.json()
    assert "items" in data
    assert len(data["items"]) <= 5
    # Verify PII masking in list view
    if len(data["items"]) > 0:
        first_item = data["items"][0]
        assert "*" in first_item["name"] or first_item["name"] == "Customer"

