"""Tests for Task 8.3 — Production Configuration, Health & Readiness, and Seed Hardening."""

from pathlib import Path
from types import SimpleNamespace
import urllib.error
import urllib.request
from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.core.config import Settings, normalize_database_url
from backend.app.db.base import Base
from backend.app.db.repositories.user_repo import UserRepository
from backend.app.main import app
from backend.scripts import seed_users


# ── 1. Database URL Normalization ─────────────────────────────────────────────

def test_normalize_postgresql_and_postgres_schemes():
    assert (
        normalize_database_url("postgresql://user:pass@db:5432/telecom_churn")
        == "postgresql+psycopg://user:pass@db:5432/telecom_churn"
    )
    assert (
        normalize_database_url("postgres://user:pass@db:5432/telecom_churn")
        == "postgresql+psycopg://user:pass@db:5432/telecom_churn"
    )


def test_normalize_preserves_explicit_drivers_and_sqlite_without_double_prefix():
    assert (
        normalize_database_url("postgresql+psycopg://user:pass@db:5432/telecom_churn")
        == "postgresql+psycopg://user:pass@db:5432/telecom_churn"
    )
    assert (
        normalize_database_url("postgresql+psycopg2://user:pass@db:5432/telecom_churn")
        == "postgresql+psycopg2://user:pass@db:5432/telecom_churn"
    )
    assert normalize_database_url("sqlite:///./data/telecom_churn.db") == "sqlite:///./data/telecom_churn.db"
    assert normalize_database_url("sqlite:///:memory:") == "sqlite:///:memory:"


def test_normalize_preserves_special_character_credentials():
    url = "postgresql://app_user:P%40ss%3Aw%23rd%21@db-host:5432/telecom_churn?sslmode=require"
    normalized = normalize_database_url(url)
    assert normalized == "postgresql+psycopg://app_user:P%40ss%3Aw%23rd%21@db-host:5432/telecom_churn?sslmode=require"


@pytest.mark.parametrize(
    "bad_url,secret_fragment",
    [
        ("", None),
        ("   ", None),
        ("not-a-valid-url", None),
        ("postgresql://", None),
        ("postgresql+asyncpg://admin:AsyncSecret99!@db:5432/churn", "AsyncSecret99!"),
        ("postgresql+pg8000://admin:PgSecret99!@db:5432/churn", "PgSecret99!"),
        ("mysql://admin:SuperSecretPass99!@mysql-host:3306/churn", "SuperSecretPass99!"),
    ],
)
def test_normalize_rejects_invalid_or_unsupported_urls_without_leaking_credentials(bad_url, secret_fragment):
    with pytest.raises(ValueError) as exc_info:
        normalize_database_url(bad_url)
    if secret_fragment:
        assert secret_fragment not in str(exc_info.value)


def test_settings_get_database_url_normalizes_postgresql_scheme():
    s = Settings(
        APP_ENV="development",
        JWT_SECRET_KEY="dev-secret-key-with-sufficient-entropy-123456",
        DATABASE_URL="postgresql://postgres:devpass@localhost:5432/telecom_churn",
    )
    assert s.get_database_url == "postgresql+psycopg://postgres:devpass@localhost:5432/telecom_churn"


# ── 2. Liveness vs Readiness ──────────────────────────────────────────────────

def test_liveness_succeeds_even_when_db_and_model_fail(monkeypatch):
    def fail_db():
        raise AssertionError("Liveness must not query the database")

    class FailRegistry:
        def __init__(self, *args, **kwargs):
            raise AssertionError("Liveness must not access ModelRegistry")

    monkeypatch.setattr("backend.app.api.v1.health.check_db_connected", fail_db)
    monkeypatch.setattr("backend.app.api.v1.health.ModelRegistry", FailRegistry)

    client = TestClient(app)
    res = client.get("/api/v1/live")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "alive"
    assert "version" in body
    assert "environment" in body


def test_alive_but_database_unavailable_returns_503_on_ready(monkeypatch):
    monkeypatch.setattr("backend.app.api.v1.health.check_db_connected", lambda: (False, "error"))

    class HealthyRegistry:
        def get_active_model_info(self):
            return {
                "version": "v1.0.0",
                "model_name": "GBM",
                "schema_version": "2.0.0",
                "feature_contract_version": "2.0.0",
                "feature_names": None,
            }

        def verify_integrity(self, version):
            return True

    monkeypatch.setattr("backend.app.api.v1.health.ModelRegistry", HealthyRegistry)

    client = TestClient(app)
    assert client.get("/api/v1/live").status_code == 200

    ready = client.get("/api/v1/ready")
    assert ready.status_code == 503
    body = ready.json()
    assert body["status"] == "not_ready"
    assert body["checks"]["database"] is False
    assert body["checks"]["model_registry"] is True
    assert body["checks"]["artifact_integrity"] is True


def test_alive_but_model_or_integrity_failing_returns_503_on_ready(monkeypatch):
    monkeypatch.setattr("backend.app.api.v1.health.check_db_connected", lambda: (True, "connected"))

    class CorruptRegistry:
        def get_active_model_info(self):
            return {"version": "v1.0.0", "model_name": "GBM"}

        def verify_integrity(self, version):
            return False

    monkeypatch.setattr("backend.app.api.v1.health.ModelRegistry", CorruptRegistry)

    client = TestClient(app)
    assert client.get("/api/v1/live").status_code == 200

    ready = client.get("/api/v1/ready")
    assert ready.status_code == 503
    body = ready.json()
    assert body["status"] == "not_ready"
    assert body["checks"]["database"] is True
    assert body["checks"]["artifact_integrity"] is False


def test_fully_ready_backend_returns_200_on_live_and_ready(monkeypatch):
    monkeypatch.setattr("backend.app.api.v1.health.check_db_connected", lambda: (True, "connected"))

    class HealthyRegistry:
        def get_active_model_info(self):
            return {
                "version": "v1.0.0",
                "model_name": "GBM",
                "schema_version": "2.0.0",
                "feature_contract_version": "2.0.0",
                "feature_names": None,
            }

        def verify_integrity(self, version):
            return True

    monkeypatch.setattr("backend.app.api.v1.health.ModelRegistry", HealthyRegistry)

    client = TestClient(app)
    assert client.get("/api/v1/live").status_code == 200

    ready = client.get("/api/v1/ready")
    assert ready.status_code == 200
    body = ready.json()
    assert body["status"] == "ready"
    assert body["checks"] == {
        "database": True,
        "model_registry": True,
        "artifact_integrity": True,
        "schema_compatibility": True,
    }


def test_backend_not_responding_raises_url_error():
    with pytest.raises(urllib.error.URLError):
        urllib.request.urlopen("http://127.0.0.1:59999/api/v1/live", timeout=0.5)


def test_dockerfile_healthcheck_uses_liveness_endpoint():
    dockerfile_text = (Path(__file__).resolve().parent.parent / "backend" / "Dockerfile").read_text()
    assert "/api/v1/live" in dockerfile_text
    assert "/api/v1/ready" not in dockerfile_text
    assert "/api/v1/health" not in dockerfile_text


# ── 3. Seed-User Hardening ────────────────────────────────────────────────────

def test_seed_database_users_refuses_production(monkeypatch):
    monkeypatch.setattr(seed_users, "settings", SimpleNamespace(is_production=True))
    with pytest.raises(RuntimeError, match="production"):
        seed_users.seed_database_users()


def test_seed_database_users_permitted_in_development(monkeypatch, tmp_path):
    db_file = tmp_path / "seed_dev_test.db"
    test_engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

    monkeypatch.setattr(seed_users, "settings", SimpleNamespace(is_production=False))
    monkeypatch.setattr(seed_users, "engine", test_engine)
    monkeypatch.setattr(seed_users, "SessionLocal", TestingSessionLocal)

    seed_users.seed_database_users()

    session = TestingSessionLocal()
    try:
        repo = UserRepository(session)
        admin = repo.get_by_username("sourav")
        assert admin is not None
        assert admin.role == "Admin"
        assert admin.is_active is True
    finally:
        session.close()
        test_engine.dispose()


def test_bootstrap_production_admin_requires_strong_explicit_credentials(monkeypatch, tmp_path, capsys):
    db_file = tmp_path / "bootstrap_admin_test.db"
    test_engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=test_engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

    monkeypatch.setattr(seed_users, "SessionLocal", TestingSessionLocal)
    monkeypatch.delenv("BOOTSTRAP_ADMIN_EMAIL", raising=False)
    monkeypatch.delenv("BOOTSTRAP_ADMIN_USERNAME", raising=False)
    monkeypatch.delenv("BOOTSTRAP_ADMIN_PASSWORD", raising=False)

    with pytest.raises(ValueError, match="must be explicitly provided"):
        seed_users.bootstrap_production_admin()

    with pytest.raises(ValueError, match="12 characters"):
        seed_users.bootstrap_production_admin(
            email="prod-admin@telecom.com",
            username="prod_admin",
            password="Password123!",
        )

    secret = "ProdAdmin#Strong9921!"
    seed_users.bootstrap_production_admin(
        email="prod-admin@telecom.com",
        username="prod_admin",
        password=secret,
        full_name="Prod Admin",
    )

    captured = capsys.readouterr()
    assert secret not in captured.out
    assert secret not in captured.err

    session = TestingSessionLocal()
    try:
        repo = UserRepository(session)
        admin = repo.get_by_email("prod-admin@telecom.com")
        assert admin is not None
        assert admin.role == "Admin"
        original_hash = admin.password_hash

        # Re-running bootstrap for an existing Admin skips safely without overwriting password
        seed_users.bootstrap_production_admin(
            email="prod-admin@telecom.com",
            username="prod_admin",
            password="AnotherStrongPassword999!",
        )
        session.refresh(admin)
        assert admin.password_hash == original_hash

        # Existing non-Admin user must not be escalated or overwritten
        repo.create_user(
            user_id="usr-viewer-existing",
            email="viewer-existing@telecom.com",
            username="viewer_existing",
            full_name="Existing Viewer",
            password_hash="hashed-viewer-pw",
            role="Viewer",
            is_active=True,
        )
        with pytest.raises(RuntimeError, match="non-Admin"):
            seed_users.bootstrap_production_admin(
                email="viewer-existing@telecom.com",
                username="viewer_existing",
                password="AnotherStrongPassword999!",
            )
    finally:
        session.close()
        test_engine.dispose()


def test_seed_users_cli_refuses_default_seeding_in_production():
    import os
    import subprocess
    import sys

    env = os.environ.copy()
    env["APP_ENV"] = "production"
    env["JWT_SECRET_KEY"] = "prod-cli-verification-secret-key-with-high-entropy-987654"
    env["DATABASE_URL"] = "sqlite:///:memory:"

    proc = subprocess.run(
        [sys.executable, "backend/scripts/seed_users.py"],
        cwd=str(Path(__file__).resolve().parent.parent),
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode != 0
    assert "production" in (proc.stderr + proc.stdout).lower()
