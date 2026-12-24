"""Global Pytest Configuration and Fixtures for CCATI Test Suite."""

import os
import secrets

# Ensure tests run with an explicit cryptographically strong signing secret
# when none is provided by the environment (no hardcoded fallback exists in app config).
os.environ.setdefault("JWT_SECRET_KEY", secrets.token_urlsafe(48))

import pytest
from backend.app.db.base import Base
from backend.app.db.session import engine
from backend.app.core.rate_limiter import _default_store
from backend.app.core.security import create_access_token
from tests.test_support import TEST_USER_BY_ROLE, seed_test_users


@pytest.fixture(scope="session", autouse=True)
def initialize_test_database():
    """Ensure database tables and synthetic test users are initialized before test execution."""
    Base.metadata.create_all(bind=engine)
    seed_test_users()


@pytest.fixture(autouse=True)
def reset_rate_limit_counters():
    """Reset rate limiter counters before and after each test."""
    _default_store.reset()
    yield
    _default_store.reset()



@pytest.fixture
def admin_headers():
    """Return Authorization headers for synthetic Admin test user."""
    u = TEST_USER_BY_ROLE["Admin"]
    token = create_access_token(
        subject={"sub": u["id"], "email": u["email"], "role": u["role"]}
    )
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def analyst_headers():
    """Return Authorization headers for synthetic Analyst test user."""
    u = TEST_USER_BY_ROLE["Analyst"]
    token = create_access_token(
        subject={"sub": u["id"], "email": u["email"], "role": u["role"]}
    )
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def manager_headers():
    """Return Authorization headers for synthetic RetentionManager test user."""
    u = TEST_USER_BY_ROLE["RetentionManager"]
    token = create_access_token(
        subject={"sub": u["id"], "email": u["email"], "role": u["role"]}
    )
    return {"Authorization": f"Bearer {token}"}
