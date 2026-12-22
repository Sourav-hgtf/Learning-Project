"""Security Hardening Tests for Production Authentication, Session Revocation, and Secret Management.

Verifies every hardening requirement:
  1.  Missing token returns 401.
  2.  Invalid, malformed, wrong-secret, missing-type, and alg=none tokens return 401.
  3.  Expired token returns 401.
  4.  Refresh token cannot access protected APIs (401), and access token cannot refresh (401).
  5.  Unknown database user cannot access protected APIs, even in development (401) and even
      when carrying role/email claims matching an existing user.
  6.  Inactive user is rejected on login, protected APIs, and refresh.
  7.  Locked user is rejected on login, protected APIs, and refresh.
  8.  Viewer cannot access Admin endpoints (403).
  9.  Admin authorization is enforced by the backend and ignores forged JWT role claims and
      frontend-supplied role/permission headers.
  10. Revoked refresh token cannot be reused (logout via access token only, logout with
      explicit refresh token body, refresh-token rotation + reuse detection, and admin
      account deactivation revoking sessions).
  11. Production startup rejects missing, weak, low-entropy, placeholder, or legacy default
      signing secrets and disallowed algorithms; non-production has no silent fallback secret.
"""

from datetime import datetime, timedelta, timezone
import secrets
import uuid

from fastapi.testclient import TestClient
import jwt
import pytest

from backend.app.core.config import Settings, settings
from backend.app.core.crypto import get_password_hash
from backend.app.core.rbac import ROLE_PERMISSIONS
from backend.app.core.security import create_access_token, create_refresh_token
from backend.app.db.base import Base
from backend.app.db.repositories.user_repo import UserRepository
from backend.app.db.session import SessionLocal, engine
from backend.app.main import app
from backend.scripts.seed_users import SEED_USERS, seed_database_users

client = TestClient(app)


def _seed_creds(role: str) -> tuple[str, str, str]:
    """Return (id, email, password) for a canonical seeded user role."""
    for entry in SEED_USERS:
        if entry["role"] == role:
            return entry["id"], entry["email"], entry["password"]
    raise AssertionError(f"Seed user for role '{role}' not found")


def _login(email: str, password: str) -> dict:
    res = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert res.status_code == 200, f"Login failed for {email}: {res.status_code} {res.text}"
    return res.json()


@pytest.fixture(autouse=True)
def ensure_schema_and_users():
    Base.metadata.create_all(bind=engine)
    seed_database_users()
    # Clear any lockout state left over by brute-force tests in other modules
    db = SessionLocal()
    try:
        repo = UserRepository(db)
        for entry in SEED_USERS:
            user = repo.get_by_id(entry["id"])
            if user:
                user.failed_login_attempts = 0
                user.locked_until = None
                user.is_active = True
        db.commit()
    finally:
        db.close()
    yield


# ── 1-3. Missing, Invalid, Malformed, and Expired Tokens ─────────────────────


def test_missing_token_returns_401():
    """Protected endpoints must reject requests without an Authorization header with HTTP 401."""
    for endpoint in ("/api/v1/auth/me", "/api/v1/admin/users", "/api/v1/admin/audit-logs"):
        res = client.get(endpoint)
        assert res.status_code == 401, f"Expected 401 for {endpoint}, got {res.status_code}"
        assert res.headers.get("www-authenticate") == "Bearer"


@pytest.mark.parametrize(
    "auth_header",
    [
        "Bearer",
        "Bearer    ",
        "Basic dXNlcjpwYXNz",
        "Token abc.def.ghi",
        "Bearer not-a-jwt",
        "Bearer fake.tampered.token",
    ],
)
def test_malformed_authorization_header_or_token_returns_401(auth_header):
    """Malformed Authorization headers and garbage tokens fail closed with HTTP 401."""
    res = client.get("/api/v1/auth/me", headers={"Authorization": auth_header})
    assert res.status_code == 401


def test_invalid_signature_missing_type_and_alg_none_tokens_return_401():
    """Tokens signed with wrong key, missing 'type', or alg='none' are rejected with HTTP 401."""
    admin_id, admin_email, _ = _seed_creds("Admin")
    future = datetime.now(timezone.utc) + timedelta(minutes=30)

    # Wrong signing key
    wrong_key_token = jwt.encode(
        {"sub": admin_id, "email": admin_email, "role": "Admin", "type": "access", "exp": future},
        secrets.token_urlsafe(48),
        algorithm="HS256",
    )
    assert (
        client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {wrong_key_token}"}).status_code
        == 401
    )

    # Missing 'type' claim even with valid signing secret
    missing_type_token = jwt.encode(
        {"sub": admin_id, "email": admin_email, "role": "Admin", "exp": future},
        settings.get_jwt_secret,
        algorithm=settings.ALGORITHM,
    )
    assert (
        client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {missing_type_token}"}).status_code
        == 401
    )

    # Unsigned alg='none' token
    none_alg_token = jwt.encode(
        {"sub": admin_id, "email": admin_email, "role": "Admin", "type": "access", "exp": future},
        "",
        algorithm="none",
    )
    assert (
        client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {none_alg_token}"}).status_code
        == 401
    )


def test_expired_token_returns_401():
    """Expired access and refresh tokens must fail closed with HTTP 401."""
    admin_id, admin_email, _ = _seed_creds("Admin")
    expired_access = create_access_token(
        subject={"sub": admin_id, "email": admin_email, "role": "Admin"},
        expires_delta=timedelta(seconds=-10),
    )
    res_me = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {expired_access}"})
    assert res_me.status_code == 401

    expired_refresh = create_refresh_token(
        subject={"sub": admin_id, "email": admin_email},
        expires_delta=timedelta(seconds=-10),
        session_id=f"ses-{uuid.uuid4().hex}",
    )
    res_refresh = client.post("/api/v1/auth/refresh", json={"refresh_token": expired_refresh})
    assert res_refresh.status_code == 401


# ── 4. Token Type Confusion Prevention ───────────────────────────────────────


def test_refresh_token_cannot_access_protected_apis():
    """Refresh tokens must never be accepted as Bearer access tokens."""
    _, email, password = _seed_creds("Admin")
    tokens = _login(email, password)

    for endpoint in ("/api/v1/auth/me", "/api/v1/admin/users", "/api/v1/admin/audit-logs"):
        res = client.get(endpoint, headers={"Authorization": f"Bearer {tokens['refresh_token']}"})
        assert res.status_code == 401, f"Refresh token unexpectedly accepted on {endpoint}"


def test_access_token_cannot_be_used_as_refresh_token():
    """Access tokens must never be accepted by /api/v1/auth/refresh."""
    _, email, password = _seed_creds("Admin")
    tokens = _login(email, password)

    res = client.post("/api/v1/auth/refresh", json={"refresh_token": tokens["access_token"]})
    assert res.status_code == 401


# ── 5. Unknown Database User Rejected Even in Development ────────────────────


def test_unknown_db_user_rejected_even_in_development(monkeypatch):
    """A validly signed JWT whose 'sub' is absent from DB must return 401 even in development."""
    monkeypatch.setattr(settings, "APP_ENV", "development")
    _, admin_email, _ = _seed_creds("Admin")

    ghost_token = create_access_token(
        subject={
            "sub": f"ghost-user-{uuid.uuid4().hex[:8]}",
            "email": "ghost@telecom.com",
            "role": "Admin",
        }
    )
    assert (
        client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {ghost_token}"}).status_code
        == 401
    )
    assert (
        client.get("/api/v1/admin/users", headers={"Authorization": f"Bearer {ghost_token}"}).status_code
        == 401
    )

    # Even if email claim matches a real Admin in DB, unknown 'sub' must NOT fall back to email lookup
    spoofed_email_token = create_access_token(
        subject={
            "sub": f"ghost-user-{uuid.uuid4().hex[:8]}",
            "email": admin_email,
            "role": "Admin",
        }
    )
    assert (
        client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {spoofed_email_token}"}).status_code
        == 401
    )


# ── 6-7. Inactive & Locked Accounts Rejected ─────────────────────────────────


def test_inactive_user_cannot_login_access_apis_or_refresh():
    """Deactivating a user must block login, existing access tokens, and refresh tokens."""
    user_id = f"usr-sec-inact-{uuid.uuid4().hex[:8]}"
    email = f"{user_id}@telecom.com"
    password = "SecurePassword123!"

    db = SessionLocal()
    repo = UserRepository(db)
    repo.create_user(
        user_id=user_id,
        email=email,
        username=user_id,
        full_name="Inactive Test User",
        password_hash=get_password_hash(password),
        role="Viewer",
        is_active=True,
    )
    db.close()

    try:
        tokens = _login(email, password)

        # Deactivate directly in DB
        db = SessionLocal()
        repo = UserRepository(db)
        user = repo.get_by_id(user_id)
        repo.update_status(user, is_active=False)
        db.close()

        # Login blocked
        res_login = client.post("/api/v1/auth/login", json={"email": email, "password": password})
        assert res_login.status_code == 403

        # Existing access token blocked on protected endpoint
        res_me = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {tokens['access_token']}"})
        assert res_me.status_code == 403

        # Refresh token blocked
        res_refresh = client.post("/api/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
        assert res_refresh.status_code == 401
    finally:
        db = SessionLocal()
        repo = UserRepository(db)
        user = repo.get_by_id(user_id)
        if user:
            db.delete(user)
            db.commit()
        db.close()


def test_locked_user_cannot_login_access_apis_or_refresh():
    """Locking a user must block login, existing access tokens, and refresh tokens."""
    user_id = f"usr-sec-lock-{uuid.uuid4().hex[:8]}"
    email = f"{user_id}@telecom.com"
    password = "SecurePassword123!"

    db = SessionLocal()
    repo = UserRepository(db)
    repo.create_user(
        user_id=user_id,
        email=email,
        username=user_id,
        full_name="Locked Test User",
        password_hash=get_password_hash(password),
        role="Viewer",
        is_active=True,
    )
    db.close()

    try:
        tokens = _login(email, password)

        # Lock user account in DB
        db = SessionLocal()
        repo = UserRepository(db)
        user = repo.get_by_id(user_id)
        user.locked_until = datetime.now(timezone.utc) + timedelta(minutes=15)
        user.failed_login_attempts = settings.MAX_FAILED_LOGIN_ATTEMPTS
        db.commit()
        db.close()

        # Login blocked
        res_login = client.post("/api/v1/auth/login", json={"email": email, "password": password})
        assert res_login.status_code == 403

        # Existing access token blocked on protected endpoint
        res_me = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {tokens['access_token']}"})
        assert res_me.status_code == 403

        # Refresh token blocked
        res_refresh = client.post("/api/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
        assert res_refresh.status_code == 401
    finally:
        db = SessionLocal()
        repo = UserRepository(db)
        user = repo.get_by_id(user_id)
        if user:
            db.delete(user)
            db.commit()
        db.close()


# ── 8-9. Backend-Enforced RBAC & Untrusted Client/Token Role Claims ──────────


def test_viewer_cannot_access_admin_endpoints():
    """Viewer role must be denied access to Admin endpoints with HTTP 403."""
    _, viewer_email, viewer_password = _seed_creds("Viewer")
    tokens = _login(viewer_email, viewer_password)
    headers = {"Authorization": f"Bearer {tokens['access_token']}"}

    assert client.get("/api/v1/admin/users", headers=headers).status_code == 403
    assert client.get("/api/v1/admin/audit-logs", headers=headers).status_code == 403
    assert (
        client.post(
            "/api/v1/admin/users",
            headers=headers,
            json={
                "email": "escalated@telecom.com",
                "username": "escalated_usr",
                "full_name": "Escalated User",
                "password": "StrongPassword123!",
                "role": "Admin",
            },
        ).status_code
        == 403
    )


def test_admin_authorization_enforced_and_client_or_jwt_role_claims_ignored():
    """Authoritative role must come strictly from PostgreSQL, ignoring forged token/header roles."""
    _, admin_email, admin_password = _seed_creds("Admin")
    admin_tokens = _login(admin_email, admin_password)
    assert (
        client.get(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {admin_tokens['access_token']}"},
        ).status_code
        == 200
    )

    viewer_id, viewer_email, viewer_password = _seed_creds("Viewer")
    viewer_tokens = _login(viewer_email, viewer_password)

    # Attempt privilege escalation via frontend-supplied headers
    spoof_headers = {
        "Authorization": f"Bearer {viewer_tokens['access_token']}",
        "X-Role": "Admin",
        "X-User-Role": "Admin",
        "X-Permissions": "users:manage,audit:read",
    }
    assert client.get("/api/v1/admin/users", headers=spoof_headers).status_code == 403
    assert client.get("/api/v1/admin/audit-logs", headers=spoof_headers).status_code == 403

    # Attempt privilege escalation via JWT token carrying stale/forged role='Admin' for a DB Viewer
    forged_role_token = create_access_token(
        subject={
            "sub": viewer_id,
            "email": viewer_email,
            "role": "Admin",
            "permissions": list(ROLE_PERMISSIONS["Admin"]),
        }
    )
    forged_headers = {"Authorization": f"Bearer {forged_role_token}"}
    me_res = client.get("/api/v1/auth/me", headers=forged_headers)
    assert me_res.status_code == 200
    assert me_res.json()["role"] == "Viewer"
    assert "users:manage" not in me_res.json()["permissions"]
    assert client.get("/api/v1/admin/users", headers=forged_headers).status_code == 403
    assert client.get("/api/v1/admin/audit-logs", headers=forged_headers).status_code == 403


# ── 10. Real Refresh-Token & Session Revocation ──────────────────────────────


def test_revoked_refresh_token_cannot_be_reused_after_logout():
    """Logout without a body (frontend contract) must revoke both session access and refresh tokens."""
    _, email, password = _seed_creds("Analyst")
    tokens = _login(email, password)
    access_headers = {"Authorization": f"Bearer {tokens['access_token']}"}

    # Logout using access token only (matches frontend/src/api/auth.ts)
    logout_res = client.post("/api/v1/auth/logout", headers=access_headers)
    assert logout_res.status_code == 200

    # Refresh token from logged-out session must be rejected
    refresh_res = client.post("/api/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
    assert refresh_res.status_code == 401

    # Access token from logged-out session must also be rejected
    me_res = client.get("/api/v1/auth/me", headers=access_headers)
    assert me_res.status_code == 401


def test_logout_with_explicit_refresh_token_revokes_session():
    """Logout with an explicit refresh_token payload must revoke that session and reject cross-user tokens."""
    _, analyst_email, analyst_password = _seed_creds("Analyst")
    _, viewer_email, viewer_password = _seed_creds("Viewer")
    analyst_tokens = _login(analyst_email, analyst_password)
    viewer_tokens = _login(viewer_email, viewer_password)

    # Cross-user refresh token revocation attempt must be rejected
    cross_res = client.post(
        "/api/v1/auth/logout",
        headers={"Authorization": f"Bearer {viewer_tokens['access_token']}"},
        json={"refresh_token": analyst_tokens["refresh_token"]},
    )
    assert cross_res.status_code == 401

    # Own refresh token logout succeeds and revokes refresh token
    own_res = client.post(
        "/api/v1/auth/logout",
        headers={"Authorization": f"Bearer {analyst_tokens['access_token']}"},
        json={"refresh_token": analyst_tokens["refresh_token"]},
    )
    assert own_res.status_code == 200

    reuse_res = client.post(
        "/api/v1/auth/refresh",
        json={"refresh_token": analyst_tokens["refresh_token"]},
    )
    assert reuse_res.status_code == 401


def test_refresh_token_rotation_prevents_replay_and_revokes_session():
    """Using an already-rotated refresh token must fail with 401 and revoke the session."""
    _, email, password = _seed_creds("Analyst")
    initial_tokens = _login(email, password)

    rotated_res = client.post(
        "/api/v1/auth/refresh",
        json={"refresh_token": initial_tokens["refresh_token"]},
    )
    assert rotated_res.status_code == 200
    rotated_tokens = rotated_res.json()
    assert rotated_tokens["refresh_token"] != initial_tokens["refresh_token"]

    # Replay old refresh token -> rejected and triggers full session revocation
    replay_res = client.post(
        "/api/v1/auth/refresh",
        json={"refresh_token": initial_tokens["refresh_token"]},
    )
    assert replay_res.status_code == 401

    # Even the newly rotated refresh token must now be invalid because the session was revoked
    after_replay_res = client.post(
        "/api/v1/auth/refresh",
        json={"refresh_token": rotated_tokens["refresh_token"]},
    )
    assert after_replay_res.status_code == 401


def test_admin_deactivation_revokes_user_sessions():
    """Deactivating a user via the admin endpoint must revoke all their active sessions."""
    _, admin_email, admin_password = _seed_creds("Admin")
    admin_headers = {"Authorization": f"Bearer {_login(admin_email, admin_password)['access_token']}"}

    user_id = f"usr-sec-deact-{uuid.uuid4().hex[:8]}"
    email = f"{user_id}@telecom.com"
    password = "SecurePassword123!"

    db = SessionLocal()
    UserRepository(db).create_user(
        user_id=user_id,
        email=email,
        username=user_id,
        full_name="Deactivate Me",
        password_hash=get_password_hash(password),
        role="Viewer",
        is_active=True,
    )
    db.close()

    try:
        user_tokens = _login(email, password)
        deact_res = client.patch(
            f"/api/v1/admin/users/{user_id}/status",
            headers=admin_headers,
            json={"is_active": False},
        )
        assert deact_res.status_code == 200

        assert (
            client.post("/api/v1/auth/refresh", json={"refresh_token": user_tokens["refresh_token"]}).status_code
            == 401
        )
        assert (
            client.get(
                "/api/v1/auth/me",
                headers={"Authorization": f"Bearer {user_tokens['access_token']}"},
            ).status_code
            in (401, 403)
        )
    finally:
        db = SessionLocal()
        user = UserRepository(db).get_by_id(user_id)
        if user:
            db.delete(user)
            db.commit()
        db.close()


# ── 11. Secret Management & Production Startup Validation ────────────────────


@pytest.mark.parametrize(
    "bad_secret",
    [
        "",
        "   ",
        "short-secret",
        "supersecret_key_change_in_production_environment_12345",
        "<set-in-environment>",
        "a" * 48,  # low entropy
        "change_me",
    ],
)
def test_production_startup_rejects_missing_or_weak_secrets(monkeypatch, bad_secret):
    """Production configuration must fail safely when signing secret is missing or weak."""
    monkeypatch.delenv("SECRET_KEY", raising=False)
    monkeypatch.delenv("JWT_SECRET_KEY", raising=False)

    with pytest.raises(ValueError):
        Settings(_env_file=None, APP_ENV="production", SECRET_KEY=bad_secret, JWT_SECRET_KEY="")


def test_production_startup_accepts_strong_secret_and_rejects_alg_none(monkeypatch):
    """Production accepts a strong random secret and always rejects ALGORITHM='none'."""
    monkeypatch.delenv("SECRET_KEY", raising=False)
    monkeypatch.delenv("JWT_SECRET_KEY", raising=False)

    strong_secret = secrets.token_hex(32)
    prod_settings = Settings(_env_file=None, APP_ENV="production", JWT_SECRET_KEY=strong_secret)
    assert prod_settings.get_jwt_secret == strong_secret

    with pytest.raises(ValueError):
        Settings(
            _env_file=None,
            APP_ENV="production",
            JWT_SECRET_KEY=strong_secret,
            ALGORITHM="none",
        )


def test_development_has_no_silent_fallback_secret(monkeypatch):
    """Development allows an explicit dev secret but never silently falls back to a default."""
    monkeypatch.delenv("SECRET_KEY", raising=False)
    monkeypatch.delenv("JWT_SECRET_KEY", raising=False)

    dev_unconfigured = Settings(_env_file=None, APP_ENV="development", SECRET_KEY="", JWT_SECRET_KEY="")
    with pytest.raises(ValueError):
        _ = dev_unconfigured.get_jwt_secret

    explicit_dev_secret = f"local-dev-{secrets.token_urlsafe(24)}"
    dev_configured = Settings(_env_file=None, APP_ENV="development", JWT_SECRET_KEY=explicit_dev_secret)
    assert dev_configured.get_jwt_secret == explicit_dev_secret
