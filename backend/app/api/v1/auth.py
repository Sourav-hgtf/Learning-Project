"""Production Authentication Endpoints (TASK 17).

Provides:
  - POST /auth/login: Authenticate against DB credentials with brute-force lockout & audit logging
  - POST /auth/refresh: Exchange valid refresh token for fresh access token
  - POST /auth/logout: Audit and terminate authenticated session
  - GET /auth/me: Retrieve current user identity and permissions
"""

from datetime import datetime, timedelta, timezone
import hmac
from typing import Optional
import uuid
from fastapi import APIRouter, Body, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from backend.app.core.audit import log_audit_event
from backend.app.core.config import settings
from backend.app.core.crypto import verify_password
from backend.app.core.rate_limiter import rate_limit_auth
from backend.app.core.rbac import (
    ROLE_PERMISSIONS,
    UserContext,
    get_current_user,
)
from backend.app.core.security import (
    create_access_token,
    create_refresh_token,
    decode_access_token,
    hash_token,
)
from backend.app.db.session import get_db
from backend.app.db.repositories.user_repo import UserRepository
from backend.app.schemas.auth import (
    LoginRequest,
    LogoutRequest,
    RefreshTokenRequest,
    TokenResponse,
    UserProfileResponse,
)

router = APIRouter()


@router.post("/auth/login", response_model=TokenResponse, dependencies=[Depends(rate_limit_auth)])
def login(payload: LoginRequest, request: Request, db: Session = Depends(get_db)):
    """Authenticate user with email/username and password."""
    user_repo = UserRepository(db)
    identifier = payload.email.strip().lower()
    
    # Try finding user by email or username
    user = user_repo.get_by_email(identifier) or user_repo.get_by_username(identifier)
    
    # Generic error message to prevent user enumeration
    invalid_credentials_detail = "Invalid email/username or password."

    if not user:
        log_audit_event(
            actor_email=identifier,
            actor_role="Anonymous",
            action="AUTH_LOGIN_FAILURE",
            target_resource="auth:login",
            details="Login attempt failed: user not found",
            request_id=request.headers.get("X-Request-ID"),
            event_type="AUTH_LOGIN_FAILURE",
            status="FAILURE",
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=invalid_credentials_detail,
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Check account active status
    if not user.is_active:
        log_audit_event(
            actor_email=user.email,
            actor_role=user.role,
            action="AUTH_LOGIN_FAILURE",
            target_resource="auth:login",
            details="Login blocked: account is inactive",
            request_id=request.headers.get("X-Request-ID"),
            event_type="AUTH_LOGIN_FAILURE",
            status="FAILURE",
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account is deactivated. Please contact an administrator.",
        )

    # Check lockout status
    if user.is_locked():
        log_audit_event(
            actor_email=user.email,
            actor_role=user.role,
            action="AUTH_ACCOUNT_LOCKED",
            target_resource="auth:login",
            details="Login blocked: account is locked",
            request_id=request.headers.get("X-Request-ID"),
            event_type="AUTH_ACCOUNT_LOCKED",
            status="FAILURE",
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Account is temporarily locked due to consecutive failed attempts. Please try again later.",
        )

    # Verify password hash
    if not verify_password(payload.password, user.password_hash):
        locked = user_repo.record_login_failure(
            user,
            max_attempts=settings.MAX_FAILED_LOGIN_ATTEMPTS,
            lockout_minutes=settings.ACCOUNT_LOCKOUT_MINUTES,
        )
        if locked:
            log_audit_event(
                actor_email=user.email,
                actor_role=user.role,
                action="AUTH_ACCOUNT_LOCKED",
                target_resource="auth:login",
                details=f"Account locked after {settings.MAX_FAILED_LOGIN_ATTEMPTS} failed attempts",
                request_id=request.headers.get("X-Request-ID"),
                event_type="AUTH_ACCOUNT_LOCKED",
                status="FAILURE",
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Account has been temporarily locked due to multiple failed login attempts.",
            )

        log_audit_event(
            actor_email=user.email,
            actor_role=user.role,
            action="AUTH_LOGIN_FAILURE",
            target_resource="auth:login",
            details="Login attempt failed: invalid password",
            request_id=request.headers.get("X-Request-ID"),
            event_type="AUTH_LOGIN_FAILURE",
            status="FAILURE",
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=invalid_credentials_detail,
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Record login success
    user_repo.record_login_success(user)

    # Create persistent server-side session for refresh-token rotation and revocation
    session_id = f"ses-{uuid.uuid4().hex}"
    refresh_expires_delta = timedelta(days=settings.REFRESH_TOKEN_EXPIRE_DAYS)
    refresh_expires_at = datetime.now(timezone.utc) + refresh_expires_delta

    # Generate tokens bound to the session
    access_token = create_access_token(
        subject={"sub": user.id, "email": user.email, "role": user.role},
        session_id=session_id,
    )
    refresh_token = create_refresh_token(
        subject={"sub": user.id, "email": user.email},
        expires_delta=refresh_expires_delta,
        session_id=session_id,
    )

    user_repo.create_session(
        session_id=session_id,
        user_id=user.id,
        refresh_token_hash=hash_token(refresh_token),
        expires_at=refresh_expires_at,
    )

    permissions = list(ROLE_PERMISSIONS.get(user.role, set()))

    log_audit_event(
        actor_email=user.email,
        actor_role=user.role,
        action="AUTH_LOGIN_SUCCESS",
        target_resource="auth:login",
        details="User authenticated successfully",
        request_id=request.headers.get("X-Request-ID"),
        event_type="AUTH_LOGIN_SUCCESS",
        status="SUCCESS",
    )

    return TokenResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        token_type="bearer",
        expires_in_seconds=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        user_id=user.id,
        email=user.email,
        username=user.username,
        full_name=user.full_name,
        role=user.role,
        permissions=permissions,
    )


@router.post("/auth/refresh", response_model=TokenResponse, dependencies=[Depends(rate_limit_auth)])
def refresh_token_endpoint(
    payload: RefreshTokenRequest,
    request: Request,
    db: Session = Depends(get_db),
):
    """Exchange a valid, unrevoked refresh token for a rotated token pair."""
    try:
        token_payload = decode_access_token(payload.refresh_token, expected_type="refresh")
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid or expired refresh token: {str(e)}",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user_id = token_payload.get("sub")
    session_id = token_payload.get("sid")
    if not isinstance(session_id, str) or not session_id.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid refresh token: missing session identifier.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user_repo = UserRepository(db)
    user = user_repo.get_by_id(user_id) if user_id else None

    if not user or not user.is_active or user.is_locked():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User session is invalid or account is disabled.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    session = user_repo.get_session_by_id(session_id)
    if not session or session.user_id != user.id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token session is invalid or has been revoked.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if session.is_revoked():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token has been revoked.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if session.is_expired():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token has expired.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    presented_hash = hash_token(payload.refresh_token)
    if not hmac.compare_digest(session.refresh_token_hash, presented_hash):
        # Detected reuse of a rotated refresh token — revoke the entire session
        user_repo.revoke_session(session, reason="refresh_token_reuse_detected")
        log_audit_event(
            actor_email=user.email,
            actor_role=user.role,
            action="AUTH_TOKEN_REFRESH",
            target_resource="auth:refresh",
            details="Session revoked due to refresh token reuse detection",
            request_id=request.headers.get("X-Request-ID"),
            event_type="AUTH_TOKEN_REFRESH",
            status="FAILURE",
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token has already been used or revoked.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    refresh_expires_delta = timedelta(days=settings.REFRESH_TOKEN_EXPIRE_DAYS)
    new_refresh_expires_at = datetime.now(timezone.utc) + refresh_expires_delta

    new_access_token = create_access_token(
        subject={"sub": user.id, "email": user.email, "role": user.role},
        session_id=session.id,
    )
    new_refresh_token = create_refresh_token(
        subject={"sub": user.id, "email": user.email},
        expires_delta=refresh_expires_delta,
        session_id=session.id,
    )

    user_repo.rotate_session_refresh_token(
        session=session,
        new_refresh_token_hash=hash_token(new_refresh_token),
        new_expires_at=new_refresh_expires_at,
    )

    permissions = list(ROLE_PERMISSIONS.get(user.role, set()))

    log_audit_event(
        actor_email=user.email,
        actor_role=user.role,
        action="AUTH_TOKEN_REFRESH",
        target_resource="auth:refresh",
        details="Access token refreshed successfully",
        request_id=request.headers.get("X-Request-ID"),
        event_type="AUTH_TOKEN_REFRESH",
        status="SUCCESS",
    )

    return TokenResponse(
        access_token=new_access_token,
        refresh_token=new_refresh_token,
        token_type="bearer",
        expires_in_seconds=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        user_id=user.id,
        email=user.email,
        username=user.username,
        full_name=user.full_name,
        role=user.role,
        permissions=permissions,
    )


@router.post("/auth/logout")
def logout(
    request: Request,
    payload: Optional[LogoutRequest] = Body(default=None),
    current_user: UserContext = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Terminate the current user session, revoke refresh tokens, and record audit event."""
    user_repo = UserRepository(db)

    if current_user.session_id:
        user_repo.revoke_session_by_id(
            current_user.session_id,
            user_id=current_user.user_id,
            reason="user_logout",
        )

    if payload and payload.refresh_token:
        try:
            ref_payload = decode_access_token(payload.refresh_token, expected_type="refresh")
        except ValueError as e:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=f"Invalid or expired refresh token: {str(e)}",
                headers={"WWW-Authenticate": "Bearer"},
            )
        if ref_payload.get("sub") != current_user.user_id:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Refresh token does not belong to the authenticated user.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        ref_sid = ref_payload.get("sid")
        if isinstance(ref_sid, str) and ref_sid.strip():
            user_repo.revoke_session_by_id(
                ref_sid,
                user_id=current_user.user_id,
                reason="user_logout",
            )

    log_audit_event(
        actor_email=current_user.email,
        actor_role=current_user.role,
        action="AUTH_LOGOUT",
        target_resource="auth:logout",
        details="User logged out and session revoked",
        request_id=request.headers.get("X-Request-ID"),
        event_type="AUTH_LOGOUT",
        status="SUCCESS",
    )
    return {"message": "Session terminated successfully"}


@router.get("/auth/me", response_model=UserProfileResponse)
def get_current_user_profile(
    current_user: UserContext = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Get current authenticated user identity, role, and permission grants."""
    user_repo = UserRepository(db)
    user = user_repo.get_by_id(current_user.user_id)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account associated with this token was not found.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return UserProfileResponse(
        user_id=user.id,
        email=user.email,
        username=user.username,
        name=user.full_name,
        role=user.role,
        permissions=list(current_user.permissions),
        is_active=user.is_active,
        created_at=user.created_at.isoformat() if user.created_at else None,
        last_login_at=user.last_login_at.isoformat() if user.last_login_at else None,
    )
