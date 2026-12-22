"""Security, Authentication, JWT, and PII Masking Utilities (TASK 17 Hardened).

Supports:
  - Cryptographically secure Access Tokens (short-lived)
  - Cryptographically secure Refresh Tokens (long-lived)
  - Strict Token Decoding & Claim Verification
  - Zero tolerance for mock bypasses
  - PII Masking for compliance (GDPR/CPRA)
"""

from datetime import datetime, timedelta, timezone
import hashlib
from typing import Any
import uuid
import jwt
from backend.app.core.config import ALLOWED_JWT_ALGORITHMS, settings


def hash_token(token: str) -> str:
    """Compute a deterministic SHA-256 hex digest for storing token references safely."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _build_token(
    subject: str | dict[str, Any],
    token_type: str,
    expires_delta: timedelta,
    session_id: str | None = None,
) -> str:
    now = datetime.now(timezone.utc)
    expire = now + expires_delta

    if isinstance(subject, dict):
        to_encode = subject.copy()
    else:
        to_encode = {"sub": str(subject)}

    if session_id:
        to_encode["sid"] = session_id

    to_encode.update({
        "iat": now,
        "exp": expire,
        "type": token_type,
        "jti": uuid.uuid4().hex,
    })

    if not isinstance(to_encode.get("sub"), str) or not to_encode["sub"].strip():
        raise ValueError("Token subject ('sub') must be a non-empty string.")

    return jwt.encode(to_encode, settings.get_jwt_secret, algorithm=settings.ALGORITHM)


def create_access_token(
    subject: str | dict[str, Any],
    expires_delta: timedelta | None = None,
    session_id: str | None = None,
) -> str:
    """Generate cryptographically signed JWT Access Token."""
    delta = expires_delta if expires_delta is not None else timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    return _build_token(subject, token_type="access", expires_delta=delta, session_id=session_id)


def create_refresh_token(
    subject: str | dict[str, Any],
    expires_delta: timedelta | None = None,
    session_id: str | None = None,
) -> str:
    """Generate cryptographically signed JWT Refresh Token."""
    delta = expires_delta if expires_delta is not None else timedelta(days=settings.REFRESH_TOKEN_EXPIRE_DAYS)
    return _build_token(subject, token_type="refresh", expires_delta=delta, session_id=session_id)


def decode_access_token(token: str, expected_type: str = "access") -> dict[str, Any]:
    """Strictly decode and validate JWT token claims, type, and signature."""
    if not token or not isinstance(token, str) or not token.strip():
        raise ValueError("Missing or malformed token")

    if settings.ALGORITHM not in ALLOWED_JWT_ALGORITHMS:
        raise ValueError("Unsupported JWT signing algorithm configuration")

    try:
        payload = jwt.decode(
            token,
            settings.get_jwt_secret,
            algorithms=[settings.ALGORITHM],
            options={"require": ["exp", "sub", "type"]},
        )
    except jwt.ExpiredSignatureError:
        raise ValueError("Token has expired")
    except jwt.MissingRequiredClaimError as exc:
        raise ValueError(f"Malformed token: missing required claim '{exc.claim}'")
    except jwt.InvalidTokenError:
        raise ValueError("Invalid token signature or payload")

    sub = payload.get("sub")
    if not isinstance(sub, str) or not sub.strip():
        raise ValueError("Malformed token: invalid subject claim")

    token_type = payload.get("type")
    if not isinstance(token_type, str) or not token_type:
        raise ValueError("Malformed token: missing token type claim")
    if expected_type and token_type != expected_type:
        raise ValueError(f"Invalid token type: expected {expected_type}, got {token_type}")

    return payload


def mask_name(name: str) -> str:
    """Mask customer full name for PII protection."""
    if not name:
        return "Customer"
    parts = name.split()
    masked_parts = [p[0] + "*" * (len(p) - 1) if len(p) > 1 else p for p in parts]
    return " ".join(masked_parts)


def mask_phone(phone: str) -> str:
    """Mask phone number: +91-98765-12345 -> +91-XXXXX-12345."""
    if not phone or len(phone) < 8:
        return "+XX-XXXXX-XXXX"
    return phone[:4] + "-XXXXX-" + phone[-4:]


def mask_email(email: str) -> str:
    """Mask email address: user123@example.com -> u***3@example.com."""
    if not email or "@" not in email:
        return "u***@example.com"
    name, domain = email.split("@", 1)
    if len(name) <= 2:
        masked_name = name[0] + "*"
    else:
        masked_name = name[0] + "*" * (len(name) - 2) + name[-1]
    return f"{masked_name}@{domain}"
