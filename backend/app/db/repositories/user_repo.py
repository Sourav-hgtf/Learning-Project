"""User Repository (TASK 17 - Production Authentication & RBAC)."""

from datetime import datetime, timedelta, timezone
from typing import Optional
from sqlalchemy.orm import Session
from sqlalchemy import func
from backend.app.db.models.user import User, UserSession


class UserRepository:
    def __init__(self, db: Session):
        self.db = db

    def get_by_id(self, user_id: str) -> Optional[User]:
        return self.db.query(User).filter(User.id == user_id).first()

    def get_by_email(self, email: str) -> Optional[User]:
        if not email:
            return None
        return self.db.query(User).filter(func.lower(User.email) == email.strip().lower()).first()

    def get_by_username(self, username: str) -> Optional[User]:
        if not username:
            return None
        return self.db.query(User).filter(func.lower(User.username) == username.strip().lower()).first()

    def get_all(self, limit: int = 100, offset: int = 0) -> list[User]:
        return self.db.query(User).order_by(User.created_at.asc()).offset(offset).limit(limit).all()

    def count_users(self) -> int:
        return self.db.query(User).count()

    def count_active_admins(self) -> int:
        return self.db.query(User).filter(
            User.role == "Admin",
            User.is_active.is_(True)
        ).count()

    def create_user(
        self,
        user_id: str,
        email: str,
        username: str,
        full_name: str,
        password_hash: str,
        role: str = "Viewer",
        is_active: bool = True,
    ) -> User:
        user = User(
            id=user_id,
            email=email.strip().lower(),
            username=username.strip().lower(),
            full_name=full_name.strip(),
            password_hash=password_hash,
            role=role,
            is_active=is_active,
            failed_login_attempts=0,
            locked_until=None,
            created_at=datetime.now(timezone.utc),
            updated_at=datetime.now(timezone.utc),
        )
        self.db.add(user)
        self.db.commit()
        self.db.refresh(user)
        return user

    def record_login_success(self, user: User) -> None:
        user.failed_login_attempts = 0
        user.locked_until = None
        user.last_login_at = datetime.now(timezone.utc)
        user.updated_at = datetime.now(timezone.utc)
        self.db.commit()
        self.db.refresh(user)

    def record_login_failure(self, user: User, max_attempts: int = 5, lockout_minutes: int = 15) -> bool:
        """Increment failed attempts and lock out if threshold exceeded. Returns True if locked."""
        user.failed_login_attempts += 1
        user.updated_at = datetime.now(timezone.utc)
        locked = False
        if user.failed_login_attempts >= max_attempts:
            user.locked_until = datetime.now(timezone.utc) + timedelta(minutes=lockout_minutes)
            locked = True
        self.db.commit()
        self.db.refresh(user)
        return locked

    def update_role(self, user: User, new_role: str) -> User:
        user.role = new_role
        user.updated_at = datetime.now(timezone.utc)
        self.db.commit()
        self.db.refresh(user)
        return user

    def update_status(self, user: User, is_active: bool) -> User:
        user.is_active = is_active
        user.updated_at = datetime.now(timezone.utc)
        self.db.commit()
        self.db.refresh(user)
        return user

    # ── Session & Refresh-Token Revocation Management ────────────────────────

    def create_session(
        self,
        session_id: str,
        user_id: str,
        refresh_token_hash: str,
        expires_at: datetime,
    ) -> UserSession:
        now = datetime.now(timezone.utc)
        session = UserSession(
            id=session_id,
            user_id=user_id,
            refresh_token_hash=refresh_token_hash,
            expires_at=expires_at,
            created_at=now,
            updated_at=now,
            revoked_at=None,
            revocation_reason=None,
        )
        self.db.add(session)
        self.db.commit()
        self.db.refresh(session)
        return session

    def get_session_by_id(self, session_id: str) -> Optional[UserSession]:
        if not session_id:
            return None
        return self.db.query(UserSession).filter(UserSession.id == session_id).first()

    def rotate_session_refresh_token(
        self,
        session: UserSession,
        new_refresh_token_hash: str,
        new_expires_at: datetime,
    ) -> UserSession:
        session.refresh_token_hash = new_refresh_token_hash
        session.expires_at = new_expires_at
        session.updated_at = datetime.now(timezone.utc)
        self.db.commit()
        self.db.refresh(session)
        return session

    def revoke_session(self, session: UserSession, reason: str = "user_logout") -> UserSession:
        if session.revoked_at is None:
            now = datetime.now(timezone.utc)
            session.revoked_at = now
            session.revocation_reason = reason
            session.updated_at = now
            self.db.commit()
            self.db.refresh(session)
        return session

    def revoke_session_by_id(
        self,
        session_id: str,
        user_id: Optional[str] = None,
        reason: str = "user_logout",
    ) -> Optional[UserSession]:
        session = self.get_session_by_id(session_id)
        if not session:
            return None
        if user_id is not None and session.user_id != user_id:
            return None
        return self.revoke_session(session, reason=reason)

    def revoke_all_user_sessions(self, user_id: str, reason: str = "account_deactivated") -> int:
        now = datetime.now(timezone.utc)
        count = (
            self.db.query(UserSession)
            .filter(
                UserSession.user_id == user_id,
                UserSession.revoked_at.is_(None),
            )
            .update(
                {
                    UserSession.revoked_at: now,
                    UserSession.revocation_reason: reason,
                    UserSession.updated_at: now,
                },
                synchronize_session=False,
            )
        )
        self.db.commit()
        return count
