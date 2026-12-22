"""Seed Users Script (TASK 17 - Production Authentication & RBAC).

Creates canonical system users with bcrypt-hashed credentials across all defined roles.
"""

import argparse
import os
import sys
import uuid
from pathlib import Path

# Ensure project root is in python path
BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE_DIR))

from backend.app.core.config import settings
from backend.app.core.crypto import get_password_hash
from backend.app.db.base import Base
from backend.app.db.session import engine, SessionLocal
from backend.app.db.models.user import User
from backend.app.db.repositories.user_repo import UserRepository

SEED_USERS = [
    {
        "id": "usr-admin-001",
        "email": "samalsouravranjan@gmail.com",
        "username": "sourav",
        "full_name": "Dev Admin",
        "password": "SriSourav207",
        "role": "Admin",
    },
    {
        "id": "usr-retention-002",
        "email": "manager@telecom.com",
        "username": "retention_manager",
        "full_name": "John Retention",
        "password": "ManagerPassword123!",
        "role": "RetentionManager",
    },
    {
        "id": "usr-analyst-003",
        "email": "analyst@telecom.com",
        "username": "data_analyst",
        "full_name": "Alex DataAnalyst",
        "password": "AnalystPassword123!",
        "role": "Analyst",
    },
    {
        "id": "usr-model-004",
        "email": "modelmanager@telecom.com",
        "username": "model_manager",
        "full_name": "Morgan ML Engineer",
        "password": "ModelPassword123!",
        "role": "ModelManager",
    },
    {
        "id": "usr-ops-005",
        "email": "operations@telecom.com",
        "username": "operations_user",
        "full_name": "Sam Operations",
        "password": "OpsPassword123!",
        "role": "Operations",
    },
    {
        "id": "usr-viewer-006",
        "email": "viewer@telecom.com",
        "username": "viewer",
        "full_name": "Valerie Viewer",
        "password": "ViewerPassword123!",
        "role": "Viewer",
    },
    {
        "id": "usr-exec-007",
        "email": "executive@telecom.com",
        "username": "executive_user",
        "full_name": "Sarah Executive",
        "password": "Password123!",
        "role": "Executive",
    },
]


def seed_database_users():
    """Seed development/test demo accounts. Refuses to run in production."""
    if settings.is_production:
        raise RuntimeError(
            "Refusing to seed default/demo users in production. "
            "Use --bootstrap-admin with explicit environment credentials if initial admin creation is required."
        )

    print("Ensuring database tables exist...")
    Base.metadata.create_all(bind=engine)

    db = SessionLocal()
    repo = UserRepository(db)
    created_count = 0
    updated_count = 0

    try:
        for u in SEED_USERS:
            existing = repo.get_by_id(u["id"]) or repo.get_by_email(u["email"]) or repo.get_by_username(u["username"])
            if not existing:
                repo.create_user(
                    user_id=u["id"],
                    email=u["email"],
                    username=u["username"],
                    full_name=u["full_name"],
                    password_hash=get_password_hash(u["password"]),
                    role=u["role"],
                    is_active=True,
                )
                created_count += 1
                print(f"Created seed user: {u['email']} ({u['role']})")
            else:
                # Update role and password if not active
                existing.role = u["role"]
                existing.is_active = True
                existing.password_hash = get_password_hash(u["password"])
                db.commit()
                updated_count += 1
                print(f"Updated seed user: {u['email']} ({u['role']})")

        print(f"User seeding complete: {created_count} created, {updated_count} verified/updated.")
    finally:
        db.close()


def bootstrap_production_admin(
    email: str | None = None,
    username: str | None = None,
    password: str | None = None,
    full_name: str | None = None,
) -> None:
    """Create a single admin user from explicitly supplied secure credentials."""
    admin_email = (email if email is not None else os.getenv("BOOTSTRAP_ADMIN_EMAIL", "")).strip()
    admin_username = (username if username is not None else os.getenv("BOOTSTRAP_ADMIN_USERNAME", "")).strip()
    admin_password = password if password is not None else os.getenv("BOOTSTRAP_ADMIN_PASSWORD", "")
    admin_full_name = (full_name if full_name is not None else os.getenv("BOOTSTRAP_ADMIN_FULL_NAME", "Platform Administrator")).strip()

    if not admin_email or not admin_username or not admin_password:
        raise ValueError(
            "BOOTSTRAP_ADMIN_EMAIL, BOOTSTRAP_ADMIN_USERNAME, and BOOTSTRAP_ADMIN_PASSWORD must be explicitly provided."
        )
    if len(admin_password) < 12 or admin_password in {u["password"] for u in SEED_USERS}:
        raise ValueError("Bootstrap admin password must be at least 12 characters and must not be a demo password.")

    db = SessionLocal()
    repo = UserRepository(db)
    try:
        existing = repo.get_by_email(admin_email) or repo.get_by_username(admin_username)
        if existing:
            if existing.role != "Admin":
                raise RuntimeError(
                    f"Existing non-Admin account found for {admin_email}; refusing to overwrite or escalate role."
                )
            print(f"Admin account already exists for {admin_email}; skipping creation.")
            return
        repo.create_user(
            user_id=f"usr-admin-{uuid.uuid4().hex[:12]}",
            email=admin_email,
            username=admin_username,
            full_name=admin_full_name or "Platform Administrator",
            password_hash=get_password_hash(admin_password),
            role="Admin",
            is_active=True,
        )
        print(f"Bootstrapped admin user: {admin_email} (Admin)")
    finally:
        db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seed development users or bootstrap an explicit admin account.")
    parser.add_argument(
        "--bootstrap-admin",
        action="store_true",
        help="Create an admin user from BOOTSTRAP_ADMIN_* environment variables (safe for production).",
    )
    args = parser.parse_args()
    if args.bootstrap_admin:
        bootstrap_production_admin()
    else:
        seed_database_users()
