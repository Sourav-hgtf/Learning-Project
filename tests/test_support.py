"""Synthetic test-only user fixtures and isolated DB helpers for the test suite.

Never imports or relies on production seed credentials from backend/scripts/seed_users.py.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.crypto import get_password_hash
from backend.app.db.base import Base
from backend.app.db.models.customer import Customer, CustomerScore
from backend.app.db.models.scoring_run import CustomerPredictionSnapshot, ScoringRun
from backend.app.db.models.segment import SegmentProfile
from backend.app.db.repositories.user_repo import UserRepository
from backend.app.db.session import SessionLocal

TEST_USERS = [
    {
        "id": "usr-test-admin-001",
        "email": "test-admin@example.com",
        "username": "test_admin",
        "full_name": "Test Admin User",
        "password": "TestAdminPass123!",
        "role": "Admin",
    },
    {
        "id": "usr-test-retention-002",
        "email": "test-manager@example.com",
        "username": "test_retention_manager",
        "full_name": "Test Retention Manager",
        "password": "TestManagerPass123!",
        "role": "RetentionManager",
    },
    {
        "id": "usr-test-analyst-003",
        "email": "test-analyst@example.com",
        "username": "test_analyst",
        "full_name": "Test Analyst User",
        "password": "TestAnalystPass123!",
        "role": "Analyst",
    },
    {
        "id": "usr-test-exec-004",
        "email": "test-executive@example.com",
        "username": "test_executive",
        "full_name": "Test Executive User",
        "password": "TestExecutivePass123!",
        "role": "Executive",
    },
    {
        "id": "usr-test-modelmgr-005",
        "email": "test-modelmanager@example.com",
        "username": "test_model_manager",
        "full_name": "Test Model Manager",
        "password": "TestModelPass123!",
        "role": "ModelManager",
    },
    {
        "id": "usr-test-ops-006",
        "email": "test-operations@example.com",
        "username": "test_operations",
        "full_name": "Test Operations User",
        "password": "TestOpsPass123!",
        "role": "Operations",
    },
    {
        "id": "usr-test-viewer-007",
        "email": "test-viewer@example.com",
        "username": "test_viewer",
        "full_name": "Test Viewer User",
        "password": "TestViewerPass123!",
        "role": "Viewer",
    },
]

TEST_USER_BY_ROLE = {u["role"]: u for u in TEST_USERS}


def seed_test_users_in_session(db: Session) -> None:
    """Idempotently seed synthetic test-only users and reset lockout state."""
    repo = UserRepository(db)
    for entry in TEST_USERS:
        existing = repo.get_by_id(entry["id"]) or repo.get_by_email(entry["email"])
        if existing is None:
            repo.create_user(
                user_id=entry["id"],
                email=entry["email"],
                username=entry["username"],
                full_name=entry["full_name"],
                password_hash=get_password_hash(entry["password"]),
                role=entry["role"],
                is_active=True,
            )
        else:
            existing.role = entry["role"]
            existing.is_active = True
            existing.failed_login_attempts = 0
            existing.locked_until = None
    db.commit()


def seed_test_users() -> None:
    """Seed synthetic test-only users into the configured SessionLocal database."""
    db = SessionLocal()
    try:
        seed_test_users_in_session(db)
    finally:
        db.close()


def create_isolated_sqlite_db(db_path: Path, *, include_users: bool = True):
    """Create an isolated SQLite engine and sessionmaker for self-contained tests."""
    test_engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    Base.metadata.create_all(bind=test_engine)
    if include_users:
        db = TestingSessionLocal()
        try:
            seed_test_users_in_session(db)
        finally:
            db.close()
    return test_engine, TestingSessionLocal


def seed_synthetic_customer_and_segment_data(db: Session, *, prefix: str = "SYN") -> list[str]:
    """Insert minimal deterministic synthetic customers, scores, segments, and snapshots."""
    shap_payload = json.dumps({
        "explanation_status": "AVAILABLE",
        "top_features": [
            {
                "feature": "tenure_months",
                "feature_name": "Tenure Months",
                "feature_value": "12",
                "importance": 0.25,
                "direction": "up",
                "contribution": 0.25,
                "impact": "Increase",
            }
        ],
    })
    rec_payload = json.dumps({
        "action_code": "DISC_10",
        "action_name": "Offer retention discount",
        "description": "10% retention discount",
        "roi_details": {
            "action_cost": 15.0,
            "expected_saved_revenue": 150.0,
            "net_saved_revenue": 135.0,
            "roi_pct": 900.0,
        },
        "actioned": False,
        "actioned_at": None,
    })

    records = [
        (f"{prefix}-001", "Alice Test", "555-0101", 0.86, "Critical", 86.0, 0, -1.2, 0.8),
        (f"{prefix}-002", "Bob Test", "555-0102", 0.68, "High", 68.0, 0, -0.5, 0.3),
        (f"{prefix}-003", "Carol Test", "555-0103", 0.14, "Low", 14.0, 1, 1.4, -0.6),
    ]
    cids = []
    for cid, name, phone, prob, tier, prio, cluster_id, px, py in records:
        cids.append(cid)
        db.add(Customer(
            customer_id=cid,
            name=name,
            phone=phone,
            email=f"{cid.lower()}@example.com",
            region="North",
            plan_tier="Standard",
            contract_type="Month-to-Month",
            payment_method="UPI",
            tenure_months=12,
            monthly_charges=75.0,
            total_charges=900.0,
            call_minutes_m1=240.0,
            call_minutes_m2=230.0,
            call_minutes_m3=220.0,
            data_gb_m1=12.0,
            data_gb_m2=11.0,
            data_gb_m3=10.0,
            recharge_count_m1=2,
            recharge_count_m2=2,
            recharge_count_m3=2,
            support_calls_m1=2,
            support_calls_m2=1,
            support_calls_m3=0,
        ))
        db.add(CustomerScore(
            customer_id=cid,
            name=name,
            phone=phone,
            email=f"{cid.lower()}@example.com",
            region="North",
            plan_tier="Standard",
            contract_type="Month-to-Month",
            payment_method="UPI",
            tenure_months=12,
            monthly_charges=75.0,
            total_charges=900.0,
            churn_probability=prob,
            risk_tier=tier,
            priority_score=prio,
            clv=900.0,
            usage_drop_call_pct=-0.1,
            usage_drop_data_pct=-0.1,
            support_calls_m1=2,
            cluster_id=cluster_id,
            pca_x=px,
            pca_y=py,
            shap_json=shap_payload,
            recommendation_json=rec_payload,
        ))

    db.add(SegmentProfile(
        cluster_id=0,
        cluster_name="High-Risk Month-to-Month",
        size=2,
        percentage=66.7,
        avg_tenure_months=12.0,
        avg_monthly_charges=75.0,
        avg_total_charges=900.0,
        avg_usage_drop_call_pct=-0.1,
        avg_usage_drop_data_pct=-0.1,
        avg_support_calls_m1=2.0,
        avg_churn_probability=0.77,
        actual_churn_rate=0.50,
        avg_clv=900.0,
        avg_priority_score=77.0,
        high_risk_count=1,
        critical_risk_count=1,
        health_score=32.0,
        health_status="At-Risk",
        risk_category="High Risk",
        recommended_strategy="Proactive Discount Offer",
        eligible_customers=2,
        estimated_campaign_cost=30.0,
        estimated_retention_opportunity=300.0,
        estimated_roi_pct=900.0,
    ))
    db.add(SegmentProfile(
        cluster_id=1,
        cluster_name="Loyal Low-Risk",
        size=1,
        percentage=33.3,
        avg_tenure_months=12.0,
        avg_monthly_charges=75.0,
        avg_total_charges=900.0,
        avg_usage_drop_call_pct=-0.1,
        avg_usage_drop_data_pct=-0.1,
        avg_support_calls_m1=2.0,
        avg_churn_probability=0.14,
        actual_churn_rate=0.0,
        avg_clv=900.0,
        avg_priority_score=14.0,
        high_risk_count=0,
        critical_risk_count=0,
        health_score=85.0,
        health_status="Healthy",
        risk_category="Low Risk",
        recommended_strategy="Standard Monitoring",
        eligible_customers=0,
        estimated_campaign_cost=0.0,
        estimated_retention_opportunity=0.0,
        estimated_roi_pct=0.0,
    ))

    run_id = f"run-{prefix.lower()}-001"
    db.add(ScoringRun(
        id=run_id,
        status="SUCCEEDED",
        model_name="Baseline_LogisticRegression",
        model_version="v1797987825",
        total_records=len(records),
        successful_records=len(records),
        failed_records=0,
    ))
    for cid, _, _, prob, tier, prio, cluster_id, _, _ in records:
        db.add(CustomerPredictionSnapshot(
            scoring_run_id=run_id,
            customer_id=cid,
            model_name="Baseline_LogisticRegression",
            model_version="v1797987825",
            churn_probability=prob,
            risk_tier=tier,
            priority_score=prio,
            clv=900.0,
            cluster_id=cluster_id,
            prediction_timestamp=datetime.now(timezone.utc),
            shap_json=shap_payload,
            recommendation_json=rec_payload,
        ))

    db.commit()
    return cids
