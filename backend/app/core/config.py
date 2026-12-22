"""Backend Configuration Settings and Environment Settings (TASK 10 Hardened, TASK 12 Observability)."""

from pathlib import Path
import re
from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


MIN_PRODUCTION_SECRET_LENGTH = 32
MIN_PRODUCTION_SECRET_UNIQUE_CHARS = 10
ALLOWED_JWT_ALGORITHMS = {"HS256", "HS384", "HS512"}

_INSECURE_SECRET_EXACT_VALUES = {
    "",
    "supersecret_key_change_in_production_environment_12345",
    "<set-in-environment>",
    "change_me",
    "changeme",
    "change-me",
    "secret",
    "secretkey",
    "secret_key",
    "your-secret-key",
    "your_secret_key",
    "dev-secret",
    "dev_secret",
    "default",
    "password",
    "12345",
    "test",
    "placeholder",
}

_PLACEHOLDER_SECRET_VALUES = {
    "<set-in-environment>",
    "change_me",
    "changeme",
    "your-secret-key",
    "your_secret_key",
}


def validate_jwt_secret(secret: str, *, is_production: bool) -> str:
    """Validate JWT signing secret without ever logging or echoing its value."""
    normalized = (secret or "").strip()
    if not normalized:
        raise ValueError(
            "JWT signing secret is not configured. Explicitly set JWT_SECRET_KEY or SECRET_KEY "
            "in the environment or .env file."
        )

    lowered = normalized.lower()
    if lowered in _PLACEHOLDER_SECRET_VALUES:
        raise ValueError(
            "JWT signing secret is still set to a placeholder value. "
            "Configure an explicit signing secret."
        )

    if is_production:
        if lowered in _INSECURE_SECRET_EXACT_VALUES:
            raise ValueError(
                "Production JWT signing secret is a known insecure default value. "
                "Generate a strong random secret (e.g., `openssl rand -hex 32`)."
            )
        if len(normalized) < MIN_PRODUCTION_SECRET_LENGTH:
            raise ValueError(
                f"Production JWT signing secret must be at least {MIN_PRODUCTION_SECRET_LENGTH} characters long."
            )
        if len(set(normalized)) < MIN_PRODUCTION_SECRET_UNIQUE_CHARS:
            raise ValueError(
                "Production JWT signing secret has insufficient entropy. "
                "Generate a strong random secret (e.g., `openssl rand -hex 32`)."
            )

    return normalized


SUPPORTED_SYNC_POSTGRES_DRIVERS = {"postgresql+psycopg", "postgresql+psycopg2"}


def normalize_database_url(url: str) -> str:
    """Normalize supported synchronous PostgreSQL/SQLite URLs without exposing credentials."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError("DATABASE_URL must be a non-empty string.")

    raw = url.strip()
    if "://" not in raw:
        raise ValueError(
            "DATABASE_URL must include a valid database scheme (e.g., postgresql+psycopg:// or sqlite:///...)."
        )

    scheme, rest = raw.split("://", 1)
    scheme_lower = scheme.lower()

    if scheme_lower in {"postgres", "postgresql"}:
        if not rest:
            raise ValueError("DATABASE_URL is missing host/database target.")
        return f"postgresql+psycopg://{rest}"

    if scheme_lower in SUPPORTED_SYNC_POSTGRES_DRIVERS:
        if not rest:
            raise ValueError("DATABASE_URL is missing host/database target.")
        return f"{scheme_lower}://{rest}"

    if scheme_lower.startswith("postgresql+"):
        raise ValueError(
            f"Unsupported PostgreSQL driver scheme '{scheme_lower}'. "
            "This application uses synchronous SQLAlchemy; supported drivers are psycopg and psycopg2."
        )

    if scheme_lower == "sqlite":
        if not rest:
            raise ValueError("SQLite DATABASE_URL is missing database path.")
        return f"sqlite://{rest}"

    raise ValueError(
        f"Unsupported database URL scheme '{scheme_lower}'. "
        "Supported schemes: postgresql, postgresql+psycopg, postgresql+psycopg2, postgres, sqlite."
    )


class Settings(BaseSettings):
    PROJECT_NAME: str = "Telecom Customer Churn Analysis Platform"
    VERSION: str = "1.0.0"
    API_V1_STR: str = "/api/v1"
    APP_ENV: str = "development"
    DEBUG: bool = False

    SECRET_KEY: str = ""
    JWT_SECRET_KEY: str = ""
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60  # Short-lived 1-hour access token
    REFRESH_TOKEN_EXPIRE_DAYS: int = 7  # 7 days refresh token
    MAX_FAILED_LOGIN_ATTEMPTS: int = 5
    ACCOUNT_LOCKOUT_MINUTES: int = 15

    @property
    def is_production(self) -> bool:
        return self.APP_ENV.strip().lower() in {"production", "prod"}

    @property
    def get_jwt_secret(self) -> str:
        raw_secret = self.JWT_SECRET_KEY.strip() or self.SECRET_KEY.strip()
        return validate_jwt_secret(raw_secret, is_production=self.is_production)

    @model_validator(mode="after")
    def validate_security_configuration(self) -> "Settings":
        if self.ALGORITHM not in ALLOWED_JWT_ALGORITHMS:
            raise ValueError(
                f"Unsupported JWT ALGORITHM '{self.ALGORITHM}'. "
                f"Must be one of: {sorted(ALLOWED_JWT_ALGORITHMS)}."
            )

        raw_secret = self.JWT_SECRET_KEY.strip() or self.SECRET_KEY.strip()
        if self.is_production:
            validate_jwt_secret(raw_secret, is_production=True)
        elif raw_secret and raw_secret.lower() in _PLACEHOLDER_SECRET_VALUES:
            raise ValueError(
                "JWT signing secret is still set to a placeholder value. "
                "Configure an explicit signing secret."
            )

        normalize_database_url(self.DATABASE_URL)

        return self

    ALLOWED_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://localhost:8000"
    MAX_REQUEST_SIZE_BYTES: int = 10 * 1024 * 1024  # 10 MB payload protection

    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    
    # Database Settings (TASK 20 Production PostgreSQL)
    DATABASE_URL: str = "postgresql+psycopg:///telecom_churn"
    DB_POOL_SIZE: int = 5
    DB_MAX_OVERFLOW: int = 10
    DB_POOL_TIMEOUT: int = 30
    DB_POOL_RECYCLE: int = 1800
    
    # Path to legacy/source SQLite database for data migration and verification
    DB_PATH: Path = DATA_DIR / "database" / "telecom_churn.db"
    
    @property
    def get_database_url(self) -> str:
        return normalize_database_url(self.DATABASE_URL)

    # ── Rate Limiting & Abuse Protection (TASK 19) ───────────────────────────
    RATE_LIMIT_ENABLED: bool = True
    RATE_LIMIT_AUTH_PER_MINUTE: int = 15
    RATE_LIMIT_PREDICTION_PER_MINUTE: int = 60
    RATE_LIMIT_READ_PER_MINUTE: int = 120
    RATE_LIMIT_ADMIN_PER_MINUTE: int = 30
    RATE_LIMIT_EXPORT_PER_MINUTE: int = 10

    # Pagination Protection
    DEFAULT_PAGE_SIZE: int = 20
    MAX_PAGE_SIZE: int = 100

    # Trusted Proxies for IP Resolution
    TRUSTED_PROXIES: str = "127.0.0.1,::1"

    # Security Headers
    ENABLE_HSTS: bool = False  # Set to True in production with TLS

    @property
    def trusted_proxy_list(self) -> list[str]:
        if not self.TRUSTED_PROXIES:
            return ["127.0.0.1", "::1"]
        return [ip.strip() for ip in self.TRUSTED_PROXIES.split(",") if ip.strip()]

    # ── Observability (TASK 12) ──────────────────────────────────────────────
    # LOG_LEVEL: Python logging level name (DEBUG, INFO, WARNING, ERROR, CRITICAL)
    LOG_LEVEL: str = "INFO"
    # LOG_FORMAT: "json" for production structured logs, "text" for human-readable dev output
    LOG_FORMAT: str = "json"
    # ENABLE_AUDIT_LOGGING: write business-event audit records to SQLite audit_logs table
    ENABLE_AUDIT_LOGGING: bool = True
    # ENABLE_METRICS: collect in-memory operational metrics exposed at /api/v1/metrics
    ENABLE_METRICS: bool = True
    # AUDIT_RETENTION_DAYS: purge audit records older than N days (0 = no automatic purge)
    AUDIT_RETENTION_DAYS: int = 90
    # REQUEST_ID_HEADER: primary header name used to propagate correlation IDs
    REQUEST_ID_HEADER: str = "X-Request-ID"

    @property
    def cors_origins(self) -> list[str]:
        """Parse comma-separated allowed origins for CORS middleware."""
        if not self.ALLOWED_ORIGINS:
            return ["http://localhost:5173", "http://127.0.0.1:5173"]
        return [origin.strip() for origin in self.ALLOWED_ORIGINS.split(",") if origin.strip()]

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )


settings = Settings()

