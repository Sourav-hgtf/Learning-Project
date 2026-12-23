"""Model Registry Module (TICKET-207).

Manages model artifact persistence (.joblib/.pkl), SHA-256 checksums, and metadata versioning.
"""

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import tempfile
from typing import Any
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]
from backend.app.core.config import settings
from ml_engine.config import BASE_DIR, MODEL_REGISTRY_DIR
from ml_engine.schema import (
    FEATURE_CONTRACT_VERSION,
    PREPROCESSING_VERSION,
    SCHEMA_VERSION,
    check_preprocessing_compatibility,
    check_schema_compatibility,
)


LIFECYCLE_STAGES = (
    "TRAINED",
    "VALIDATED",
    "APPROVED",
    "STAGING",
    "PRODUCTION",
    "RETIRED",
)

_ALLOWED_LIFECYCLE_TRANSITIONS: dict[str, set[str]] = {
    "TRAINED": {"VALIDATED", "RETIRED"},
    "VALIDATED": {"APPROVED", "RETIRED"},
    "APPROVED": {"STAGING", "PRODUCTION", "RETIRED"},
    "STAGING": {"PRODUCTION", "RETIRED"},
    "PRODUCTION": {"RETIRED"},
    "RETIRED": {"APPROVED"},
}

LEGACY_STATUS_TO_LIFECYCLE: dict[str, str] = {
    "PROMOTED": "PRODUCTION",
    "PRODUCTION": "PRODUCTION",
    "CANDIDATE": "APPROVED",
    "APPROVED": "APPROVED",
    "VALIDATED": "VALIDATED",
    "STAGING": "STAGING",
    "TRAINED": "TRAINED",
    "RETIRED": "RETIRED",
}


class ModelNotFoundError(ValueError):
    """Raised when no active or requested model version exists in the registry."""


class RegistryCorruptedError(ValueError):
    """Raised when registry metadata is malformed, unreadable, or inconsistent."""


class LifecycleTransitionError(ValueError):
    """Raised when an invalid model lifecycle transition or unapproved promotion is requested."""


def model_embeds_preprocessor(model: Any) -> bool:
    """Return True only if the model is a Pipeline with a genuine fitted 'preprocessor' transformer step."""
    named_steps = getattr(model, "named_steps", None)
    if not isinstance(named_steps, dict) or len(named_steps) < 2:
        return False

    prep_step = named_steps.get("preprocessor")
    if prep_step is None or prep_step == "passthrough":
        return False
    if not callable(getattr(prep_step, "transform", None)):
        return False
    if isinstance(prep_step, ColumnTransformer) and not hasattr(prep_step, "transformers_"):
        return False
    return True


def model_requires_separate_preprocessor(model: Any, *, allow_dummy_double: bool = False) -> bool:
    """Standalone classifiers require a separate preprocessor; DummyClassifier is only exempt in non-prod unit tests."""
    if model_embeds_preprocessor(model):
        return False
    if isinstance(model, DummyClassifier) and allow_dummy_double and not settings.is_production:
        return False
    return True


def compute_file_sha256(filepath: Path | str) -> str:
    """Compute SHA-256 checksum hash of a binary file."""
    p = Path(filepath)
    if not p.exists():
        return ""
    sha256 = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


class ModelRegistry:
    """Artifact storage, SHA-256 checksum verification, and versioning registry for trained ML models."""

    def __init__(self, registry_dir: Path = MODEL_REGISTRY_DIR):
        self.registry_dir = registry_dir
        self.metadata_file = self.registry_dir / "registry_metadata.json"
        self._ensure_metadata_file()

    def _ensure_metadata_file(self):
        if not self.metadata_file.exists():
            self.registry_dir.mkdir(parents=True, exist_ok=True)
            with open(self.metadata_file, "w", encoding="utf-8") as f:
                json.dump({"models": {}, "promoted_version": None}, f, indent=2)

    def _load_metadata(self) -> dict[str, Any]:
        try:
            with open(self.metadata_file, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except json.JSONDecodeError as exc:
            raise RegistryCorruptedError("Model registry metadata contains invalid JSON.") from exc
        except OSError as exc:
            raise RegistryCorruptedError(f"Unable to read model registry metadata: {exc}") from exc

        if not isinstance(meta, dict) or not isinstance(meta.get("models"), dict):
            raise RegistryCorruptedError(
                "Model registry metadata has invalid structure (expected object with 'models' mapping)."
            )
        return meta

    def _lock_file_path(self) -> Path:
        return self.registry_dir / ".registry_metadata.lock"

    @contextmanager
    def _acquire_metadata_lock(self):
        """Acquire an exclusive cross-process file lock on the registry metadata lockfile."""
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        lock_path = self._lock_file_path()
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
        lock_file = os.fdopen(fd, "a+", encoding="utf-8")
        try:
            if fcntl is not None:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            yield
        finally:
            try:
                if fcntl is not None:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            finally:
                lock_file.close()

    @contextmanager
    def _metadata_transaction(self):
        """Execute a complete read-validate-mutate-persist cycle under one exclusive lock."""
        with self._acquire_metadata_lock():
            meta = self._load_metadata()
            yield meta

    def _write_metadata_unlocked(self, meta: dict[str, Any]):
        """Atomically write metadata while the caller already holds _acquire_metadata_lock()."""
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.registry_dir,
                prefix=".registry_metadata_",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = tmp_file.name
                json.dump(meta, tmp_file, indent=2)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())

            os.replace(tmp_path, self.metadata_file)
            tmp_path = None
        except Exception as exc:
            if tmp_path is not None:
                Path(tmp_path).unlink(missing_ok=True)
            raise RegistryCorruptedError(
                f"Failed to persist model registry metadata safely ({type(exc).__name__})."
            ) from exc

    def _save_metadata(self, meta: dict[str, Any]):
        with self._acquire_metadata_lock():
            self._write_metadata_unlocked(meta)

    def _serialize_artifact_path(self, path: Path) -> str:
        """Persist application-relative paths when inside BASE_DIR to remain portable across hosts/containers."""
        try:
            return path.resolve().relative_to(BASE_DIR.resolve()).as_posix()
        except ValueError:
            return str(path)

    def _resolve_artifact_path(self, m_info: dict[str, Any]) -> Path:
        raw_path = m_info.get("artifact_path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise RegistryCorruptedError("Model entry is missing a valid 'artifact_path'.")
        candidate = Path(raw_path)
        if candidate.exists():
            return candidate
        if not candidate.is_absolute():
            repo_relative = BASE_DIR / candidate
            if repo_relative.exists():
                return repo_relative
        # Support repositories moved to a different root directory
        relocated = self.registry_dir / candidate.name
        if relocated.exists():
            return relocated
        return candidate

    def register_model(
        self,
        model: Any,
        model_name: str,
        version: str,
        metrics: dict[str, Any],
        feature_names: list[str],
        hyperparameters: dict[str, Any],
        promote: bool = False,
        evaluation_run_id: str | None = None,
        schema_version: str | None = SCHEMA_VERSION,
        feature_contract_version: str | None = FEATURE_CONTRACT_VERSION,
        preprocessor: Any | None = None,
        preprocessing_version: str | None = PREPROCESSING_VERSION,
        dataset_id: str | None = None,
        dataset_version: str | None = None,
        dataset_checksum: str | None = None,
        training_timestamp: str | None = None,
        git_commit_sha: str | None = None,
        dependency_versions: dict[str, str] | None = None,
    ) -> str:
        """Register a trained model artifact, optional preprocessor artifact, SHA-256 checksums, and provenance."""
        artifact_filename = f"{model_name}_{version}.joblib"
        artifact_path = self.registry_dir / artifact_filename

        # Save artifact
        joblib.dump(model, artifact_path)
        sha256_hash = compute_file_sha256(artifact_path)

        preprocessor_path_str: str | None = None
        preprocessor_sha256: str | None = None
        prep_path: Path | None = None
        if preprocessor is not None:
            prep_filename = f"{model_name}_{version}_preprocessor.joblib"
            prep_path = self.registry_dir / prep_filename
            joblib.dump(preprocessor, prep_path)
            preprocessor_path_str = self._serialize_artifact_path(prep_path)
            preprocessor_sha256 = compute_file_sha256(prep_path)

        with self._metadata_transaction() as meta:
            has_metrics = isinstance(metrics, dict) and any(
                isinstance(metrics.get(k), (int, float)) for k in ("precision", "recall", "f1", "roc_auc", "pr_auc")
            )
            now_iso = datetime.now(timezone.utc).isoformat()
            candidate_entry = {
                "model_name": model_name,
                "version": version,
                "artifact_path": self._serialize_artifact_path(artifact_path),
                "sha256": sha256_hash,
                "preprocessor_path": preprocessor_path_str,
                "preprocessor_sha256": preprocessor_sha256,
                "preprocessing_version": preprocessing_version,
                "registered_at": now_iso,
                "training_timestamp": training_timestamp or now_iso,
                "evaluation_run_id": evaluation_run_id or f"eval-{version}",
                "schema_version": schema_version,
                "feature_contract_version": feature_contract_version,
                "dataset_id": dataset_id,
                "dataset_version": dataset_version,
                "dataset_checksum": dataset_checksum,
                "git_commit_sha": git_commit_sha,
                "dependency_versions": dependency_versions or {},
                "metrics": metrics,
                "feature_names": feature_names,
                "hyperparameters": hyperparameters,
                "status": "CANDIDATE",
                "lifecycle_stage": "APPROVED" if has_metrics else "TRAINED",
            }

            if promote:
                try:
                    self._validate_production_candidate(
                        candidate_entry,
                        version,
                        allow_retired=False,
                        integrity_exc_cls=LifecycleTransitionError,
                    )
                except Exception:
                    if version not in meta["models"]:
                        artifact_path.unlink(missing_ok=True)
                        if prep_path is not None:
                            prep_path.unlink(missing_ok=True)
                    raise
                meta["models"][version] = candidate_entry
                self._activate_production_version(meta, version)
            else:
                meta["models"][version] = candidate_entry

            self._write_metadata_unlocked(meta)
        return version

    def get_model(self, version: str | None = None) -> tuple[Any, dict[str, Any]]:
        """Retrieve model object and metadata by version or active promoted version."""
        meta = self._load_metadata()

        if version is None:
            m_info = self.get_active_model_info()
        else:
            if version not in meta["models"]:
                raise ModelNotFoundError(f"Model version '{version}' not found in registry.")
            m_info = meta["models"][version]
            if not isinstance(m_info, dict):
                raise RegistryCorruptedError(f"Metadata for model version '{version}' is corrupted.")

        art_path = self._resolve_artifact_path(m_info)
        if not art_path.exists():
            raise FileNotFoundError(f"Model artifact file '{art_path}' missing from disk.")

        model = joblib.load(art_path)
        return model, m_info

    def get_preprocessor(self, version: str | None = None) -> tuple[Any | None, dict[str, Any]]:
        """Retrieve and integrity-verify the persisted preprocessing artifact for a model version."""
        meta = self._load_metadata()
        if version is None:
            m_info = self.get_active_model_info()
        else:
            if version not in meta["models"]:
                raise ModelNotFoundError(f"Model version '{version}' not found in registry.")
            m_info = meta["models"][version]
            if not isinstance(m_info, dict):
                raise RegistryCorruptedError(f"Metadata for model version '{version}' is corrupted.")

        raw_prep_path = m_info.get("preprocessor_path")
        if not raw_prep_path:
            return None, m_info

        candidate = Path(raw_prep_path)
        if not candidate.exists() and not candidate.is_absolute():
            repo_relative = BASE_DIR / candidate
            candidate = repo_relative if repo_relative.exists() else candidate
        if not candidate.exists():
            relocated = self.registry_dir / candidate.name
            candidate = relocated if relocated.exists() else candidate
        if not candidate.exists():
            raise FileNotFoundError(f"Preprocessing artifact missing for model '{m_info.get('version')}'.")

        expected_hash = m_info.get("preprocessor_sha256")
        if isinstance(expected_hash, str) and expected_hash.strip():
            actual_hash = compute_file_sha256(candidate)
            if not actual_hash or not hmac.compare_digest(actual_hash, expected_hash.strip()):
                raise RegistryCorruptedError(
                    f"Preprocessing artifact checksum mismatch for model '{m_info.get('version')}'."
                )

        return joblib.load(candidate), m_info

    def get_active_model_info(self) -> dict[str, Any]:
        """Retrieve authoritative metadata dictionary for the active production model."""
        meta = self._load_metadata()
        version = meta.get("promoted_version")

        if not version:
            # Check if any model is explicitly marked PROMOTED
            promoted = [
                v for v, info in meta["models"].items()
                if isinstance(info, dict) and info.get("status") == "PROMOTED"
            ]
            if promoted:
                version = promoted[-1]

        if not version:
            raise ModelNotFoundError("No active promoted model found in registry.")

        if version not in meta["models"]:
            raise RegistryCorruptedError(
                f"Active promoted model version '{version}' does not exist in registry entries."
            )

        m_info = meta["models"][version]
        if not isinstance(m_info, dict) or not m_info.get("model_name") or not m_info.get("version"):
            raise RegistryCorruptedError(
                f"Active model metadata for version '{version}' is corrupted or incomplete."
            )
        return m_info

    def _resolve_preprocessor_path(self, m_info: dict[str, Any]) -> Path | None:
        raw_prep_path = m_info.get("preprocessor_path")
        if not isinstance(raw_prep_path, str) or not raw_prep_path.strip():
            return None
        prep_path = Path(raw_prep_path)
        if not prep_path.exists() and not prep_path.is_absolute():
            repo_relative = BASE_DIR / prep_path
            prep_path = repo_relative if repo_relative.exists() else prep_path
        if not prep_path.exists():
            relocated = self.registry_dir / prep_path.name
            prep_path = relocated if relocated.exists() else prep_path
        return prep_path

    def _verify_entry_integrity(self, m_info: dict[str, Any]) -> tuple[bool, str]:
        """Verify classifier and preprocessor existence and SHA-256 checksums."""
        try:
            art_path = self._resolve_artifact_path(m_info)
        except (ValueError, OSError) as exc:
            return False, str(exc)

        if not art_path.exists():
            return False, "Model artifact file is missing."

        expected_hash = m_info.get("sha256")
        if not isinstance(expected_hash, str) or not expected_hash.strip():
            return False, "Model artifact SHA-256 checksum metadata is missing."

        actual_hash = compute_file_sha256(art_path)
        if not actual_hash or not hmac.compare_digest(actual_hash, expected_hash.strip()):
            return False, "Model artifact SHA-256 checksum verification failed."

        raw_prep_path = m_info.get("preprocessor_path")
        expected_prep_hash = m_info.get("preprocessor_sha256")
        if raw_prep_path or expected_prep_hash:
            if not isinstance(raw_prep_path, str) or not raw_prep_path.strip():
                return False, "Preprocessing artifact path metadata is missing."
            if not isinstance(expected_prep_hash, str) or not expected_prep_hash.strip():
                return False, "Preprocessing artifact SHA-256 checksum metadata is missing."
            prep_path = self._resolve_preprocessor_path(m_info)
            if prep_path is None or not prep_path.exists():
                return False, "Preprocessing artifact file is missing."
            actual_prep_hash = compute_file_sha256(prep_path)
            if not actual_prep_hash or not hmac.compare_digest(actual_prep_hash, expected_prep_hash.strip()):
                return False, "Preprocessing artifact SHA-256 checksum verification failed."
        else:
            try:
                model_obj = joblib.load(art_path)
            except Exception as exc:
                return False, f"Unable to inspect model artifact for preprocessing requirements: {type(exc).__name__}."
            is_isolated_test_registry = self.registry_dir.resolve() != MODEL_REGISTRY_DIR.resolve()
            if model_requires_separate_preprocessor(model_obj, allow_dummy_double=is_isolated_test_registry):
                return False, "Standalone classifier requires a persisted preprocessor artifact and SHA-256 checksum."

        return True, "ok"

    def verify_integrity(self, version: str | None = None) -> bool:
        """Verify SHA-256 checksum and artifact presence for specified version or active model."""
        try:
            if version is None:
                m_info = self.get_active_model_info()
            else:
                meta = self._load_metadata()
                if version not in meta["models"]:
                    return False
                m_info = meta["models"][version]
                if not isinstance(m_info, dict):
                    return False
        except (ValueError, OSError):
            return False

        ok, _ = self._verify_entry_integrity(m_info)
        return ok

    def list_models(self) -> list[dict[str, Any]]:
        """List all registered models and metadata."""
        meta = self._load_metadata()
        models: list[dict[str, Any]] = []
        for version, m_info in meta["models"].items():
            if not isinstance(m_info, dict):
                raise RegistryCorruptedError(f"Metadata entry for version '{version}' is corrupted.")
            models.append(m_info)
        return models

    @staticmethod
    def resolve_lifecycle_stage(m_info: dict[str, Any]) -> str:
        """Resolve canonical lifecycle stage from explicit stage or legacy status."""
        raw_stage = m_info.get("lifecycle_stage")
        if isinstance(raw_stage, str) and raw_stage.upper() in LIFECYCLE_STAGES:
            return raw_stage.upper()
        raw_status = str(m_info.get("status", "CANDIDATE")).upper()
        return LEGACY_STATUS_TO_LIFECYCLE.get(raw_status, "TRAINED")

    def _validate_production_candidate(
        self,
        m_info: dict[str, Any],
        version: str,
        *,
        allow_retired: bool = False,
        integrity_exc_cls: type[ValueError] = RegistryCorruptedError,
    ) -> None:
        """Centralized validation enforced for every promotion or rollback to PRODUCTION."""
        current_stage = self.resolve_lifecycle_stage(m_info)
        allowed_stages = {"RETIRED", "APPROVED", "STAGING", "PRODUCTION"} if allow_retired else {"APPROVED", "STAGING", "PRODUCTION"}
        if current_stage not in allowed_stages:
            raise LifecycleTransitionError(
                f"Model '{version}' in stage '{current_stage}' must be VALIDATED/APPROVED before production promotion."
            )

        metrics = m_info.get("metrics")
        if not isinstance(metrics, dict) or not any(
            isinstance(metrics.get(k), (int, float)) for k in ("precision", "recall", "f1", "roc_auc", "pr_auc")
        ):
            raise LifecycleTransitionError(
                f"Cannot promote version '{version}' to PRODUCTION: evaluation metrics are required."
            )

        feature_names = m_info.get("feature_names")
        if not isinstance(feature_names, list) or not feature_names:
            raise LifecycleTransitionError(
                f"Cannot promote version '{version}': registered feature_names are missing or empty."
            )

        is_compat, compat_msg = check_schema_compatibility(
            schema_version=m_info.get("schema_version"),
            feature_contract_version=m_info.get("feature_contract_version"),
            expected_features=feature_names,
            allow_legacy_unversioned=False,
        )
        if not is_compat:
            raise LifecycleTransitionError(
                f"Cannot promote version '{version}' to PRODUCTION: {compat_msg}"
            )

        if "preprocessing_version" in m_info or m_info.get("preprocessor_path") or m_info.get("preprocessor_sha256"):
            prep_ok, prep_msg = check_preprocessing_compatibility(
                m_info.get("preprocessing_version"),
                allow_legacy_unversioned=False,
            )
            if not prep_ok:
                raise LifecycleTransitionError(
                    f"Cannot promote version '{version}' to PRODUCTION: {prep_msg}"
                )

        integrity_ok, integrity_msg = self._verify_entry_integrity(m_info)
        if not integrity_ok:
            if "missing" in integrity_msg and "checksum" not in integrity_msg and integrity_exc_cls is RegistryCorruptedError:
                raise FileNotFoundError(f"Cannot promote version '{version}': {integrity_msg}")
            raise integrity_exc_cls(f"Cannot promote version '{version}': {integrity_msg}")

    @staticmethod
    def _activate_production_version(meta: dict[str, Any], version: str) -> dict[str, Any]:
        for v, info in meta["models"].items():
            if isinstance(info, dict):
                if v == version:
                    info["status"] = "PROMOTED"
                    info["lifecycle_stage"] = "PRODUCTION"
                else:
                    was_promoted = info.get("status") == "PROMOTED" or info.get("lifecycle_stage") == "PRODUCTION"
                    info["status"] = "CANDIDATE"
                    if was_promoted:
                        info["lifecycle_stage"] = "RETIRED"
        meta["promoted_version"] = version
        return meta["models"][version]

    def transition_lifecycle(self, version: str, target_stage: str) -> dict[str, Any]:
        """Transition a model version along the validated lifecycle inside an exclusive lock."""
        target = target_stage.strip().upper()
        if target not in LIFECYCLE_STAGES:
            raise LifecycleTransitionError(
                f"Invalid lifecycle stage '{target_stage}'. Must be one of {LIFECYCLE_STAGES}."
            )

        with self._metadata_transaction() as meta:
            if version not in meta["models"]:
                raise ModelNotFoundError(f"Version '{version}' not found.")

            m_info = meta["models"][version]
            if not isinstance(m_info, dict):
                raise RegistryCorruptedError(f"Metadata for version '{version}' is corrupted.")

            current_stage = self.resolve_lifecycle_stage(m_info)
            if current_stage != target and target not in _ALLOWED_LIFECYCLE_TRANSITIONS.get(current_stage, set()):
                raise LifecycleTransitionError(
                    f"Invalid lifecycle transition for '{version}': {current_stage} -> {target}."
                )

            if target in {"VALIDATED", "APPROVED", "STAGING"}:
                metrics = m_info.get("metrics")
                if not isinstance(metrics, dict) or not any(
                    isinstance(metrics.get(k), (int, float)) for k in ("precision", "recall", "f1", "roc_auc", "pr_auc")
                ):
                    raise LifecycleTransitionError(
                        f"Cannot transition '{version}' to {target}: evaluation metrics are required."
                    )

            if target == "STAGING":
                integrity_ok, integrity_msg = self._verify_entry_integrity(m_info)
                if not integrity_ok:
                    raise LifecycleTransitionError(
                        f"Cannot transition '{version}' to {target}: {integrity_msg}"
                    )
                is_compat, compat_msg = check_schema_compatibility(
                    schema_version=m_info.get("schema_version"),
                    feature_contract_version=m_info.get("feature_contract_version"),
                    expected_features=m_info.get("feature_names"),
                    allow_legacy_unversioned=False,
                )
                if not is_compat:
                    raise LifecycleTransitionError(
                        f"Cannot transition '{version}' to {target}: {compat_msg}"
                    )
                if "preprocessing_version" in m_info or m_info.get("preprocessor_path") or m_info.get("preprocessor_sha256"):
                    prep_ok, prep_msg = check_preprocessing_compatibility(
                        m_info.get("preprocessing_version"),
                        allow_legacy_unversioned=False,
                    )
                    if not prep_ok:
                        raise LifecycleTransitionError(
                            f"Cannot transition '{version}' to {target}: {prep_msg}"
                        )

            if target == "PRODUCTION":
                self._validate_production_candidate(
                    m_info,
                    version,
                    allow_retired=False,
                    integrity_exc_cls=LifecycleTransitionError,
                )
                activated = self._activate_production_version(meta, version)
                self._write_metadata_unlocked(meta)
                return activated

            m_info["lifecycle_stage"] = target
            if target == "RETIRED":
                m_info["status"] = "RETIRED"
                if meta.get("promoted_version") == version:
                    meta["promoted_version"] = None
            else:
                m_info["status"] = "CANDIDATE"

            self._write_metadata_unlocked(meta)
            return m_info

    def promote_model(self, version: str) -> dict[str, Any]:
        """Promote an eligible model version to production after full integrity and compatibility checks."""
        with self._metadata_transaction() as meta:
            if version not in meta["models"]:
                raise ModelNotFoundError(f"Version '{version}' not found.")

            m_info = meta["models"][version]
            if not isinstance(m_info, dict):
                raise RegistryCorruptedError(f"Metadata for version '{version}' is corrupted.")

            self._validate_production_candidate(
                m_info,
                version,
                allow_retired=False,
                integrity_exc_cls=RegistryCorruptedError,
            )
            activated = self._activate_production_version(meta, version)
            self._write_metadata_unlocked(meta)
            return activated

    def rollback_model(self, target_version: str) -> dict[str, Any]:
        """Safely roll back production to a validated, integrity-verified target model version."""
        with self._metadata_transaction() as meta:
            if target_version not in meta["models"]:
                raise ModelNotFoundError(f"Version '{target_version}' not found.")

            m_info = meta["models"][target_version]
            if not isinstance(m_info, dict):
                raise RegistryCorruptedError(f"Metadata for version '{target_version}' is corrupted.")

            self._validate_production_candidate(
                m_info,
                target_version,
                allow_retired=True,
                integrity_exc_cls=RegistryCorruptedError,
            )
            activated = self._activate_production_version(meta, target_version)
            self._write_metadata_unlocked(meta)
            return activated
