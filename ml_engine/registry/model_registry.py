"""Model Registry Module (TICKET-207).

Manages model artifact persistence (.joblib/.pkl), SHA-256 checksums, and metadata versioning.
"""

from datetime import datetime, timezone
import hashlib
import hmac
import json
from pathlib import Path
from typing import Any
import joblib
from ml_engine.config import MODEL_REGISTRY_DIR


class ModelNotFoundError(ValueError):
    """Raised when no active or requested model version exists in the registry."""


class RegistryCorruptedError(ValueError):
    """Raised when registry metadata is malformed, unreadable, or inconsistent."""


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

    def _save_metadata(self, meta: dict[str, Any]):
        with open(self.metadata_file, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    def _resolve_artifact_path(self, m_info: dict[str, Any]) -> Path:
        raw_path = m_info.get("artifact_path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise RegistryCorruptedError("Model entry is missing a valid 'artifact_path'.")
        candidate = Path(raw_path)
        if candidate.exists():
            return candidate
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
    ) -> str:
        """Register a trained model artifact, SHA-256 checksum, and its metadata."""
        artifact_filename = f"{model_name}_{version}.joblib"
        artifact_path = self.registry_dir / artifact_filename

        # Save artifact
        joblib.dump(model, artifact_path)
        sha256_hash = compute_file_sha256(artifact_path)

        meta = self._load_metadata()
        meta["models"][version] = {
            "model_name": model_name,
            "version": version,
            "artifact_path": str(artifact_path),
            "sha256": sha256_hash,
            "registered_at": datetime.now(timezone.utc).isoformat(),
            "evaluation_run_id": evaluation_run_id or f"eval-{version}",
            "metrics": metrics,
            "feature_names": feature_names,
            "hyperparameters": hyperparameters,
            "status": "PROMOTED" if promote else "CANDIDATE",
        }

        if promote:
            # Demote previously promoted models
            for v, m_info in meta["models"].items():
                if v != version and isinstance(m_info, dict) and m_info.get("status") == "PROMOTED":
                    m_info["status"] = "CANDIDATE"
            meta["promoted_version"] = version

        self._save_metadata(meta)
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
            art_path = self._resolve_artifact_path(m_info)
        except (ValueError, OSError):
            return False

        if not art_path.exists():
            return False

        expected_hash = m_info.get("sha256")
        if not isinstance(expected_hash, str) or not expected_hash.strip():
            return False

        actual_hash = compute_file_sha256(art_path)
        return bool(actual_hash) and hmac.compare_digest(actual_hash, expected_hash.strip())

    def list_models(self) -> list[dict[str, Any]]:
        """List all registered models and metadata."""
        meta = self._load_metadata()
        models: list[dict[str, Any]] = []
        for version, m_info in meta["models"].items():
            if not isinstance(m_info, dict):
                raise RegistryCorruptedError(f"Metadata entry for version '{version}' is corrupted.")
            models.append(m_info)
        return models

    def promote_model(self, version: str) -> dict[str, Any]:
        """Promote a specific model version to production after verifying artifact presence."""
        meta = self._load_metadata()
        if version not in meta["models"]:
            raise ModelNotFoundError(f"Version '{version}' not found.")

        m_info = meta["models"][version]
        if not isinstance(m_info, dict):
            raise RegistryCorruptedError(f"Metadata for version '{version}' is corrupted.")

        art_path = self._resolve_artifact_path(m_info)
        if not art_path.exists():
            raise FileNotFoundError(f"Cannot promote version '{version}': artifact file is missing.")

        expected_hash = m_info.get("sha256")
        if isinstance(expected_hash, str) and expected_hash.strip():
            actual_hash = compute_file_sha256(art_path)
            if not hmac.compare_digest(actual_hash, expected_hash.strip()):
                raise RegistryCorruptedError(
                    f"Cannot promote version '{version}': SHA-256 checksum verification failed."
                )

        for v, info in meta["models"].items():
            if isinstance(info, dict):
                info["status"] = "PROMOTED" if v == version else "CANDIDATE"

        meta["promoted_version"] = version
        self._save_metadata(meta)
        return meta["models"][version]
