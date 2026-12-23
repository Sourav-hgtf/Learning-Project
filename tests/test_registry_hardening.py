"""Tests for Task 8.8 — Production Model Registry Hardening."""

import json
import multiprocessing
from pathlib import Path
import shutil
import pytest
from sklearn.dummy import DummyClassifier

from ml_engine.registry.model_registry import (
    LifecycleTransitionError,
    ModelNotFoundError,
    ModelRegistry,
    RegistryCorruptedError,
)
from ml_engine.schema import FEATURE_CONTRACT_VERSION, PREPROCESSING_VERSION, SCHEMA_VERSION

PRIMARY_STAGING = "v1797987825"
ROLLBACK_STAGING = "v1797987826"
LEGACY_VERSION = "v1788203728"


def _copy_two_candidates(tmp_path: Path) -> ModelRegistry:
    src_dir = Path("data/models")
    reg_dir = tmp_path / "models"
    reg_dir.mkdir(parents=True, exist_ok=True)
    src_meta = json.loads((src_dir / "registry_metadata.json").read_text(encoding="utf-8"))

    models_map = {}
    for ver in (PRIMARY_STAGING, ROLLBACK_STAGING):
        entry = dict(src_meta["models"][ver])
        art_name = Path(entry["artifact_path"]).name
        prep_name = Path(entry["preprocessor_path"]).name
        shutil.copy2(src_dir / art_name, reg_dir / art_name)
        shutil.copy2(src_dir / prep_name, reg_dir / prep_name)
        entry["artifact_path"] = str(reg_dir / art_name)
        entry["preprocessor_path"] = str(reg_dir / prep_name)
        models_map[ver] = entry

    (reg_dir / "registry_metadata.json").write_text(
        json.dumps({"models": models_map, "promoted_version": None}, indent=2),
        encoding="utf-8",
    )
    return ModelRegistry(registry_dir=reg_dir)


def _mp_worker_register(reg_dir_str: str, worker_idx: int, barrier) -> None:
    reg = ModelRegistry(registry_dir=Path(reg_dir_str))
    clf = DummyClassifier(strategy="most_frequent")
    clf.fit([[0.0], [1.0]], [0, 1])
    barrier.wait(timeout=15)
    reg.register_model(
        model=clf,
        model_name=f"MPWorker_{worker_idx}",
        version=f"v_mp_{worker_idx}",
        metrics={"precision": 0.7, "recall": 0.7, "f1": 0.7},
        feature_names=["tenure_months"],
        hyperparameters={"worker": worker_idx},
        promote=False,
        schema_version=SCHEMA_VERSION,
        feature_contract_version=FEATURE_CONTRACT_VERSION,
        preprocessing_version=PREPROCESSING_VERSION,
    )


def _mp_worker_fail_promotion(reg_dir_str: str, barrier) -> None:
    reg = ModelRegistry(registry_dir=Path(reg_dir_str))
    barrier.wait(timeout=15)
    try:
        reg.promote_model("v_nonexistent_model")
    except ModelNotFoundError:
        pass


# ── 1. Complete Artifact & Metadata Integrity During Promotion ────────────────

@pytest.mark.parametrize("via_transition", [False, True])
def test_promotion_rejects_tampered_classifier_and_preprocessor_and_metadata(tmp_path, via_transition):
    reg = _copy_two_candidates(tmp_path)
    # Establish an active baseline so we can verify failed promotions never change promoted_version
    reg.promote_model(ROLLBACK_STAGING)
    assert reg._load_metadata()["promoted_version"] == ROLLBACK_STAGING

    def _attempt():
        if via_transition:
            return reg.transition_lifecycle(PRIMARY_STAGING, "PRODUCTION")
        return reg.promote_model(PRIMARY_STAGING)

    meta = reg._load_metadata()
    art_path = Path(meta["models"][PRIMARY_STAGING]["artifact_path"])
    prep_path = Path(meta["models"][PRIMARY_STAGING]["preprocessor_path"])
    orig_art = art_path.read_bytes()
    orig_prep = prep_path.read_bytes()
    orig_entry = dict(meta["models"][PRIMARY_STAGING])

    # 1. Tampered classifier artifact
    art_path.write_bytes(orig_art + b"tamper")
    with pytest.raises((RegistryCorruptedError, LifecycleTransitionError)):
        _attempt()
    assert reg._load_metadata()["promoted_version"] == ROLLBACK_STAGING
    art_path.write_bytes(orig_art)

    # 2. Tampered preprocessor artifact
    prep_path.write_bytes(orig_prep + b"tamper")
    with pytest.raises((RegistryCorruptedError, LifecycleTransitionError)):
        _attempt()
    assert reg._load_metadata()["promoted_version"] == ROLLBACK_STAGING
    prep_path.write_bytes(orig_prep)

    # 3. Missing / mismatched classifier checksum metadata
    for bad_sha in ("", "0" * 64):
        m = reg._load_metadata()
        m["models"][PRIMARY_STAGING]["sha256"] = bad_sha
        reg._save_metadata(m)
        with pytest.raises((RegistryCorruptedError, LifecycleTransitionError)):
            _attempt()
        assert reg._load_metadata()["promoted_version"] == ROLLBACK_STAGING

    # 4. Missing / mismatched preprocessor checksum metadata
    for bad_sha in ("", "f" * 64):
        m = reg._load_metadata()
        m["models"][PRIMARY_STAGING] = dict(orig_entry)
        m["models"][PRIMARY_STAGING]["preprocessor_sha256"] = bad_sha
        reg._save_metadata(m)
        with pytest.raises((RegistryCorruptedError, LifecycleTransitionError)):
            _attempt()
        assert reg._load_metadata()["promoted_version"] == ROLLBACK_STAGING

    # 5. Incompatible schema_version
    m = reg._load_metadata()
    m["models"][PRIMARY_STAGING] = dict(orig_entry)
    m["models"][PRIMARY_STAGING]["schema_version"] = "99.0.0"
    reg._save_metadata(m)
    with pytest.raises(LifecycleTransitionError):
        _attempt()
    assert reg._load_metadata()["promoted_version"] == ROLLBACK_STAGING

    # 6. Incompatible preprocessing_version
    m = reg._load_metadata()
    m["models"][PRIMARY_STAGING] = dict(orig_entry)
    m["models"][PRIMARY_STAGING]["preprocessing_version"] = "99.0.0"
    reg._save_metadata(m)
    with pytest.raises(LifecycleTransitionError):
        _attempt()
    assert reg._load_metadata()["promoted_version"] == ROLLBACK_STAGING


# ── 2. Dedicated Rollback Operation ───────────────────────────────────────────

def test_rollback_model_switches_valid_versions_and_preserves_artifacts(tmp_path):
    reg = _copy_two_candidates(tmp_path)
    reg.promote_model(PRIMARY_STAGING)
    reg.promote_model(ROLLBACK_STAGING)

    pre_meta = reg._load_metadata()
    assert pre_meta["promoted_version"] == ROLLBACK_STAGING
    assert pre_meta["models"][PRIMARY_STAGING]["lifecycle_stage"] == "RETIRED"

    rolled_back = reg.rollback_model(PRIMARY_STAGING)
    assert rolled_back["lifecycle_stage"] == "PRODUCTION"
    assert rolled_back["status"] == "PROMOTED"

    post_meta = reg._load_metadata()
    assert post_meta["promoted_version"] == PRIMARY_STAGING
    assert post_meta["models"][ROLLBACK_STAGING]["lifecycle_stage"] == "RETIRED"
    assert post_meta["models"][ROLLBACK_STAGING]["status"] == "CANDIDATE"
    assert Path(post_meta["models"][PRIMARY_STAGING]["artifact_path"]).exists()
    assert Path(post_meta["models"][ROLLBACK_STAGING]["artifact_path"]).exists()


def test_rollback_model_rejects_invalid_targets_and_preserves_active_pointer(tmp_path):
    reg = _copy_two_candidates(tmp_path)
    reg.promote_model(PRIMARY_STAGING)
    reg.promote_model(ROLLBACK_STAGING)

    # Missing target
    with pytest.raises(ModelNotFoundError):
        reg.rollback_model("v_does_not_exist")
    assert reg._load_metadata()["promoted_version"] == ROLLBACK_STAGING

    meta = reg._load_metadata()
    art_path = Path(meta["models"][PRIMARY_STAGING]["artifact_path"])
    prep_path = Path(meta["models"][PRIMARY_STAGING]["preprocessor_path"])
    orig_art = art_path.read_bytes()
    orig_prep = prep_path.read_bytes()

    # Mismatched classifier checksum
    art_path.write_bytes(orig_art + b"bad")
    with pytest.raises(RegistryCorruptedError):
        reg.rollback_model(PRIMARY_STAGING)
    assert reg._load_metadata()["promoted_version"] == ROLLBACK_STAGING
    art_path.write_bytes(orig_art)

    # Mismatched preprocessor checksum
    prep_path.write_bytes(orig_prep + b"bad")
    with pytest.raises(RegistryCorruptedError):
        reg.rollback_model(PRIMARY_STAGING)
    assert reg._load_metadata()["promoted_version"] == ROLLBACK_STAGING
    prep_path.write_bytes(orig_prep)

    # Schema-incompatible target
    m = reg._load_metadata()
    m["models"][PRIMARY_STAGING]["schema_version"] = "99.0.0"
    reg._save_metadata(m)
    with pytest.raises(LifecycleTransitionError):
        reg.rollback_model(PRIMARY_STAGING)
    assert reg._load_metadata()["promoted_version"] == ROLLBACK_STAGING

    # Legacy unversioned model cannot be reactivated via rollback
    m = reg._load_metadata()
    m["models"][LEGACY_VERSION] = {
        "model_name": "LegacyRF",
        "version": LEGACY_VERSION,
        "artifact_path": str(art_path),
        "metrics": {"recall": 0.9},
        "feature_names": ["tenure_months"],
        "status": "CANDIDATE",
        "lifecycle_stage": "RETIRED",
    }
    reg._save_metadata(m)
    with pytest.raises(LifecycleTransitionError):
        reg.rollback_model(LEGACY_VERSION)
    assert reg._load_metadata()["promoted_version"] == ROLLBACK_STAGING


# ── 3. Cross-Process Multiprocessing Concurrency ──────────────────────────────

def test_multiprocessing_concurrent_registrations_do_not_lose_updates(tmp_path):
    reg_dir = tmp_path / "mp_registry"
    ModelRegistry(registry_dir=reg_dir)

    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(4)
    procs = [
        ctx.Process(target=_mp_worker_register, args=(str(reg_dir), i, barrier))
        for i in range(3)
    ]
    procs.append(ctx.Process(target=_mp_worker_fail_promotion, args=(str(reg_dir), barrier)))

    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=20)
        assert p.exitcode == 0

    reg = ModelRegistry(registry_dir=reg_dir)
    meta = reg._load_metadata()
    assert set(meta["models"].keys()) == {"v_mp_0", "v_mp_1", "v_mp_2"}
    assert list(reg_dir.glob("*.tmp")) == []
    assert (reg_dir / ".registry_metadata.lock").exists()


def test_live_production_pointer_remains_untouched():
    reg = ModelRegistry()
    assert reg._load_metadata().get("promoted_version") == LEGACY_VERSION
