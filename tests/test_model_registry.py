from pathlib import Path

import pytest

from src.ml.model_registry import (
    FEATURE_VERSION,
    IncompatibleModelError,
    ModelMetadata,
    SUPPORTED_PROFILES,
    file_checksum,
    load_artifact,
)


def metadata(**overrides) -> ModelMetadata:
    values = {
        "name": "intensity",
        "version": "1.0.0",
        "feature_version": FEATURE_VERSION,
        "supported_profiles": SUPPORTED_PROFILES,
        "metrics": {"accuracy": 0.81},
        "calibration_error": 0.05,
        "release_status": "validated",
    }
    values.update(overrides)
    return ModelMetadata(**values)


def test_valid_metadata_passes_every_gate():
    assert metadata().validate() == ()
    assert metadata().supports("athlete")
    assert metadata().is_compatible(FEATURE_VERSION)


def test_incompatible_feature_version_is_rejected():
    problems = metadata(feature_version="features-v0").validate()
    assert "incompatible_feature_version" in problems


def test_unknown_profile_and_status_are_rejected():
    problems = metadata(
        supported_profiles=("general", "martian"),
        release_status="production",
    ).validate()
    assert "unknown_profile" in problems
    assert "unknown_release_status" in problems


def test_medical_model_requires_validation_calibration_and_profiles():
    problems = metadata(
        medical_use=True,
        release_status="candidate",
        calibration_error=0.4,
        supported_profiles=("general",),
    ).validate()
    assert "medical_model_not_validated" in problems
    assert "medical_model_not_calibrated" in problems
    assert "medical_model_missing_profiles" in problems


def test_validated_medical_model_passes():
    problems = metadata(medical_use=True).validate()
    assert problems == ()


def test_checksum_matches_and_detects_changes(tmp_path: Path):
    artifact = tmp_path / "model.joblib"
    artifact.write_bytes(b"version-1")
    checksum = file_checksum(artifact)
    assert checksum == file_checksum(artifact)

    loaded = load_artifact(artifact, metadata())
    assert loaded.checksum == checksum
    loaded.verify()

    artifact.write_bytes(b"version-2")
    with pytest.raises(IncompatibleModelError) as error:
        loaded.verify()
    assert error.value.reasons == ("model_checksum_mismatch",)


def test_missing_artifact_is_rejected_with_a_stable_reason(tmp_path: Path):
    with pytest.raises(IncompatibleModelError) as error:
        load_artifact(tmp_path / "absent.joblib", metadata())
    assert error.value.reasons == ("model_artifact_missing",)


def test_invalid_metadata_blocks_loading_before_io(tmp_path: Path):
    artifact = tmp_path / "model.joblib"
    artifact.write_bytes(b"x")
    with pytest.raises(IncompatibleModelError) as error:
        load_artifact(artifact, metadata(feature_version="features-v0"))
    assert "incompatible_feature_version" in error.value.reasons
