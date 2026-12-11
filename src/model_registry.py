"""Versioned model artifacts with provenance and compatibility gates.

A model may only be served when its checksum matches, its feature version is
compatible, its supported profiles are explicit, and it has passed the
release gates. Medical use additionally requires a validated, calibrated
model; otherwise the deterministic rules remain the only allowed path.
"""

from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path

FEATURE_VERSION = "features-v1"
SUPPORTED_PROFILES = ("general", "athlete", "older_adult", "chronic_condition")
RELEASE_STATUSES = ("candidate", "validated", "retired")
MAX_CALIBRATION_ERROR = 0.10


class IncompatibleModelError(RuntimeError):
    """Raised with a stable reason code when an artifact cannot be served."""

    def __init__(self, reasons: tuple[str, ...]):
        self.reasons = reasons
        super().__init__(", ".join(reasons))


@dataclass(frozen=True)
class ModelMetadata:
    name: str
    version: str
    feature_version: str = FEATURE_VERSION
    supported_profiles: tuple[str, ...] = SUPPORTED_PROFILES
    metrics: dict = field(default_factory=dict)
    calibration_error: float = 1.0
    release_status: str = "candidate"
    medical_use: bool = False

    def supports(self, profile: str) -> bool:
        return profile in self.supported_profiles

    def is_compatible(self, feature_version: str) -> bool:
        return self.feature_version == feature_version

    def validate(self) -> tuple[str, ...]:
        problems: list[str] = []
        if not self.name.strip():
            problems.append("missing_model_name")
        if not self.version.strip():
            problems.append("missing_model_version")
        if self.feature_version != FEATURE_VERSION:
            problems.append("incompatible_feature_version")
        if not self.supported_profiles:
            problems.append("missing_supported_profiles")
        unknown = set(self.supported_profiles) - set(SUPPORTED_PROFILES)
        if unknown:
            problems.append("unknown_profile")
        if self.release_status not in RELEASE_STATUSES:
            problems.append("unknown_release_status")
        if not 0.0 <= self.calibration_error <= 1.0:
            problems.append("calibration_error_out_of_range")
        if self.medical_use:
            if self.release_status != "validated":
                problems.append("medical_model_not_validated")
            if self.calibration_error > MAX_CALIBRATION_ERROR:
                problems.append("medical_model_not_calibrated")
            if set(self.supported_profiles) != set(SUPPORTED_PROFILES):
                problems.append("medical_model_missing_profiles")
        return tuple(problems)


@dataclass(frozen=True)
class ModelArtifact:
    path: Path
    metadata: ModelMetadata
    checksum: str

    def verify(self) -> None:
        """Raise when the artifact is unreadable or has changed on disk."""
        if not self.path.is_file():
            raise IncompatibleModelError(("model_artifact_missing",))
        if file_checksum(self.path) != self.checksum:
            raise IncompatibleModelError(("model_checksum_mismatch",))
        problems = self.metadata.validate()
        if problems:
            raise IncompatibleModelError(problems)


def file_checksum(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_artifact(path: Path, metadata: ModelMetadata) -> ModelArtifact:
    """Load an artifact only after its metadata passes every gate."""
    problems = metadata.validate()
    if problems:
        raise IncompatibleModelError(problems)
    if not path.is_file():
        raise IncompatibleModelError(("model_artifact_missing",))
    return ModelArtifact(
        path=path,
        metadata=metadata,
        checksum=file_checksum(path),
    )
