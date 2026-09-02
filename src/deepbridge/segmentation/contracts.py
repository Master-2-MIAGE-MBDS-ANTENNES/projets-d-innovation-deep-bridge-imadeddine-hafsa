from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


VALID_QC_STATUSES = {"PASS", "WARN", "FAIL"}
VALID_PROVENANCE_STATUSES = {
    "VERIFIED",
    "STALE_UNVERIFIED",
    "INCOMPLETE",
    "CHECKSUM_MISMATCH",
}
GEOMETRY_RESOLUTION_MODES = {"native", "standard"}
LOCALIZATION_RESOLUTION_MODES = GEOMETRY_RESOLUTION_MODES | {"fast", "fastest"}


@dataclass
class InferenceResult:
    """Machine-readable segmentation run contract.

    Provenance defaults are deliberately restrictive: a historical JSON can
    still be loaded, but it cannot silently become geometry eligible.
    """

    case_uid: str
    task: str
    requested_classes: list[str]
    device_requested: str
    device_used: str
    duration_seconds: float
    return_code: int
    output_dir: str
    log_path: str
    resolution_mode: str = "native"
    native_report_path: str = ""
    fallback_used: bool = False
    error: str = ""
    failure_category: str = ""
    source_nifti_sha256: str = ""
    totalsegmentator_version: str = ""
    command: list[str] = field(default_factory=list)
    run_config: dict[str, Any] = field(default_factory=dict)
    started_at_utc: str = ""
    completed_at_utc: str = ""
    mask_sha256: dict[str, str] = field(default_factory=dict)
    provenance_status: str = "STALE_UNVERIFIED"
    localization_eligible: bool = False
    geometry_eligible: bool = False

    def __post_init__(self) -> None:
        if self.provenance_status not in VALID_PROVENANCE_STATUSES:
            raise ValueError(f"Invalid provenance status: {self.provenance_status}")
        if self.resolution_mode not in LOCALIZATION_RESOLUTION_MODES | {
            "existing",
            "not_run",
        }:
            raise ValueError(f"Invalid resolution mode: {self.resolution_mode}")
        if self.provenance_status == "VERIFIED" and not all(
            (
                self.source_nifti_sha256,
                self.totalsegmentator_version,
                self.command,
                self.run_config,
                self.started_at_utc,
                self.completed_at_utc,
                self.mask_sha256,
                self.native_report_path,
            )
        ):
            raise ValueError("VERIFIED provenance requires the complete run contract")
        self._enforce_eligibility()

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "InferenceResult":
        """Load current or historical inference JSON conservatively."""
        current_fields = cls.__dataclass_fields__
        filtered = {key: value for key, value in payload.items() if key in current_fields}
        provenance_keys = (
            "source_nifti_sha256",
            "totalsegmentator_version",
            "command",
            "run_config",
            "started_at_utc",
            "completed_at_utc",
            "mask_sha256",
            "native_report_path",
        )
        if filtered.get("provenance_status") == "VERIFIED" and not all(
            filtered.get(key) for key in provenance_keys
        ):
            filtered["provenance_status"] = "STALE_UNVERIFIED"
            filtered["localization_eligible"] = False
            filtered["geometry_eligible"] = False
        result = cls(**filtered)
        mandatory = (
            result.source_nifti_sha256,
            result.totalsegmentator_version,
            result.command,
            result.run_config,
            result.started_at_utc,
            result.completed_at_utc,
            result.mask_sha256,
            result.native_report_path,
        )
        if not all(mandatory):
            result.provenance_status = "STALE_UNVERIFIED"
            result.localization_eligible = False
            result.geometry_eligible = False
        result._enforce_eligibility()
        return result

    def _enforce_eligibility(self) -> None:
        completed = self.return_code == 0 and self.provenance_status == "VERIFIED"
        self.localization_eligible = bool(
            completed and self.resolution_mode in LOCALIZATION_RESOLUTION_MODES
        )
        self.geometry_eligible = bool(
            completed and self.resolution_mode in GEOMETRY_RESOLUTION_MODES
        )

    def provenance_matches(
        self,
        *,
        case_uid: str,
        source_nifti_sha256: str,
        task: str,
        requested_classes: list[str],
        totalsegmentator_version: str,
        actual_mask_sha256: dict[str, str],
        native_report_exists: bool,
    ) -> bool:
        return bool(
            self.provenance_status == "VERIFIED"
            and self.case_uid == case_uid
            and self.source_nifti_sha256 == source_nifti_sha256
            and self.task == task
            and self.requested_classes == requested_classes
            and self.totalsegmentator_version == totalsegmentator_version
            and self.mask_sha256 == actual_mask_sha256
            and native_report_exists
            and self.command
            and self.run_config
            and self.started_at_utc
            and self.completed_at_utc
        )

    def mark_stale(self, reason: str) -> "InferenceResult":
        self.provenance_status = "STALE_UNVERIFIED"
        self.localization_eligible = False
        self.geometry_eligible = False
        if reason and reason not in self.error:
            self.error = ";".join(filter(None, [self.error, reason]))
        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MaskQCResult:
    case_uid: str
    structure: str
    technical_qc: str
    mask_exists: bool
    non_empty: bool
    voxel_count: int
    volume_mm3: float
    connected_components: int
    largest_component_fraction: float
    bounding_box: str
    geometry_matches_source: bool
    mask_values_finite: bool
    data_is_binary: bool
    source_values_finite: bool
    laterality_plausible: bool
    provenance_status: str = "STALE_UNVERIFIED"
    localization_eligible: bool = False
    geometry_eligible: bool = False
    warnings: list[str] = field(default_factory=list)
    critical_failures: list[str] = field(default_factory=list)
    preview_path: str = ""

    def __post_init__(self) -> None:
        if self.technical_qc not in VALID_QC_STATUSES:
            raise ValueError(f"Invalid technical QC status: {self.technical_qc}")
        if self.provenance_status not in VALID_PROVENANCE_STATUSES:
            raise ValueError(f"Invalid provenance status: {self.provenance_status}")
        if self.geometry_eligible and (
            self.technical_qc != "PASS" or self.provenance_status != "VERIFIED"
        ):
            raise ValueError("Geometry eligibility requires PASS technical QC and VERIFIED provenance")

    @property
    def status(self) -> str:
        """Compatibility alias; new exports use technical_qc."""
        return self.technical_qc

    @status.setter
    def status(self, value: str) -> None:
        if value not in VALID_QC_STATUSES:
            raise ValueError(f"Invalid technical QC status: {value}")
        self.technical_qc = value

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
