from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


CONNECTION_STATUSES = {
    "CONNECTED_OVERLAP",
    "CONNECTED_TOUCHING",
    "SMALL_GAP_REQUIRES_REVIEW",
    "DISCONNECTED",
    "INVALID",
}
GEOMETRY_STATUSES = {"GO_GEOMETRY", "NEED_SECOND_MODEL", "BLOCKED_DATA"}


@dataclass(frozen=True)
class SegmentMetrics:
    approximate_length_mm: float
    superior_inferior_extent_mm: float
    interior_axial_voxels_median: float
    persistent_thin_portion: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MaskPairMetrics:
    side: str
    cca_structure: str
    ica_structure: str
    overlap_voxels: int
    overlap_mm3: float
    cca_contact_voxels: int
    ica_contact_voxels: int
    neighboring_contact_voxels: int
    min_gap_mm: float
    endpoint_distance_mm: float
    union_components: int
    longitudinally_continuous: bool
    common_bbox_voxels: str
    common_bbox_extent_mm: list[float]
    laterality_coherent: bool
    small_gap_review_threshold_mm: float
    connection_status: str
    cca: SegmentMetrics
    ica: SegmentMetrics
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.side not in {"left", "right"}:
            raise ValueError(f"invalid_side:{self.side}")
        if self.connection_status not in CONNECTION_STATUSES:
            raise ValueError(f"invalid_connection_status:{self.connection_status}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GeometryGate:
    side: str
    status: str
    reasons: list[str]

    def __post_init__(self) -> None:
        if self.side not in {"left", "right"}:
            raise ValueError(f"invalid_side:{self.side}")
        if self.status not in GEOMETRY_STATUSES:
            raise ValueError(f"invalid_geometry_status:{self.status}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CrossSectionMeasurement:
    distance_mm: float
    area_mm2: float
    equivalent_diameter_mm: float
    min_diameter_mm: float | None = None
    max_diameter_mm: float | None = None
    local_radius_mm: float | None = None
    qc: str = "PASS"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class NascetCandidate:
    status: str
    candidate_pct: float | None
    d_min_mm: float | None
    d_reference_distal_ica_mm: float | None
    confidence: str
    reason: str
    classification: str = "RESEARCH_ONLY_EXPERIMENTAL_NOT_CLINICALLY_VALIDATED"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
