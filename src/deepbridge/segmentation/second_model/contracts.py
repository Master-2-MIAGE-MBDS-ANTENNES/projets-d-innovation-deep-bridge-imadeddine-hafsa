from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


UPSTREAM_REPOSITORY = "https://github.com/PepeEulzer/CarotidAnalyzer"
UPSTREAM_COMMIT = "4f7c7111c1f696bd257035a882badb90d0bb96ca"
UPSTREAM_LICENSE = "BSD-3-Clause"
WEIGHT_FILENAME = "seg_model_weights.pth"
WEIGHT_SHA256 = "d24a8526a05065b92ddabae5dfdc3507b927f0a296ed4323f7ec771829583285"

CAROTID_QC_STATUSES = {
    "CAROTID_SPECIFIC_PASS",
    "CAROTID_SPECIFIC_WARN",
    "CAROTID_SPECIFIC_FAIL",
}
SECOND_MODEL_GATE_STATUSES = {
    "GO_VMTK_LEFT",
    "GO_VMTK_RIGHT",
    "SECOND_MODEL_INSUFFICIENT_LEFT",
    "SECOND_MODEL_INSUFFICIENT_RIGHT",
}


@dataclass(frozen=True)
class CarotidModelProvenance:
    repository: str
    commit: str
    license: str
    weight_filename: str
    weight_sha256: str
    architecture: dict[str, Any]
    input_shape: tuple[int, int, int]
    nominal_fov_mm: tuple[float, float, float]
    preprocessing: dict[str, Any]
    labels: dict[int, str]
    executable_postprocessing: str
    paper: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


CAROTID_ANALYZER_PROVENANCE = CarotidModelProvenance(
    repository=UPSTREAM_REPOSITORY,
    commit=UPSTREAM_COMMIT,
    license=UPSTREAM_LICENSE,
    weight_filename=WEIGHT_FILENAME,
    weight_sha256=WEIGHT_SHA256,
    architecture={
        "framework": "MONAI",
        "name": "UNet",
        "spatial_dims": 3,
        "in_channels": 1,
        "out_channels": 3,
        "channels": [16, 32, 64, 128],
        "strides": [2, 2, 2],
        "num_res_units": 3,
        "norm": "INSTANCE",
    },
    input_shape=(120, 144, 248),
    nominal_fov_mm=(35.0, 45.0, 80.0),
    preprocessing={
        "roi_source": "physical midpoint of nearest verified CCA/ICA surfaces",
        "resampling": "cubic, matching executable upstream CropModule.py",
        "hu_window": [180.0, 650.0],
        "normalization": [0.0, 1.0],
        "total_segmentator_masks_are_image_input": False,
    },
    labels={0: "background", 1: "plaque", 2: "lumen"},
    executable_postprocessing=(
        "raw_argmax_only; upstream morphology closing/opening is deliberately disabled "
        "because it can alter continuity"
    ),
    paper="https://doi.org/10.1111/cgf.14808",
)


@dataclass(frozen=True)
class CarotidRoi:
    case_uid: str
    side: str
    center_ras_mm: tuple[float, float, float]
    cca_endpoint_ras_mm: tuple[float, float, float]
    ica_endpoint_ras_mm: tuple[float, float, float]
    source_shape: tuple[int, int, int]
    source_affine: tuple[tuple[float, ...], ...]
    output_shape: tuple[int, int, int]
    nominal_fov_mm: tuple[float, float, float]
    output_spacing_mm: tuple[float, float, float]
    output_affine: tuple[tuple[float, ...], ...]
    localization_prior_names: tuple[str, str]
    localization_only: bool = True

    def __post_init__(self) -> None:
        if self.side not in {"left", "right"}:
            raise ValueError(f"invalid_side:{self.side}")
        if not self.localization_only:
            raise ValueError("totalsegmentator_priors_must_be_localization_only")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MaskProperties:
    voxel_count: int
    connected_components: int
    largest_component_fraction: float
    physical_volume_mm3: float
    extent_mm: tuple[float, float, float]
    boundary_edge_contact: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CarotidQcResult:
    side: str
    status: str
    lumen: MaskProperties
    plaque: MaskProperties
    geometry_matches_source: bool
    cca_prior_coverage: float
    ica_prior_coverage: float
    gap_path_coverage: float
    distance_to_cca_mm: float | None
    distance_to_ica_mm: float | None
    one_component_connects_cca_to_ica: bool
    laterality_coherent: bool
    contralateral_prior_leakage_fraction: float | None
    high_density_leakage_fraction: float | None
    jugular_leakage_status: str
    critical_failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.side not in {"left", "right"}:
            raise ValueError(f"invalid_side:{self.side}")
        if self.status not in CAROTID_QC_STATUSES:
            raise ValueError(f"invalid_carotid_qc_status:{self.status}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SecondModelGate:
    side: str
    status: str
    reasons: list[str]

    def __post_init__(self) -> None:
        if self.side not in {"left", "right"}:
            raise ValueError(f"invalid_side:{self.side}")
        if self.status not in SECOND_MODEL_GATE_STATUSES:
            raise ValueError(f"invalid_second_model_gate_status:{self.status}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DerivedMaskProvenance:
    case_uid: str
    side: str
    structure: str
    source_sha256: str
    upstream_model_commit: str
    weight_sha256: str
    preprocessing_contract: dict[str, Any]
    original_affine: tuple[tuple[float, ...], ...]
    output_affine: tuple[tuple[float, ...], ...]
    inference_device: str
    runtime: dict[str, Any]
    mask_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
