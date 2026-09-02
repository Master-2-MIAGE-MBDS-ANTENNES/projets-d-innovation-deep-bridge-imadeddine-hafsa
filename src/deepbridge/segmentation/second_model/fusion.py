from __future__ import annotations


class FusionGuardError(RuntimeError):
    """A fusion request would fabricate an unverified vascular connection."""


def authorize_transition_fusion(
    *,
    carotid_specific_qc_status: str,
    one_component_connects_cca_to_ica: bool,
    transition_overlap_voxels: int,
    transition_distance_mm: float,
) -> None:
    if carotid_specific_qc_status not in {
        "CAROTID_SPECIFIC_PASS",
        "CAROTID_SPECIFIC_WARN",
    }:
        raise FusionGuardError("fusion_forbidden_primary_qc_failed")
    if not one_component_connects_cca_to_ica:
        raise FusionGuardError("fusion_forbidden_no_verified_lumen_connection")
    if transition_overlap_voxels <= 0 or transition_distance_mm != 0.0:
        raise FusionGuardError("fusion_forbidden_unverified_transition")
