from __future__ import annotations

import csv
import importlib.metadata
import json
import platform
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Iterable

from ..config import Settings, ensure_private_directory, make_private
from .contracts import InferenceResult, MaskQCResult


TASK_CONTRACT: dict[str, tuple[str, ...]] = {
    "total": (
        "common_carotid_artery_left",
        "common_carotid_artery_right",
    ),
    "headneck_bones_vessels": (
        "internal_carotid_artery_left",
        "internal_carotid_artery_right",
    ),
}
DISPLAY = {
    "common_carotid_artery_left": "CCA left",
    "common_carotid_artery_right": "CCA right",
    "internal_carotid_artery_left": "ICA left",
    "internal_carotid_artery_right": "ICA right",
}
NEXT_ACTIONS = {
    "BLOCKED_DATA": (
        "Corriger ou établir de façon non ambiguë la provenance DICOM→NIfTI et les "
        "checksums avant toute nouvelle segmentation."
    ),
    "BLOCKED_RESOURCES": (
        "Ne lancer aucune inférence tant que le préflight disque/RAM du mode natif "
        "standard n'est pas satisfait."
    ),
    "RETRY_TOTALSEG_CAPABLE_DEVICE": (
        "Relancer d'abord le plus petit cas en TotalSegmentator standard natif sur "
        "une station locale CUDA suffisamment dimensionnée, avec la même provenance."
    ),
    "NEED_SECOND_MODEL": (
        "Évaluer un second modèle de segmentation sous le même contrat de provenance "
        "et de QC, sans lancer la géométrie."
    ),
    "GO_GEOMETRY": (
        "Démarrer uniquement la géométrie expérimentale sur les masques natifs vérifiés; "
        "ce gate ne constitue pas une validation médicale."
    ),
}


@dataclass(frozen=True)
class VerdictDecision:
    global_verdict: str
    verdict_basis: list[str]
    next_action: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _duplicates(values: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    counts = Counter(values)
    return sorted(key for key, count in counts.items() if count > 1)


def exact_coverage_errors(
    manifest: list[dict[str, Any]],
    inference: list[InferenceResult],
    qc: list[MaskQCResult],
    task_contract: dict[str, tuple[str, ...]] | None = None,
) -> dict[str, list[str]]:
    contract = task_contract or TASK_CONTRACT
    case_uids = [str(record.get("case_uid", "")) for record in manifest]
    case_duplicates = sorted(
        value for value, count in Counter(case_uids).items() if value and count > 1
    )
    expected_inference = {
        (case_uid, task) for case_uid in case_uids for task in contract
    }
    actual_inference_list = [(item.case_uid, item.task) for item in inference]
    actual_inference = set(actual_inference_list)
    expected_qc = {
        (case_uid, structure)
        for case_uid in case_uids
        for structures in contract.values()
        for structure in structures
    }
    actual_qc_list = [(item.case_uid, item.structure) for item in qc]
    actual_qc = set(actual_qc_list)
    class_mismatches = []
    for item in inference:
        expected_classes = contract.get(item.task)
        if expected_classes is not None and (
            len(item.requested_classes) != len(expected_classes)
            or set(item.requested_classes) != set(expected_classes)
        ):
            class_mismatches.append(f"{item.case_uid}/{item.task}")
    encode = lambda values: [f"{case_uid}/{name}" for case_uid, name in sorted(values)]
    return {
        "duplicate_manifest_cases": case_duplicates,
        "duplicate_inference": encode(_duplicates(actual_inference_list)),
        "missing_inference": encode(expected_inference - actual_inference),
        "unexpected_inference": encode(actual_inference - expected_inference),
        "class_mismatches": sorted(class_mismatches),
        "duplicate_qc": encode(_duplicates(actual_qc_list)),
        "missing_qc": encode(expected_qc - actual_qc),
        "unexpected_qc": encode(actual_qc - expected_qc),
    }


def choose_global_verdict(
    manifest: list[dict[str, Any]],
    inference: list[InferenceResult],
    qc: list[MaskQCResult],
    task_contract: dict[str, tuple[str, ...]] | None = None,
) -> VerdictDecision:
    coverage = exact_coverage_errors(manifest, inference, qc, task_contract)
    data_failures = [
        str(record.get("case_uid", "unknown"))
        for record in manifest
        if record.get("qc_status") == "FAIL"
        or record.get("mapping_status") in {"AMBIGUOUS", "NOT_FOUND"}
        or (
            "conversion_provenance_status" in record
            and record.get("conversion_provenance_status") != "VERIFIED"
        )
    ]
    checksum_failures = [
        f"{item.case_uid}/{item.structure}"
        for item in qc
        if item.provenance_status == "CHECKSUM_MISMATCH"
        or "source_checksum_mismatch" in item.critical_failures
        or "mask_checksum_mismatch" in item.critical_failures
    ]
    integrity_keys = (
        "duplicate_manifest_cases",
        "duplicate_inference",
        "unexpected_inference",
        "class_mismatches",
        "duplicate_qc",
        "unexpected_qc",
    )
    integrity_errors = [key for key in integrity_keys if coverage[key]]
    if data_failures or checksum_failures or integrity_errors:
        basis = []
        if data_failures:
            basis.append(f"data_gate_failed:{len(data_failures)}")
        if checksum_failures:
            basis.append(f"checksum_mismatch:{len(checksum_failures)}")
        basis.extend(f"coverage_{key}:{len(coverage[key])}" for key in integrity_errors)
        return VerdictDecision("BLOCKED_DATA", basis, NEXT_ACTIONS["BLOCKED_DATA"])

    resource_failures = [
        item
        for item in inference
        if item.failure_category == "resources" or item.return_code in {74, 75}
    ]
    if resource_failures:
        preflight_only = bool(resource_failures) and all(
            item.device_used == "not_run" for item in resource_failures
        )
        verdict = "BLOCKED_RESOURCES" if preflight_only else "RETRY_TOTALSEG_CAPABLE_DEVICE"
        return VerdictDecision(
            verdict,
            [
                f"resource_limited_tasks:{len(resource_failures)}",
                "totalsegmentator_quality_not_evaluated_at_native_standard",
            ],
            NEXT_ACTIONS[verdict],
        )

    missing = coverage["missing_inference"] + coverage["missing_qc"]
    if missing:
        return VerdictDecision(
            "RETRY_TOTALSEG_CAPABLE_DEVICE",
            [f"exact_coverage_incomplete:{len(missing)}"],
            NEXT_ACTIONS["RETRY_TOTALSEG_CAPABLE_DEVICE"],
        )

    other_failures = [item for item in inference if item.return_code != 0]
    if other_failures:
        return VerdictDecision(
            "NEED_SECOND_MODEL",
            [f"native_model_output_failed:{len(other_failures)}"],
            NEXT_ACTIONS["NEED_SECOND_MODEL"],
        )

    low_resolution = [
        item for item in inference if item.resolution_mode not in {"native", "standard"}
    ]
    stale = [item for item in inference if item.provenance_status != "VERIFIED"]
    if low_resolution or stale:
        basis = []
        if low_resolution:
            basis.append(f"localization_only_resolution:{len(low_resolution)}")
        if stale:
            basis.append(f"stale_or_unverified_provenance:{len(stale)}")
        return VerdictDecision(
            "RETRY_TOTALSEG_CAPABLE_DEVICE",
            basis,
            NEXT_ACTIONS["RETRY_TOTALSEG_CAPABLE_DEVICE"],
        )

    not_geometry_eligible = [item for item in qc if not item.geometry_eligible]
    if not_geometry_eligible:
        return VerdictDecision(
            "NEED_SECOND_MODEL",
            [f"native_verified_masks_not_geometry_eligible:{len(not_geometry_eligible)}"],
            NEXT_ACTIONS["NEED_SECOND_MODEL"],
        )
    return VerdictDecision(
        "GO_GEOMETRY",
        ["exact_coverage_native_provenance_and_technical_qc_passed"],
        NEXT_ACTIONS["GO_GEOMETRY"],
    )


def write_reports(
    settings: Settings,
    manifest: list[dict[str, Any]],
    inference: list[InferenceResult],
    qc: list[MaskQCResult],
) -> str:
    csv_path = settings.path("benchmark_csv")
    md_path = settings.path("benchmark_md")
    verdict_path = settings.path("verdict_json")
    ensure_private_directory(csv_path.parent)
    rows = [result.to_dict() for result in qc]
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(
                {
                    **row,
                    "warnings": "|".join(row["warnings"]),
                    "critical_failures": "|".join(row["critical_failures"]),
                }
                for row in rows
            )
        make_private(csv_path)

    decision = choose_global_verdict(manifest, inference, qc)
    by_case: dict[str, dict[str, str]] = defaultdict(dict)
    for result in qc:
        by_case[result.case_uid][DISPLAY.get(result.structure, result.structure)] = (
            result.technical_qc
        )
    machine = {
        **decision.to_dict(),
        "environment": {
            "python": platform.python_version(),
            "totalsegmentator": importlib.metadata.version("TotalSegmentator"),
        },
        "cases": dict(sorted(by_case.items())),
        "inference": [result.to_dict() for result in inference],
        "qc": rows,
    }
    verdict_path.write_text(
        json.dumps(machine, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    make_private(verdict_path)

    lines = [
        "# Benchmark TotalSegmentator — carotides",
        "",
        f"**Verdict global : `{decision.global_verdict}`**",
        "",
        "Motifs : " + ", ".join(f"`{item}`" for item in decision.verdict_basis) + ".",
        "",
        "| case_uid | CCA left | CCA right | ICA left | ICA right |",
        "|---|---|---|---|---|",
    ]
    for case_uid, statuses in sorted(by_case.items()):
        lines.append(
            f"| `{case_uid}` | {statuses.get('CCA left', 'MISSING')} | "
            f"{statuses.get('CCA right', 'MISSING')} | "
            f"{statuses.get('ICA left', 'MISSING')} | "
            f"{statuses.get('ICA right', 'MISSING')} |"
        )
    lines.extend(["", "## Inférences", ""])
    for result in inference:
        lines.append(
            f"- `{result.case_uid}` / `{result.task}` : {result.duration_seconds:.1f} s, "
            f"device={result.device_used}, résolution={result.resolution_mode}, "
            f"code={result.return_code}, provenance={result.provenance_status}."
        )
    lines.extend(["", "## Action suivante unique", "", decision.next_action, ""])
    lines.append(
        "Ce verdict est un gate de prototype de recherche; il ne constitue ni une "
        "validation médicale ni une conclusion anatomique."
    )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    make_private(md_path)
    return decision.global_verdict
