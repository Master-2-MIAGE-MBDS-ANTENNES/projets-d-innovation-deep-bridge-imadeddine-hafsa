from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from ...config import ensure_private_directory, make_private, make_tree_private
from .carotid_analyzer import CarotidAnalyzerAdapter, decode_prediction
from .contracts import (
    CAROTID_ANALYZER_PROVENANCE,
    DerivedMaskProvenance,
)
from .localization import (
    derive_carotid_roi,
    project_roi_mask_to_source,
    resample_source_to_roi,
)
from .io import sha256_file
from .qc import evaluate_carotid_specific_qc, second_model_geometry_gate
from .reporting import write_json_private, write_json_sanitized


PRIVATE_CLASSIFICATION = "SENSITIVE_DERIVED_MEDICAL_DATA — DO_NOT_SHARE"
EXPECTED_PRIORS = {
    side: (
        f"common_carotid_artery_{side}",
        f"internal_carotid_artery_{side}",
    )
    for side in ("left", "right")
}


class SecondModelRunError(RuntimeError):
    """The external second-model run cannot satisfy its provenance contract."""


def _load_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SecondModelRunError(f"invalid_json:{path.name}") from exc
    if not isinstance(payload, dict):
        raise SecondModelRunError(f"invalid_json_root:{path.name}")
    return payload


def discover_verified_priors(
    private_artifacts_root: Path,
    *,
    case_uid: str,
    source_sha256: str,
) -> dict[str, Path]:
    manifest_path = private_artifacts_root / "provenance_manifest.json"
    manifest = _load_json(manifest_path)
    if manifest.get("case_uid") != case_uid:
        raise SecondModelRunError("private_artifact_case_uid_mismatch")
    if manifest.get("source_fingerprint", {}).get("sha256") != source_sha256:
        raise SecondModelRunError("private_artifact_source_sha256_mismatch")
    expected_names = {
        name for names in EXPECTED_PRIORS.values() for name in names
    }
    records = {
        record.get("structure"): record
        for task in manifest.get("tasks", [])
        for record in task.get("masks", [])
        if record.get("structure") in expected_names
    }
    if set(records) != expected_names:
        missing = sorted(expected_names - set(records))
        raise SecondModelRunError(f"verified_priors_missing:{missing}")
    paths: dict[str, Path] = {}
    root = private_artifacts_root.resolve()
    for structure, record in records.items():
        path = (root / str(record["archive_path"])).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise SecondModelRunError(f"unsafe_or_missing_prior_path:{structure}")
        if sha256_file(path) != record.get("sha256"):
            raise SecondModelRunError(f"verified_prior_sha256_mismatch:{structure}")
        paths[structure] = path
    return paths


def _load_mask(path: Path) -> np.ndarray:
    return np.asanyarray(nib.load(str(path)).dataobj) == 1


def _save_mask(path: Path, mask: np.ndarray, source: nib.Nifti1Image) -> str:
    ensure_private_directory(path.parent)
    image = nib.Nifti1Image(mask.astype(np.uint8), source.affine, source.header.copy())
    image.set_data_dtype(np.uint8)
    image.set_qform(source.affine, code=int(source.header["qform_code"]))
    image.set_sform(source.affine, code=int(source.header["sform_code"]))
    nib.save(image, str(path))
    make_private(path)
    return sha256_file(path)


def _zip_tree(root: Path, output_zip: Path) -> Path:
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(item for item in root.rglob("*") if item.is_file()):
            archive.write(path, path.relative_to(root).as_posix())
    make_private(output_zip)
    return output_zip


def run_second_model(
    *,
    case_uid: str,
    source_path: Path,
    expected_source_sha256: str,
    total_seg_private_root: Path,
    weights_path: Path,
    output_root: Path,
    device: str = "cuda",
) -> dict[str, Any]:
    if sha256_file(source_path) != expected_source_sha256:
        raise SecondModelRunError("source_sha256_mismatch")
    priors = discover_verified_priors(
        total_seg_private_root,
        case_uid=case_uid,
        source_sha256=expected_source_sha256,
    )
    source = nib.load(str(source_path))
    source_hu = np.asarray(source.dataobj, dtype=np.float32)
    if not np.isfinite(source_hu).all():
        raise SecondModelRunError("source_contains_non_finite_values")

    adapter = CarotidAnalyzerAdapter(weights_path, device=device, require_cuda=True)
    private_stage = output_root / f"private_{case_uid}"
    sanitized_stage = output_root / f"sanitized_{case_uid}"
    if private_stage.exists() or sanitized_stage.exists():
        raise SecondModelRunError("output_stage_already_exists")
    ensure_private_directory(private_stage)
    ensure_private_directory(sanitized_stage)
    marker = private_stage / "SENSITIVE_DERIVED_MEDICAL_DATA_DO_NOT_SHARE.txt"
    marker.write_text(PRIVATE_CLASSIFICATION + "\n", encoding="utf-8")
    make_private(marker)

    side_results: dict[str, Any] = {}
    private_masks: list[dict[str, Any]] = []
    for side in ("left", "right"):
        cca_name, ica_name = EXPECTED_PRIORS[side]
        roi = derive_carotid_roi(
            case_uid=case_uid,
            side=side,
            source_path=source_path,
            cca_prior_path=priors[cca_name],
            ica_prior_path=priors[ica_name],
        )
        crop_hu = resample_source_to_roi(source_path, roi)
        prediction = adapter.infer(crop_hu)
        lumen_roi, plaque_roi = decode_prediction(prediction)
        lumen = project_roi_mask_to_source(lumen_roi, roi)
        plaque = project_roi_mask_to_source(plaque_roi, roi)

        mask_records: list[dict[str, Any]] = []
        for structure, mask in (("lumen", lumen), ("plaque", plaque)):
            if not mask.any():
                mask_records.append(
                    {
                        "structure": structure,
                        "status": "NOT_PRODUCED_EMPTY_MODEL_CLASS",
                        "archive_path": None,
                        "provenance": None,
                    }
                )
                continue
            archive_path = Path("masks") / f"carotid_{structure}_{side}.nii.gz"
            destination = private_stage / archive_path
            mask_sha256 = _save_mask(destination, mask, source)
            provenance = DerivedMaskProvenance(
                case_uid=case_uid,
                side=side,
                structure=structure,
                source_sha256=expected_source_sha256,
                upstream_model_commit=CAROTID_ANALYZER_PROVENANCE.commit,
                weight_sha256=CAROTID_ANALYZER_PROVENANCE.weight_sha256,
                preprocessing_contract=CAROTID_ANALYZER_PROVENANCE.preprocessing,
                original_affine=roi.source_affine,
                output_affine=roi.source_affine,
                inference_device=device,
                runtime=adapter.runtime,
                mask_sha256=mask_sha256,
            )
            record = {
                "structure": structure,
                "status": "PRODUCED",
                "archive_path": archive_path.as_posix(),
                "provenance": provenance.to_dict(),
            }
            mask_records.append(record)
            private_masks.append(record)

        cca = _load_mask(priors[cca_name])
        ica = _load_mask(priors[ica_name])
        other = "right" if side == "left" else "left"
        other_cca, other_ica = EXPECTED_PRIORS[other]
        contralateral = np.logical_or(
            _load_mask(priors[other_cca]), _load_mask(priors[other_ica])
        )
        qc = evaluate_carotid_specific_qc(
            side=side,
            source_hu=source_hu,
            source_affine=source.affine,
            lumen_mask=lumen,
            plaque_mask=plaque,
            cca_prior=cca,
            ica_prior=ica,
            cca_endpoint_ras_mm=roi.cca_endpoint_ras_mm,
            ica_endpoint_ras_mm=roi.ica_endpoint_ras_mm,
            contralateral_priors=contralateral,
        )
        gate = second_model_geometry_gate(qc)
        side_results[side] = {
            "roi": roi.to_dict(),
            "qc": qc.to_dict(),
            "geometry_gate": gate.to_dict(),
            "masks": mask_records,
        }

    private_manifest = {
        "schema_version": 1,
        "classification": PRIVATE_CLASSIFICATION,
        "case_uid": case_uid,
        "source_fingerprint": {"sha256": expected_source_sha256},
        "model": CAROTID_ANALYZER_PROVENANCE.to_dict(),
        "runtime": adapter.runtime,
        "sides": side_results,
        "masks": private_masks,
        "historical_totalsegmentator_artifacts_modified": False,
        "inference_input": "original_cta_nifti",
        "localization_priors_only": True,
    }
    write_json_private(private_stage / "provenance_manifest.json", private_manifest)

    sanitized = {
        "schema_version": 1,
        "classification": "EXTERNAL_SANITIZED_REVIEW_ONLY",
        "case_uid": case_uid,
        "model": {
            "name": "CarotidAnalyzer",
            "upstream_commit": CAROTID_ANALYZER_PROVENANCE.commit,
            "weight_sha256": CAROTID_ANALYZER_PROVENANCE.weight_sha256,
            "labels": CAROTID_ANALYZER_PROVENANCE.labels,
        },
        "sides": {
            side: {
                "qc": result["qc"],
                "geometry_gate": result["geometry_gate"],
                "geometry_execution": "NOT_EXECUTED_IN_SECOND_MODEL_RUNNER",
                "nascet": "NOT_COMPUTABLE_UNTIL_VALID_CENTERLINE",
                "ecst": "NOT_COMPUTABLE",
            }
            for side, result in side_results.items()
        },
        "contains_masks": False,
        "contains_source": False,
        "limitations": [
            "research_only_not_clinically_validated",
            "model_output_requires_qc_and_expert_review",
            "no_stenosis_value_is_computed_by_this_runner",
        ],
    }
    write_json_sanitized(sanitized_stage / "second_model_result.json", sanitized)
    make_tree_private(private_stage)
    make_tree_private(sanitized_stage)
    private_zip = output_root / f"deepbridge_carotid_private_artifacts_{case_uid}.zip"
    sanitized_zip = output_root / f"deepbridge_carotid_result_{case_uid}.zip"
    _zip_tree(private_stage, private_zip)
    _zip_tree(sanitized_stage, sanitized_zip)
    shutil.rmtree(private_stage)
    shutil.rmtree(sanitized_stage)
    return {
        "case_uid": case_uid,
        "sanitized_bundle": sanitized_zip.name,
        "sanitized_bundle_sha256": sha256_file(sanitized_zip),
        "private_bundle": private_zip.name,
        "private_bundle_sha256": sha256_file(private_zip),
        "sides": {
            side: {
                "qc": result["qc"]["status"],
                "geometry_gate": result["geometry_gate"]["status"],
            }
            for side, result in side_results.items()
        },
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the pinned carotid second model")
    parser.add_argument("--case-uid", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--expected-source-sha256", required=True)
    parser.add_argument("--totalseg-private-root", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    result = run_second_model(
        case_uid=args.case_uid,
        source_path=args.source,
        expected_source_sha256=args.expected_source_sha256,
        total_seg_private_root=args.totalseg_private_root,
        weights_path=args.weights,
        output_root=args.output_root,
        device=args.device,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
