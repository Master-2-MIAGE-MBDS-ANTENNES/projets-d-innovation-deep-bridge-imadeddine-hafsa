from pathlib import Path


def test_gitignore_excludes_medical_data() -> None:
    root = Path(__file__).resolve().parents[1]
    ignore = (root / ".gitignore").read_text(encoding="utf-8")
    required = {
        "raw_cab/",
        "extracted_sample/",
        "excel/",
        "nifti_sample/",
        "roi_candidates/",
        "artifacts/",
        "reports/",
        "archive/",
        "*.dcm",
        "*.cab",
        "*.nii.gz",
        "*.xlsx",
        "deepbridge_code_review.zip",
        "deepbridge_code_review_bundle.md",
        "deepbridge_geometry_result_*.zip",
        "deepbridge_geometry_private_artifacts_*.zip",
        "artifacts_private/",
    }
    missing = sorted(pattern for pattern in required if pattern not in ignore)
    assert not missing, f"medical-data ignore patterns missing: {missing}"
