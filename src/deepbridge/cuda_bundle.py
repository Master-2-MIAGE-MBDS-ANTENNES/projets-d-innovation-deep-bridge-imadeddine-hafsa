from __future__ import annotations

import json
import re
import tomllib
import zipfile
from pathlib import Path

from .sanitized import DICOM_UID_PATTERN


GPU_TEST_FILES = (
    "tests/test_cuda_benchmark.py",
    "tests/test_runtime.py",
    "tests/test_runner.py",
)
STATIC_FILES = (
    "pyproject.toml",
    "colab/deepbridge_totalseg_cuda.ipynb",
    "scripts/run_cuda_benchmark.sh",
    "docs/GUIDE_COLAB.md",
)
FORBIDDEN_SUFFIXES = {
    ".dcm",
    ".cab",
    ".xlsx",
    ".xls",
    ".nii",
    ".nii.gz",
    ".png",
    ".jpg",
    ".jpeg",
    ".log",
}
FORBIDDEN_PATH_PARTS = {
    ".venv",
    ".cache",
    "artifacts",
    "reports",
    "archive",
    "raw_cab",
    "extracted_sample",
    "excel",
    "nifti_sample",
    "roi_candidates",
    "__pycache__",
}
PATIENT_ALIAS_PATTERN = re.compile(r"\bpatient[_ -]?\d+\b", re.I)
PATIENT_DATE_PATTERN = re.compile(r"\b(?:19|20)\d{2}[-/]\d{2}[-/]\d{2}\b")
SENSITIVE_LOCAL_PATH_PATTERN = re.compile(
    "|".join(
        (
            "/Users/" + "imad",
            "dataset_" + "chu",
            "nifti_sample/" + "patient_",
            "extracted_" + "sample/",
        )
    ),
    re.I,
)


def cuda_runner_files(root: Path) -> list[Path]:
    files = [root / name for name in STATIC_FILES + GPU_TEST_FILES]
    files.extend(sorted((root / "config").rglob("*")))
    files.extend(sorted((root / "src" / "deepbridge").rglob("*.py")))
    return sorted({path for path in files if path.is_file()})


def validate_notebook_structure(path: Path) -> None:
    notebook_text = path.read_text(encoding="utf-8")
    notebook = json.loads(notebook_text)
    if notebook.get("nbformat") != 4:
        raise ValueError("Notebook must use nbformat 4")
    cells = notebook.get("cells")
    if not isinstance(cells, list) or len(cells) != 7:
        raise ValueError("Notebook must contain exactly seven linear cells")
    expected_headers = (
        "# CELL 1 — PREFLIGHT GPU/RUNTIME",
        "# CELL 2 — UPLOAD RUNNER ZIP",
        "# CELL 3 — DRY-RUN DEPENDENCIES",
        "# CELL 4 — INSTALL DEEPBRIDGE",
        "# CELL 5 — POST-INSTALL VALIDATION",
        "# CELL 6 — SHA + NIFTI UPLOAD",
        "# CELL 7 — REAL CUDA INFERENCE",
    )
    for cell, expected_header in zip(cells, expected_headers, strict=True):
        source = "".join(cell.get("source", []))
        if cell.get("cell_type") != "code" or not source.startswith(expected_header):
            raise ValueError(f"Notebook cell order mismatch: {expected_header}")
    code = "\n".join(
        "".join(cell.get("source", []))
        for cell in cells
        if cell.get("cell_type") == "code"
    )
    required = (
        "nvidia-smi",
        "torch.cuda.is_available",
        "TotalSegmentator",
        "files.upload()",
        "batch_cases.json",
        "load_batch_manifest",
        "match_source_files",
        "BatchCheckpoint",
        "for case in BATCH_CASES",
        "sha256",
        "run_cuda_case_benchmark",
        "files.download",
        "PREINSTALL_STACK",
        "POSTINSTALL_STACK",
        "deepbridge_colab_constraints.txt",
        "protected_constraints_text(PREINSTALL_STACK)",
        "build_constrained_pip_commands",
        "require_non_mutating_pip_plan",
        "require_unchanged_stack",
        "sys.path.insert(0, src_path)",
        "READY_FOR_MEDICAL_INPUT",
        "READY_FOR_INFERENCE",
        "verify_private_artifact_bundle",
        "verify_sanitized_result_bundle",
        "DOWNLOAD ALL PASS RESULTS BEFORE CLOSING THE RUNTIME",
        "TOTALSEG_BATCH_FINISHED",
    )
    missing = [token for token in required if token not in code]
    if missing:
        raise ValueError(f"Notebook required steps missing: {missing}")
    forbidden = (
        "drive.mount",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "API_KEY",
        "PatientName",
        "PatientID",
        "CODES",
        "python -m venv",
        ".venv",
        "--upgrade",
        "--force-reinstall",
    )
    found = [token for token in forbidden if token in code]
    if found:
        raise ValueError(f"Notebook forbidden content: {found}")
    if PATIENT_ALIAS_PATTERN.search(code):
        raise ValueError("Notebook contains a patient alias")
    if DICOM_UID_PATTERN.search(code):
        raise ValueError("Notebook contains a DICOM-like UID")
    notebook_requirements = (
        "Runtime Version 2026.07",
        "PREINSTALL_STACK['python'] != '3.12.13'",
        "DRY_RUN_APPROVED_NO_NUMPY_SCIPY_TORCH_REPLACEMENT",
        "str((bundle_root / 'src').resolve())",
        "upload exactly {len(BATCH_CASES)} NIfTI file(s)",
        "SKIPPED_ALREADY_VALIDATED",
    )
    missing_notebook_requirements = [
        token for token in notebook_requirements if token not in notebook_text
    ]
    if missing_notebook_requirements:
        raise ValueError(
            "Notebook runtime contract missing: "
            f"{missing_notebook_requirements}"
        )
    for cell in cells:
        if cell.get("cell_type") == "code":
            if cell.get("execution_count") is not None or cell.get("outputs"):
                raise ValueError("Notebook must be delivered without outputs")


def validate_cuda_runner_files(root: Path, files: list[Path]) -> list[str]:
    if not files:
        raise ValueError("CUDA runner bundle is empty")
    relative_names: list[str] = []
    for path in files:
        relative = path.relative_to(root)
        relative_names.append(relative.as_posix())
        lowered = relative.as_posix().lower()
        if path.is_symlink():
            raise ValueError(f"Symlink forbidden in CUDA runner bundle: {relative}")
        if any(part in FORBIDDEN_PATH_PARTS for part in relative.parts):
            raise ValueError(f"Sensitive path forbidden in CUDA runner bundle: {relative}")
        if any(lowered.endswith(suffix) for suffix in FORBIDDEN_SUFFIXES):
            raise ValueError(f"Medical/result extension forbidden: {relative}")
        if path.stat().st_size > 2 * 1024 * 1024:
            raise ValueError(f"Unexpectedly large code-review file: {relative}")
        raw = path.read_bytes()
        if len(raw) >= 132 and raw[128:132] == b"DICM":
            raise ValueError(f"DICOM payload detected: {relative}")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Non-text payload forbidden: {relative}") from exc
        if DICOM_UID_PATTERN.search(text):
            raise ValueError(f"DICOM-like UID value detected: {relative}")
        if PATIENT_ALIAS_PATTERN.search(text):
            raise ValueError(f"Patient alias value detected: {relative}")
        if PATIENT_DATE_PATTERN.search(text):
            raise ValueError(f"Patient/date-like value detected: {relative}")
        if SENSITIVE_LOCAL_PATH_PATTERN.search(text):
            raise ValueError(f"Sensitive local path detected: {relative}")
    expected_prefixes = {
        "pyproject.toml",
        "config/",
        "src/deepbridge/",
        "tests/",
        "colab/",
        "scripts/run_cuda_benchmark.sh",
        "docs/GUIDE_COLAB.md",
    }
    for name in relative_names:
        if not any(name == prefix or name.startswith(prefix) for prefix in expected_prefixes):
            raise ValueError(f"Unexpected bundle member: {name}")
    validate_notebook_structure(root / "colab/deepbridge_totalseg_cuda.ipynb")
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    segmentation = pyproject["project"]["optional-dependencies"]["segmentation"]
    if "TotalSegmentator==2.18.0" not in segmentation:
        raise ValueError("TotalSegmentator must remain pinned to 2.18.0")
    if any(requirement.lower().startswith("torch") for requirement in segmentation):
        raise ValueError("Direct torch pin would replace a compatible Colab CUDA stack")
    dependencies = pyproject["project"]["dependencies"]
    if "numpy>=1.26,<3" not in dependencies or "scipy>=1.13,<2" not in dependencies:
        raise ValueError("Colab-compatible NumPy/SciPy ranges are required")
    compatibility_code = (root / "src/deepbridge/colab_compat.py").read_text(
        encoding="utf-8"
    )
    command_requirements = (
        '"--dry-run"',
        '"--report"',
        '"--constraint"',
        '"-e"',
    )
    missing_command_requirements = [
        token for token in command_requirements if token not in compatibility_code
    ]
    if missing_command_requirements:
        raise ValueError(
            "Protected Colab pip command contract missing: "
            f"{missing_command_requirements}"
        )
    return sorted(relative_names)


def create_cuda_runner_bundle(root: Path, output_path: Path) -> list[str]:
    files = cuda_runner_files(root)
    members = validate_cuda_runner_files(root, files)
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for member in members:
            path = root / member
            info = zipfile.ZipInfo(member, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (0o755 if member.endswith(".sh") else 0o644) << 16
            archive.writestr(info, path.read_bytes())
    return members


def validate_cuda_runner_zip(path: Path, expected_members: list[str]) -> None:
    source_root = Path(__file__).resolve().parents[2]
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if names != expected_members:
            raise ValueError("CUDA runner ZIP member list differs from inspected list")
        for info in archive.infolist():
            if info.is_dir():
                raise ValueError(f"Unexpected directory entry in ZIP: {info.filename}")
            if info.file_size > 2 * 1024 * 1024:
                raise ValueError(f"Unexpectedly large ZIP member: {info.filename}")
            raw = archive.read(info)
            source = source_root / info.filename
            if not source.is_file() or raw != source.read_bytes():
                raise ValueError(
                    f"CUDA runner ZIP member differs from inspected source: {info.filename}"
                )
            if len(raw) >= 132 and raw[128:132] == b"DICM":
                raise ValueError(f"DICOM payload detected in ZIP: {info.filename}")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    destination = project_root / "deepbridge_cuda_runner.zip"
    inspected_members = create_cuda_runner_bundle(project_root, destination)
    validate_cuda_runner_zip(destination, inspected_members)
    print(destination)
    print(f"members={len(inspected_members)}")
