from __future__ import annotations

import json
import re
import stat
import zipfile
from pathlib import Path


GEOMETRY_RUNNER_MEMBERS = (
    "config/batch_cases.json",
    "colab/deepbridge_geometry_vmtk.ipynb",
    "docs/GUIDE_COLAB.md",
    "scripts/run_vmtk_geometry.sh",
    "src/deepbridge/batch.py",
    "src/deepbridge/geometry/nascet.py",
    "src/deepbridge/geometry/vmtk_runner.py",
)
FORBIDDEN_SUFFIXES = (
    ".dcm",
    ".nii",
    ".nii.gz",
    ".xlsx",
    ".xls",
    ".cab",
    ".png",
    ".jpg",
    ".pth",
    ".pt",
    ".vtp",
    ".csv",
)
FORBIDDEN_TEXT = (
    "API_KEY",
    "GOOGLE_APPLICATION_CREDENTIALS",
)
DICOM_UID = re.compile(r"(?<![\w.])\d+(?:\.\d+){3,}(?![\w.])")


def validate_geometry_notebook(path: Path) -> None:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cells = notebook.get("cells")
    if notebook.get("nbformat") != 4 or not isinstance(cells, list) or len(cells) != 7:
        raise ValueError("geometry_notebook_must_have_seven_cells")
    headers = (
        "# CELL 1 — LINUX GEOMETRY PREFLIGHT",
        "# CELL 2 — UPLOAD RUNNER AND FOUR VERIFIED PRIVATE BUNDLES",
        "# CELL 3 — SAFE RUNNER EXTRACTION",
        "# CELL 4 — ISOLATED CONDA-FORGE VMTK 1.5.0 ENVIRONMENT",
        "# CELL 5 — EXACT RUNTIME AND INPUT VALIDATION",
        "# CELL 6 — REAL VMTK GEOMETRY",
        "# CELL 7 — VERIFY AND DOWNLOAD BOTH RESULTS",
    )
    for cell, header in zip(cells, headers, strict=True):
        source = "".join(cell.get("source", []))
        if cell.get("cell_type") != "code" or not source.startswith(header):
            raise ValueError(f"geometry_notebook_cell_order:{header}")
        if cell.get("execution_count") is not None or cell.get("outputs"):
            raise ValueError("geometry_notebook_must_be_unexecuted")
    code = "\n".join("".join(cell["source"]) for cell in cells)
    required = (
        "Linux",
        "x86_64",
        "python=3.11",
        "vmtk=1.5.0",
        "--strict-channel-priority",
        "deepbridge_carotid_private_artifacts_case_",
        "deepbridge_cuda_private_artifacts_case_",
        "READY_FOR_REAL_GEOMETRY",
        "Processeur (CPU)",
        "TPU is not supported",
        "UPLOAD_CONTRACT_FAILED",
        "load_batch_manifest",
        "match_private_bundles",
        "BatchCheckpoint",
        "for case in BATCH_CASES",
        "VMTK_IMPORT_OK",
        "--side', side",
        "('left', 'right')",
        "stage_logs.json",
        "check=False",
        "DOWNLOAD ALL PASS RESULTS BEFORE CLOSING THE RUNTIME",
        "files.download(str(path))",
        "GEOMETRY_BATCH_FINISHED_WITH_HONEST_STATUS",
    )
    missing = [token for token in required if token not in code]
    if missing:
        raise ValueError(f"geometry_notebook_contract_missing:{missing}")
    forbidden = ("drive.mount", "CarotidAnalyzer()", "TotalSegmentator(", "MedSAM")
    found = [token for token in forbidden if token in code]
    if found:
        raise ValueError(f"geometry_notebook_forbidden:{found}")
    cell_six = "".join(cells[5]["source"])
    if "check=True" in cell_six:
        raise ValueError("geometry_notebook_cell_six_must_not_abort_on_side_failure")


def validate_geometry_runner_files(root: Path) -> list[str]:
    members: list[str] = []
    for name in GEOMETRY_RUNNER_MEMBERS:
        path = root / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"geometry_runner_file_missing_or_symlink:{name}")
        if name.casefold().endswith(FORBIDDEN_SUFFIXES):
            raise ValueError(f"geometry_runner_forbidden_suffix:{name}")
        raw = path.read_bytes()
        if len(raw) > 2 * 1024 * 1024:
            raise ValueError(f"geometry_runner_file_too_large:{name}")
        text = raw.decode("utf-8")
        found = [token for token in FORBIDDEN_TEXT if token in text]
        if found:
            raise ValueError(f"geometry_runner_forbidden_text:{name}:{found}")
        if DICOM_UID.search(text):
            raise ValueError(f"geometry_runner_dicom_uid:{name}")
        members.append(name)
    validate_geometry_notebook(root / "colab/deepbridge_geometry_vmtk.ipynb")
    return sorted(members)


def create_geometry_runner_bundle(root: Path, output: Path) -> list[str]:
    members = validate_geometry_runner_files(root)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in members:
            path = root / name
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (0o755 if name.endswith(".sh") else 0o644) << 16
            archive.writestr(info, path.read_bytes())
    return members


def validate_geometry_runner_zip(path: Path, expected: list[str]) -> None:
    source_root = Path(__file__).resolve().parents[2]
    with zipfile.ZipFile(path) as archive:
        if archive.namelist() != expected:
            raise ValueError("geometry_runner_zip_members_changed")
        for info in archive.infolist():
            if info.is_dir() or stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError(f"geometry_runner_zip_unsafe_member:{info.filename}")
            lowered = info.filename.casefold()
            if lowered.endswith(FORBIDDEN_SUFFIXES):
                raise ValueError(f"geometry_runner_zip_forbidden_member:{info.filename}")
            source = source_root / info.filename
            if not source.is_file() or archive.read(info) != source.read_bytes():
                raise ValueError(
                    f"geometry_runner_zip_member_differs_from_source:{info.filename}"
                )


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    destination = project_root / "deepbridge_geometry_runner.zip"
    inspected = create_geometry_runner_bundle(project_root, destination)
    validate_geometry_runner_zip(destination, inspected)
    print(destination)
    print(f"members={len(inspected)}")
