from __future__ import annotations

import json
import re
import stat
import zipfile
from pathlib import Path


STATIC_MEMBERS = (
    "pyproject.toml",
    "config/batch_cases.json",
    "colab/deepbridge_carotid_second_model.ipynb",
    "docs/GUIDE_COLAB.md",
    "scripts/run_carotid_second_model.sh",
    "src/deepbridge/__init__.py",
    "src/deepbridge/config.py",
    "src/deepbridge/colab_compat.py",
    "src/deepbridge/batch.py",
    "src/deepbridge/second_model_bundle.py",
    "src/deepbridge/segmentation/__init__.py",
    "tests/test_second_model.py",
    "tests/test_second_model_bundle.py",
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
    ".jpeg",
    ".pth",
    ".pt",
    ".log",
)
FORBIDDEN_PATH_PARTS = {
    ".venv",
    ".cache",
    "artifacts",
    "artifacts_private",
    "reports",
    "nifti_sample",
    "raw_cab",
    "excel",
    "__pycache__",
}
DICOM_UID_VALUE = re.compile(r"(?<![\w.])\d+(?:\.\d+){3,}(?![\w.])")
PRIVATE_PATH = re.compile(
    "|".join(
        (
            "/" + "Users/",
            "/" + "home/",
            "/" + "mnt/",
            r"[A-Za-z]:\\(?:Users|Documents|Desktop)\\",
        )
    )
)


def second_model_runner_files(root: Path) -> list[Path]:
    files = [root / member for member in STATIC_MEMBERS]
    files.extend(
        sorted(
            (root / "src/deepbridge/segmentation/second_model").glob("*.py")
        )
    )
    missing = [path.relative_to(root).as_posix() for path in files if not path.is_file()]
    if missing:
        raise ValueError(f"second_model_runner_files_missing:{missing}")
    return sorted(set(files))


def validate_second_model_notebook(path: Path) -> None:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cells = notebook.get("cells")
    if notebook.get("nbformat") != 4 or not isinstance(cells, list) or len(cells) != 7:
        raise ValueError("second_model_notebook_must_have_seven_cells")
    headers = (
        "# CELL 1 — PREFLIGHT GPU/RUNTIME",
        "# CELL 2 — UPLOAD SECOND-MODEL RUNNER",
        "# CELL 3 — PROTECTED DEPENDENCY DRY-RUN",
        "# CELL 4 — INSTALL AND VALIDATE",
        "# CELL 5 — PINNED CHECKPOINT",
        "# CELL 6 — VERIFIED PRIVATE INPUTS",
        "# CELL 7 — CAROTID-SPECIFIC CUDA INFERENCE",
    )
    for cell, header in zip(cells, headers, strict=True):
        source = "".join(cell.get("source", []))
        if cell.get("cell_type") != "code" or not source.startswith(header):
            raise ValueError(f"second_model_notebook_cell_order:{header}")
        if cell.get("execution_count") is not None or cell.get("outputs"):
            raise ValueError("second_model_notebook_must_be_unexecuted")
    code = "\n".join("".join(cell["source"]) for cell in cells)
    required = (
        "Runtime Version 2026.07",
        "torch.cuda.is_available",
        "nvidia-smi",
        "PREINSTALL_STACK",
        "protected_constraints_text",
        "require_non_mutating_pip_plan",
        "require_unchanged_stack",
        "[second-model]",
        "monai",
        "4f7c7111c1f696bd257035a882badb90d0bb96ca",
        "d24a8526a05065b92ddabae5dfdc3507b927f0a296ed4323f7ec771829583285",
        "batch_cases.json",
        "load_batch_manifest",
        "match_source_files",
        "match_private_bundles",
        "BatchCheckpoint",
        "for case in BATCH_CASES",
        "run_second_model",
        "files.download",
        "DOWNLOAD ALL PASS RESULTS BEFORE CLOSING THE RUNTIME",
        "CAROTID_BATCH_FINISHED",
        "upload exactly {2 * len(BATCH_CASES)} private input files",
    )
    missing = [token for token in required if token not in code]
    if missing:
        raise ValueError(f"second_model_notebook_contract_missing:{missing}")
    forbidden = (
        "drive.mount",
        "python -m venv",
        ".venv",
        "--upgrade",
        "--force-reinstall",
        "PatientName",
        "PatientID",
        "API_KEY",
        "GOOGLE_APPLICATION_CREDENTIALS",
    )
    found = [token for token in forbidden if token in code]
    if found:
        raise ValueError(f"second_model_notebook_forbidden:{found}")


def validate_second_model_runner_files(root: Path, files: list[Path]) -> list[str]:
    names: list[str] = []
    for path in files:
        relative = path.relative_to(root)
        name = relative.as_posix()
        names.append(name)
        lowered = name.casefold()
        if path.is_symlink():
            raise ValueError(f"second_model_runner_symlink:{name}")
        if any(part in FORBIDDEN_PATH_PARTS for part in relative.parts):
            raise ValueError(f"second_model_runner_private_path:{name}")
        if any(lowered.endswith(suffix) for suffix in FORBIDDEN_SUFFIXES):
            raise ValueError(f"second_model_runner_forbidden_extension:{name}")
        raw = path.read_bytes()
        if len(raw) > 2 * 1024 * 1024:
            raise ValueError(f"second_model_runner_unexpected_size:{name}")
        if len(raw) >= 132 and raw[128:132] == b"DICM":
            raise ValueError(f"second_model_runner_dicom_payload:{name}")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"second_model_runner_non_text:{name}") from exc
        if DICOM_UID_VALUE.search(text):
            raise ValueError(f"second_model_runner_dicom_uid_value:{name}")
        if PRIVATE_PATH.search(text):
            raise ValueError(f"second_model_runner_private_absolute_path:{name}")
    validate_second_model_notebook(
        root / "colab/deepbridge_carotid_second_model.ipynb"
    )
    return sorted(names)


def create_second_model_runner_bundle(root: Path, output_path: Path) -> list[str]:
    files = second_model_runner_files(root)
    members = validate_second_model_runner_files(root, files)
    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for member in members:
            path = root / member
            info = zipfile.ZipInfo(member, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            mode = 0o755 if member.endswith(".sh") else 0o644
            info.external_attr = mode << 16
            archive.writestr(info, path.read_bytes())
    return members


def validate_second_model_runner_zip(path: Path, expected: list[str]) -> None:
    source_root = Path(__file__).resolve().parents[2]
    with zipfile.ZipFile(path) as archive:
        if archive.namelist() != expected:
            raise ValueError("second_model_runner_zip_members_changed")
        for info in archive.infolist():
            if info.is_dir() or stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError(f"second_model_runner_unsafe_member:{info.filename}")
            raw = archive.read(info)
            source = source_root / info.filename
            if not source.is_file() or raw != source.read_bytes():
                raise ValueError(
                    f"second_model_runner_zip_member_differs_from_source:{info.filename}"
                )
            lowered = info.filename.casefold()
            if any(lowered.endswith(suffix) for suffix in FORBIDDEN_SUFFIXES):
                raise ValueError(f"second_model_runner_forbidden_zip_member:{info.filename}")
            if len(raw) >= 132 and raw[128:132] == b"DICM":
                raise ValueError(f"second_model_runner_dicom_zip_payload:{info.filename}")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    destination = project_root / "deepbridge_second_model_runner.zip"
    inspected = create_second_model_runner_bundle(project_root, destination)
    validate_second_model_runner_zip(destination, inspected)
    print(destination)
    print(f"members={len(inspected)}")
