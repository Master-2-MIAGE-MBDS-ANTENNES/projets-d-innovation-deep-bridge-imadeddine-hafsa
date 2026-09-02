from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _cell(source: str) -> dict[str, object]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def _write(path: Path, sources: list[str]) -> None:
    existing = json.loads(path.read_text(encoding="utf-8"))
    notebook = {
        "cells": [_cell(source) for source in sources],
        "metadata": existing.get("metadata", {}),
        "nbformat": 4,
        "nbformat_minor": existing.get("nbformat_minor", 5),
    }
    path.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")


GPU_PREFLIGHT = '''# CELL 1 — PREFLIGHT GPU/RUNTIME
# Select: Runtime -> Change runtime type -> Runtime Version 2026.07 -> GPU.
import json
import os
import shutil
import subprocess
import sys

STACK_PROBE = r\'''\nimport json\nimport platform\nimport numpy\nimport scipy\nimport torch\ndevices = []\nfor index in range(torch.cuda.device_count()):\n    properties = torch.cuda.get_device_properties(index)\n    devices.append({'index': index, 'name': properties.name, 'total_memory_bytes': int(properties.total_memory)})\nprint(json.dumps({'python': platform.python_version(), 'numpy': numpy.__version__, 'scipy': scipy.__version__, 'torch': torch.__version__, 'cuda_runtime': torch.version.cuda, 'cuda_available': bool(torch.cuda.is_available()), 'cuda_device_count': int(torch.cuda.device_count()), 'devices': devices}))\n\'''

def probe_stack():
    completed = subprocess.run([sys.executable, '-c', STACK_PROBE], check=True, capture_output=True, text=True)
    return json.loads(completed.stdout)

if shutil.which('nvidia-smi') is None:
    raise RuntimeError('STOP: select an NVIDIA GPU runtime.')
print(subprocess.run(['nvidia-smi'], check=True, capture_output=True, text=True).stdout)
PREINSTALL_STACK = probe_stack()
if PREINSTALL_STACK['python'] != '3.12.13':
    raise RuntimeError(f"STOP: Python 3.12.13 required, found {PREINSTALL_STACK['python']}.")
if not PREINSTALL_STACK['cuda_available'] or PREINSTALL_STACK['cuda_device_count'] < 1:
    raise RuntimeError('STOP: PyTorch CUDA unavailable before installation.')
print('PREINSTALL_STACK:', json.dumps(PREINSTALL_STACK, indent=2))
ram_bytes = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')
disk = shutil.disk_usage('/content')
print('RAM GiB:', round(ram_bytes / 1024**3, 2))
print('Disk total/free GiB:', round(disk.total / 1024**3, 2), round(disk.free / 1024**3, 2))
'''


TOTAL_NOTEBOOK = [
    GPU_PREFLIGHT,
    '''# CELL 2 — UPLOAD RUNNER ZIP
from google.colab import files
from pathlib import Path
import hashlib
import stat
import zipfile

print('Upload exactly deepbridge_cuda_runner.zip.')
uploaded_code = files.upload()
if list(uploaded_code) != ['deepbridge_cuda_runner.zip']:
    raise RuntimeError('STOP: upload exactly deepbridge_cuda_runner.zip.')
runner_bytes = uploaded_code['deepbridge_cuda_runner.zip']
runner_sha = hashlib.sha256(runner_bytes).hexdigest()
code_zip = Path('/content') / f'deepbridge_cuda_runner_{runner_sha}.zip'
if code_zip.exists() and hashlib.sha256(code_zip.read_bytes()).hexdigest() != runner_sha:
    raise RuntimeError('STOP: existing runner payload changed.')
code_zip.write_bytes(runner_bytes)
bundle_root = Path('/content') / f'deepbridge_cuda_runner_{runner_sha}'
if not bundle_root.exists():
    bundle_root.mkdir(mode=0o700)
    with zipfile.ZipFile(code_zip) as archive:
        for member in archive.infolist():
            destination = (bundle_root / member.filename).resolve()
            if member.is_dir() or not destination.is_relative_to(bundle_root.resolve()):
                raise RuntimeError('STOP: unsafe ZIP path.')
            if stat.S_ISLNK(member.external_attr >> 16):
                raise RuntimeError('STOP: symlink forbidden in runner ZIP.')
        archive.extractall(bundle_root)
print('RUNNER_EXTRACTED:', bundle_root)
''',
    '''# CELL 3 — DRY-RUN DEPENDENCIES
import importlib.util

compat_path = bundle_root / 'src' / 'deepbridge' / 'colab_compat.py'
spec = importlib.util.spec_from_file_location('deepbridge_colab_compat', compat_path)
if spec is None or spec.loader is None:
    raise RuntimeError('STOP: compatibility module unavailable.')
colab_compat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(colab_compat)
colab_compat.validate_colab_stack(PREINSTALL_STACK)
constraints_path = Path('/content/deepbridge_colab_constraints.txt')
constraints_path.write_text(colab_compat.protected_constraints_text(PREINSTALL_STACK), encoding='utf-8')
print('PROTECTED_COLAB_CONSTRAINTS:')
print(constraints_path.read_text(encoding='utf-8'))
pip_report_path = Path('/content/deepbridge_pip_dry_run.json')
install_target = str(bundle_root) + '[segmentation]'
PIP_INSTALL_COMMAND, dry_run_command = colab_compat.build_constrained_pip_commands(sys.executable, install_target, str(constraints_path), str(pip_report_path))
dry_run = subprocess.run(dry_run_command, check=False, capture_output=True, text=True)
print(dry_run.stdout)
if dry_run.returncode != 0:
    print(dry_run.stderr)
    raise RuntimeError('STOP: pip cannot satisfy DeepBridge/TotalSegmentator with the protected Colab stack.')
PIP_DRY_RUN_REPORT = json.loads(pip_report_path.read_text(encoding='utf-8'))
colab_compat.require_non_mutating_pip_plan(PIP_DRY_RUN_REPORT)
print('DRY_RUN_APPROVED_NO_NUMPY_SCIPY_TORCH_REPLACEMENT')
''',
    '''# CELL 4 — INSTALL DEEPBRIDGE
import importlib

subprocess.run(PIP_INSTALL_COMMAND, check=True)
src_path = str((bundle_root / 'src').resolve())
if src_path not in sys.path:
    sys.path.insert(0, src_path)
importlib.invalidate_caches()
print('DEEPBRIDGE_SRC_PATH_ACTIVE:', src_path)
''',
    '''# CELL 5 — POST-INSTALL VALIDATION
import importlib.metadata as metadata

POSTINSTALL_STACK = probe_stack()
colab_compat.validate_colab_stack(POSTINSTALL_STACK)
colab_compat.require_unchanged_stack(PREINSTALL_STACK, POSTINSTALL_STACK)
if metadata.version('TotalSegmentator') != '2.18.0':
    raise RuntimeError('STOP: TotalSegmentator 2.18.0 required.')
import deepbridge
from deepbridge.batch import BatchCheckpoint, load_batch_manifest, match_source_files, preserve_incomplete_paths, sha256_file
from deepbridge.config import load_settings
settings = load_settings(bundle_root / 'config' / 'pipeline.toml')
if settings.segmentation['resolution_mode'] != 'native':
    raise RuntimeError('STOP: native resolution required.')
BATCH_CASES = load_batch_manifest(bundle_root / 'config' / 'batch_cases.json')
if not BATCH_CASES:
    raise RuntimeError('STOP: configure at least one authorized pseudonymous case.')
TOTAL_CHECKPOINT = BatchCheckpoint(Path('/content/deepbridge_totalseg_batch_checkpoint.json'), 'totalsegmentator', BATCH_CASES)
print('POSTINSTALL_STACK:', json.dumps(POSTINSTALL_STACK, indent=2))
print('TotalSegmentator:', metadata.version('TotalSegmentator'))
print('DeepBridge:', deepbridge.__version__)
print('READY_FOR_MEDICAL_INPUT')
''',
    '''# CELL 6 — SHA + NIFTI UPLOAD
print(f'Upload exactly {len(BATCH_CASES)} authorized source NIfTI file(s) together; association is by SHA-256, not filename or order.')
uploaded_input = files.upload()
if len(uploaded_input) != len(BATCH_CASES):
    raise RuntimeError(f'STOP: upload exactly {len(BATCH_CASES)} NIfTI file(s).')
staging_root = Path('/content/deepbridge_totalseg_input_staging')
staging_root.mkdir(mode=0o700, exist_ok=True)
staged_sources = []
for name, payload in uploaded_input.items():
    if not (name.endswith('.nii') or name.endswith('.nii.gz')):
        raise RuntimeError(f'STOP: non-NIfTI upload: {name}')
    digest = hashlib.sha256(payload).hexdigest()
    staged = staging_root / f'{digest}.nii.gz'
    if staged.exists() and hashlib.sha256(staged.read_bytes()).hexdigest() != digest:
        raise RuntimeError('STOP: staged input identity changed.')
    staged.write_bytes(payload)
    staged_sources.append(staged)
SOURCE_BY_CASE = match_source_files(staged_sources, BATCH_CASES)
for case in BATCH_CASES:
    print(case.case_uid, case.display_alias, sha256_file(SOURCE_BY_CASE[case.case_uid]), 'SOURCE_SHA_VERIFIED')
print('READY_FOR_INFERENCE')
''',
    '''# CELL 7 — REAL CUDA INFERENCE
import gc
import torch
from deepbridge.cuda_artifacts import verify_private_artifact_bundle, verify_sanitized_result_bundle
from deepbridge.cuda_benchmark import run_cuda_case_benchmark

output_root = Path('/content/deepbridge_cuda_batch_results')
output_root.mkdir(mode=0o700, exist_ok=True)
for case in BATCH_CASES:
    try:
        if TOTAL_CHECKPOINT.can_skip(case.case_uid):
            TOTAL_CHECKPOINT.mark(case.case_uid, 'SKIPPED_ALREADY_VALIDATED', artifacts=[Path(path) for path in TOTAL_CHECKPOINT.payload['cases'][case.case_uid]['artifacts']], summary=TOTAL_CHECKPOINT.payload['cases'][case.case_uid]['summary'])
            print(case.case_uid, 'SKIPPED_ALREADY_VALIDATED')
            continue
        TOTAL_CHECKPOINT.mark(case.case_uid, 'RUNNING')
        case_output = output_root / case.case_uid
        case_output.mkdir(mode=0o700, exist_ok=True)
        sanitized_expected = case_output / f'deepbridge_cuda_result_{case.case_uid}.zip'
        private_expected = case_output / f'deepbridge_cuda_private_artifacts_{case.case_uid}.zip'
        if sanitized_expected.is_file() and private_expected.is_file():
            try:
                verify_sanitized_result_bundle(sanitized_expected)
                existing_private = verify_private_artifact_bundle(private_expected)
                with zipfile.ZipFile(sanitized_expected) as archive:
                    existing_sanitized = json.loads(archive.read('case_result.json'))
                if existing_sanitized['case_uid'] == case.case_uid and existing_sanitized['source_fingerprint']['sha256'] == case.source_sha256 and existing_private['case_uid'] == case.case_uid and existing_private['source_fingerprint']['sha256'] == case.source_sha256:
                    recovered = {'source_sha256_verified': True, 'verdict': existing_sanitized['case_verdict'], 'present_structures': existing_private['present_structures'], 'missing_structures': existing_private['missing_structures'], 'recovered_after_checkpoint_loss': True}
                    TOTAL_CHECKPOINT.mark(case.case_uid, 'PASS', artifacts=[sanitized_expected, private_expected], summary=recovered)
                    print(case.case_uid, 'RECOVERED_EXISTING_VERIFIED_PAIR')
                    continue
            except Exception as recovery_error:
                print(case.case_uid, 'EXISTING_PAIR_NOT_ADOPTED', type(recovery_error).__name__, str(recovery_error))
        preserved = preserve_incomplete_paths([sanitized_expected, private_expected], quarantine_root=case_output / 'preserved_incomplete', case_uid=case.case_uid)
        if preserved: print(case.case_uid, 'PRESERVED_INCOMPLETE_OUTPUTS', [str(path) for path in preserved])
        bundles = run_cuda_case_benchmark(settings, case_uid=case.case_uid, source_path=SOURCE_BY_CASE[case.case_uid], expected_sha256=case.source_sha256, output_dir=case_output, include_private_previews=True)
        verify_sanitized_result_bundle(bundles.sanitized_bundle)
        private_manifest = verify_private_artifact_bundle(bundles.private_artifact_bundle)
        summary = {'source_sha256_verified': True, 'verdict': bundles.verdict, 'present_structures': private_manifest['present_structures'], 'missing_structures': private_manifest['missing_structures']}
        TOTAL_CHECKPOINT.mark(case.case_uid, 'PASS', artifacts=[bundles.sanitized_bundle, bundles.private_artifact_bundle], summary=summary)
        print(case.case_uid, json.dumps(summary, sort_keys=True))
    except Exception as exc:
        TOTAL_CHECKPOINT.mark(case.case_uid, 'FAILED', error=f'{type(exc).__name__}:{exc}')
        print(case.case_uid, 'FAILED', type(exc).__name__, str(exc))
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
print(json.dumps(TOTAL_CHECKPOINT.rows(), indent=2))
print('CASE_UID | SOURCE_VERIFIED | TOTALSEG_STATUS | CCA_LEFT | ICA_LEFT | CCA_RIGHT | ICA_RIGHT | PRIVATE_BUNDLE | SANITIZED_BUNDLE')
for row in TOTAL_CHECKPOINT.rows():
    present = set(row['summary'].get('present_structures', []))
    artifact_names = [Path(path).name for path in row['artifacts']]
    private_name = next((name for name in artifact_names if 'private_artifacts' in name), '-')
    sanitized_name = next((name for name in artifact_names if '_result_' in name), '-')
    structure_state = lambda name: 'PASS' if name in present else 'MISSING'
    print(' | '.join([row['case_uid'], str(row['summary'].get('source_sha256_verified', False)), row['status'], structure_state('common_carotid_artery_left'), structure_state('internal_carotid_artery_left'), structure_state('common_carotid_artery_right'), structure_state('internal_carotid_artery_right'), private_name, sanitized_name]))
for row in TOTAL_CHECKPOINT.rows():
    if row['status'] in {'PASS', 'SKIPPED_ALREADY_VALIDATED'}:
        for artifact in row['artifacts']:
            files.download(artifact)
print('DOWNLOAD ALL PASS RESULTS BEFORE CLOSING THE RUNTIME')
print('TOTALSEG_BATCH_FINISHED')
''',
]


SECOND_NOTEBOOK = [
    GPU_PREFLIGHT,
    '''# CELL 2 — UPLOAD SECOND-MODEL RUNNER
from google.colab import files
from pathlib import Path
import hashlib
import stat
import zipfile

print('Upload exactly deepbridge_second_model_runner.zip.')
uploaded_runner = files.upload()
if list(uploaded_runner) != ['deepbridge_second_model_runner.zip']:
    raise RuntimeError('STOP: upload exactly deepbridge_second_model_runner.zip.')
runner_payload = uploaded_runner['deepbridge_second_model_runner.zip']
runner_sha = hashlib.sha256(runner_payload).hexdigest()
runner_zip = Path('/content') / f'deepbridge_second_model_runner_{runner_sha}.zip'
runner_zip.write_bytes(runner_payload)
runner_root = Path('/content') / f'deepbridge_second_model_runner_{runner_sha}'
if not runner_root.exists():
    runner_root.mkdir(mode=0o700)
    with zipfile.ZipFile(runner_zip) as archive:
        for member in archive.infolist():
            destination = (runner_root / member.filename).resolve()
            if member.is_dir() or not destination.is_relative_to(runner_root.resolve()) or stat.S_ISLNK(member.external_attr >> 16):
                raise RuntimeError('STOP: unsafe runner ZIP member.')
        archive.extractall(runner_root)
print('RUNNER_EXTRACTED:', runner_root)
''',
    '''# CELL 3 — PROTECTED DEPENDENCY DRY-RUN
import importlib.util

compat_path = runner_root / 'src/deepbridge/colab_compat.py'
spec = importlib.util.spec_from_file_location('deepbridge_colab_compat', compat_path)
if spec is None or spec.loader is None:
    raise RuntimeError('STOP: compatibility module unavailable.')
colab_compat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(colab_compat)
colab_compat.validate_colab_stack(PREINSTALL_STACK)
constraints_path = Path('/content/deepbridge_second_model_constraints.txt')
constraints_path.write_text(colab_compat.protected_constraints_text(PREINSTALL_STACK), encoding='utf-8')
pip_report_path = Path('/content/deepbridge_second_model_dry_run.json')
install_target = str(runner_root) + '[second-model]'
PIP_INSTALL_COMMAND, PIP_DRY_RUN_COMMAND = colab_compat.build_constrained_pip_commands(sys.executable, install_target, str(constraints_path), str(pip_report_path))
dry_run = subprocess.run(PIP_DRY_RUN_COMMAND, check=False, capture_output=True, text=True)
print(dry_run.stdout)
if dry_run.returncode != 0:
    print(dry_run.stderr)
    raise RuntimeError('STOP: resolver cannot satisfy the second model with the protected runtime.')
PIP_DRY_RUN_REPORT = json.loads(pip_report_path.read_text(encoding='utf-8'))
colab_compat.require_non_mutating_pip_plan(PIP_DRY_RUN_REPORT)
print('DRY_RUN_APPROVED_PROTECTED_STACK_UNCHANGED')
''',
    '''# CELL 4 — INSTALL AND VALIDATE
import importlib
import importlib.metadata as metadata

subprocess.run(PIP_INSTALL_COMMAND, check=True)
src_path = str((runner_root / 'src').resolve())
if src_path not in sys.path:
    sys.path.insert(0, src_path)
importlib.invalidate_caches()
POSTINSTALL_STACK = probe_stack()
colab_compat.validate_colab_stack(POSTINSTALL_STACK)
colab_compat.require_unchanged_stack(PREINSTALL_STACK, POSTINSTALL_STACK)
if metadata.version('monai') != '1.6.0':
    raise RuntimeError('STOP: MONAI 1.6.0 required by the validated adapter runtime.')
import deepbridge
from deepbridge.batch import BatchCheckpoint, load_batch_manifest, match_private_bundles, match_source_files, preserve_incomplete_paths, private_bundle_identity as batch_private_identity, safe_extract_zip, sha256_file
from deepbridge.segmentation.second_model.runner import discover_verified_priors
BATCH_CASES = load_batch_manifest(runner_root / 'config' / 'batch_cases.json')
SECOND_CHECKPOINT = BatchCheckpoint(Path('/content/deepbridge_carotid_batch_checkpoint.json'), 'carotid_second_model', BATCH_CASES)
print('POSTINSTALL_STACK:', json.dumps(POSTINSTALL_STACK, indent=2))
print('MONAI:', metadata.version('monai'))
print('DEEPBRIDGE_IMPORT_OK:', deepbridge.__version__)
print('READY_FOR_PINNED_CHECKPOINT')
''',
    '''# CELL 5 — PINNED CHECKPOINT
import urllib.request

UPSTREAM_COMMIT = '4f7c7111c1f696bd257035a882badb90d0bb96ca'
EXPECTED_WEIGHT_SHA256 = 'd24a8526a05065b92ddabae5dfdc3507b927f0a296ed4323f7ec771829583285'
weight_url = f'https://raw.githubusercontent.com/PepeEulzer/CarotidAnalyzer/{UPSTREAM_COMMIT}/seg_model_weights.pth'
weights_path = Path('/content/seg_model_weights.pth')
if not weights_path.exists():
    urllib.request.urlretrieve(weight_url, weights_path)
weight_sha256 = sha256_file(weights_path)
if weight_sha256 != EXPECTED_WEIGHT_SHA256:
    raise RuntimeError('STOP: pinned checkpoint SHA-256 mismatch.')
print('PINNED_CHECKPOINT_VERIFIED:', weight_sha256)
''',
    '''# CELL 6 — VERIFIED PRIVATE INPUTS
print(f'Upload exactly {len(BATCH_CASES)} authorized source NIfTI file(s) and {len(BATCH_CASES)} matching TotalSegmentator private ZIP(s) together.')
uploaded_inputs = files.upload()
if len(uploaded_inputs) != 2 * len(BATCH_CASES):
    raise RuntimeError(f'STOP: upload exactly {2 * len(BATCH_CASES)} private input files.')
staging_root = Path('/content/deepbridge_carotid_input_staging')
staging_root.mkdir(mode=0o700, exist_ok=True)
nifti_paths, private_paths = [], []
for name, payload in uploaded_inputs.items():
    digest = hashlib.sha256(payload).hexdigest()
    if name.endswith('.nii') or name.endswith('.nii.gz'):
        path = staging_root / f'{digest}.nii.gz'
        nifti_paths.append(path)
    elif name.startswith('deepbridge_cuda_private_artifacts_case_') and name.endswith('.zip'):
        path = staging_root / name
        private_paths.append(path)
    else:
        raise RuntimeError(f'STOP: unexpected input filename: {name}')
    if path.exists() and sha256_file(path) != digest:
        raise RuntimeError('STOP: staged input identity changed.')
    path.write_bytes(payload)
SOURCE_BY_CASE = match_source_files(nifti_paths, BATCH_CASES)
TOTAL_PRIVATE_BY_CASE = match_private_bundles(private_paths, BATCH_CASES, filename_prefix='deepbridge_cuda_private_artifacts_')
TOTAL_PRIVATE_ROOT_BY_CASE = {}
for case in BATCH_CASES:
    private_root = Path('/content/deepbridge_carotid_verified_inputs') / case.case_uid / 'totalsegmentator'
    if not private_root.exists():
        safe_extract_zip(TOTAL_PRIVATE_BY_CASE[case.case_uid], private_root)
    discover_verified_priors(private_root, case_uid=case.case_uid, source_sha256=case.source_sha256)
    TOTAL_PRIVATE_ROOT_BY_CASE[case.case_uid] = private_root
    print(case.case_uid, 'SOURCE_AND_TOTALSEG_PROVENANCE_VERIFIED')
print('READY_FOR_CAROTID_SPECIFIC_INFERENCE')
''',
    '''# CELL 7 — CAROTID-SPECIFIC CUDA INFERENCE
import gc
import torch
from deepbridge.segmentation.second_model.runner import run_second_model

output_root = Path('/content/deepbridge_second_model_batch_results')
output_root.mkdir(mode=0o700, exist_ok=True)
for case in BATCH_CASES:
    try:
        if SECOND_CHECKPOINT.can_skip(case.case_uid):
            SECOND_CHECKPOINT.mark(case.case_uid, 'SKIPPED_ALREADY_VALIDATED', artifacts=[Path(path) for path in SECOND_CHECKPOINT.payload['cases'][case.case_uid]['artifacts']], summary=SECOND_CHECKPOINT.payload['cases'][case.case_uid]['summary'])
            print(case.case_uid, 'SKIPPED_ALREADY_VALIDATED')
            continue
        SECOND_CHECKPOINT.mark(case.case_uid, 'RUNNING')
        sanitized_bundle = output_root / f'deepbridge_carotid_result_{case.case_uid}.zip'
        private_bundle = output_root / f'deepbridge_carotid_private_artifacts_{case.case_uid}.zip'
        if sanitized_bundle.is_file() and private_bundle.is_file():
            try:
                with zipfile.ZipFile(sanitized_bundle) as archive:
                    existing_sanitized = json.loads(archive.read('second_model_result.json'))
                existing_case, existing_source, existing_private = batch_private_identity(private_bundle)
                with zipfile.ZipFile(private_bundle) as archive:
                    for record in existing_private.get('masks', []):
                        if record.get('status') == 'PRODUCED':
                            payload = archive.read(record['archive_path'])
                            if hashlib.sha256(payload).hexdigest() != record['provenance']['mask_sha256']:
                                raise RuntimeError('existing_private_mask_checksum_mismatch')
                if existing_sanitized['case_uid'] == case.case_uid and existing_case == case.case_uid and existing_source == case.source_sha256 and existing_sanitized['contains_masks'] is False:
                    recovered = {'source_sha256_verified': True, 'sides': {side: {'qc': value['qc']['status'], 'geometry_gate': value['geometry_gate']['status']} for side, value in existing_private['sides'].items()}, 'recovered_after_checkpoint_loss': True}
                    SECOND_CHECKPOINT.mark(case.case_uid, 'PASS', artifacts=[sanitized_bundle, private_bundle], summary=recovered)
                    print(case.case_uid, 'RECOVERED_EXISTING_VERIFIED_PAIR')
                    continue
            except Exception as recovery_error:
                print(case.case_uid, 'EXISTING_PAIR_NOT_ADOPTED', type(recovery_error).__name__, str(recovery_error))
        preserved = preserve_incomplete_paths([sanitized_bundle, private_bundle, output_root / f'private_{case.case_uid}', output_root / f'sanitized_{case.case_uid}'], quarantine_root=output_root / 'preserved_incomplete' / case.case_uid, case_uid=case.case_uid)
        if preserved: print(case.case_uid, 'PRESERVED_INCOMPLETE_OUTPUTS', [str(path) for path in preserved])
        result = run_second_model(case_uid=case.case_uid, source_path=SOURCE_BY_CASE[case.case_uid], expected_source_sha256=case.source_sha256, total_seg_private_root=TOTAL_PRIVATE_ROOT_BY_CASE[case.case_uid], weights_path=weights_path, output_root=output_root, device='cuda')
        with zipfile.ZipFile(sanitized_bundle) as archive:
            if any(name.endswith('.nii') or name.endswith('.nii.gz') for name in archive.namelist()):
                raise RuntimeError('sanitized_bundle_contains_mask')
        with zipfile.ZipFile(private_bundle) as archive:
            manifest = json.loads(archive.read('provenance_manifest.json'))
            if manifest['case_uid'] != case.case_uid or manifest['source_fingerprint']['sha256'] != case.source_sha256:
                raise RuntimeError('private_bundle_identity_mismatch')
            for record in manifest['masks']:
                payload = archive.read(record['archive_path'])
                if hashlib.sha256(payload).hexdigest() != record['provenance']['mask_sha256']:
                    raise RuntimeError('private_mask_checksum_mismatch')
        SECOND_CHECKPOINT.mark(case.case_uid, 'PASS', artifacts=[sanitized_bundle, private_bundle], summary={'source_sha256_verified': True, 'sides': result['sides']})
        print(case.case_uid, json.dumps(result['sides'], sort_keys=True))
    except Exception as exc:
        SECOND_CHECKPOINT.mark(case.case_uid, 'FAILED', error=f'{type(exc).__name__}:{exc}')
        print(case.case_uid, 'FAILED', type(exc).__name__, str(exc))
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
print(json.dumps(SECOND_CHECKPOINT.rows(), indent=2))
print('CASE_UID | LEFT_SEGMENTATION | RIGHT_SEGMENTATION | LEFT_GEOMETRY_GATE | RIGHT_GEOMETRY_GATE | QC_WARNINGS | PRIVATE_BUNDLE | SANITIZED_BUNDLE')
for row in SECOND_CHECKPOINT.rows():
    sides = row['summary'].get('sides', {})
    artifact_names = [Path(path).name for path in row['artifacts']]
    private_name = next((name for name in artifact_names if 'private_artifacts' in name), '-')
    sanitized_name = next((name for name in artifact_names if '_result_' in name), '-')
    left, right = sides.get('left', {}), sides.get('right', {})
    warning_count = sum(1 for side in (left, right) if side.get('qc') not in {'PASS', None})
    print(' | '.join([row['case_uid'], str(left.get('qc', row['status'])), str(right.get('qc', row['status'])), str(left.get('geometry_gate', '-')), str(right.get('geometry_gate', '-')), str(warning_count), private_name, sanitized_name]))
for row in SECOND_CHECKPOINT.rows():
    if row['status'] in {'PASS', 'SKIPPED_ALREADY_VALIDATED'}:
        for artifact in row['artifacts']:
            files.download(artifact)
print('DOWNLOAD ALL PASS RESULTS BEFORE CLOSING THE RUNTIME')
print('CAROTID_BATCH_FINISHED')
''',
]


GEOMETRY_NOTEBOOK = [
    '''# CELL 1 — LINUX GEOMETRY PREFLIGHT
import json, os, platform, shutil, subprocess, sys
print('DeepBridge VMTK geometry — RESEARCH ONLY / NOT CLINICALLY VALIDATED')
print('Google Colab 2026.07: select Processeur (CPU). GPU is not required; TPU is not supported.')
print('Python kernel:', sys.version)
print('Platform:', platform.platform(), platform.machine())
print('RAM bytes:', os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES'))
print('Disk:', shutil.disk_usage('/content'))
if platform.system() != 'Linux' or platform.machine() not in {'x86_64', 'AMD64'}:
    raise RuntimeError('LINUX_X86_64_RUNTIME_REQUIRED')
tpu_environment = {name: os.environ.get(name) for name in ('COLAB_TPU_ADDR', 'TPU_NAME', 'XRT_TPU_CONFIG') if os.environ.get(name)}
if tpu_environment:
    raise RuntimeError(f'TPU_RUNTIME_NOT_SUPPORTED:{sorted(tpu_environment)}')
print('READY_FOR_PRIVATE_BUNDLES')
''',
    '''# CELL 2 — UPLOAD RUNNER AND FOUR VERIFIED PRIVATE BUNDLES
from google.colab import files
from pathlib import Path
import hashlib
print('Upload exactly: one geometry runner ZIP and one CarotidAnalyzer/TotalSegmentator private ZIP pair per configured case.')
uploaded = files.upload()
names = sorted(uploaded)
runner_names = [name for name in names if name == 'deepbridge_geometry_runner.zip']
second_names = [name for name in names if name.startswith('deepbridge_carotid_private_artifacts_case_') and name.endswith('.zip')]
total_names = [name for name in names if name.startswith('deepbridge_cuda_private_artifacts_case_') and name.endswith('.zip')]
if len(runner_names) != 1 or not second_names or len(second_names) != len(total_names) or len(names) != 1 + len(second_names) + len(total_names):
    raise RuntimeError(f'UPLOAD_CONTRACT_FAILED:{names}')
staging_root = Path('/content/deepbridge_geometry_input_staging')
staging_root.mkdir(mode=0o700, exist_ok=True)
UPLOADED_PATHS = {}
for name, payload in uploaded.items():
    digest = hashlib.sha256(payload).hexdigest()
    path = staging_root / (f'runner_{digest}.zip' if name == 'deepbridge_geometry_runner.zip' else name)
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise RuntimeError('STAGED_UPLOAD_IDENTITY_CHANGED')
    path.write_bytes(payload)
    UPLOADED_PATHS[name] = path
RUNNER_ZIP = UPLOADED_PATHS['deepbridge_geometry_runner.zip']
print('UPLOAD_CONTRACT_PASS')
''',
    '''# CELL 3 — SAFE RUNNER EXTRACTION
import importlib.util, stat, zipfile
from pathlib import PurePosixPath
runner_sha = hashlib.sha256(RUNNER_ZIP.read_bytes()).hexdigest()
RUNNER_ROOT = Path('/content') / f'deepbridge_geometry_runner_{runner_sha}'
if not RUNNER_ROOT.exists():
    RUNNER_ROOT.mkdir(mode=0o700)
    with zipfile.ZipFile(RUNNER_ZIP) as archive:
        seen = set()
        for info in archive.infolist():
            path = PurePosixPath(info.filename)
            if info.is_dir() or stat.S_ISLNK(info.external_attr >> 16) or path.is_absolute() or '..' in path.parts or info.filename in seen:
                raise RuntimeError(f'UNSAFE_RUNNER_MEMBER:{info.filename}')
            seen.add(info.filename)
            output = RUNNER_ROOT.joinpath(*path.parts)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(archive.read(info))
RUNNER_SCRIPT = RUNNER_ROOT / 'src/deepbridge/geometry/vmtk_runner.py'
batch_path = RUNNER_ROOT / 'src/deepbridge/batch.py'
spec = importlib.util.spec_from_file_location('deepbridge_batch', batch_path)
batch = importlib.util.module_from_spec(spec); sys.modules[spec.name] = batch; spec.loader.exec_module(batch)
BATCH_CASES = batch.load_batch_manifest(RUNNER_ROOT / 'config/batch_cases.json')
SECOND_BY_CASE = batch.match_private_bundles([UPLOADED_PATHS[name] for name in second_names], BATCH_CASES, filename_prefix='deepbridge_carotid_private_artifacts_')
TOTAL_BY_CASE = batch.match_private_bundles([UPLOADED_PATHS[name] for name in total_names], BATCH_CASES, filename_prefix='deepbridge_cuda_private_artifacts_')
GEOMETRY_CHECKPOINT = batch.BatchCheckpoint(Path('/content/deepbridge_geometry_batch_checkpoint.json'), 'vmtk_geometry', BATCH_CASES)
print('SAFE_EXTRACTION_PASS', RUNNER_ROOT)
''',
    '''# CELL 4 — ISOLATED CONDA-FORGE VMTK 1.5.0 ENVIRONMENT
import tarfile, urllib.request
MICROMAMBA = Path('/content/micromamba')
ENV_PREFIX = Path('/content/deepbridge-vmtk-env')
ENV_PYTHON = ENV_PREFIX / 'bin/python'
probe = [str(ENV_PYTHON), '-c', "import importlib.metadata as m; from vmtk import vmtkscripts; assert m.version('vmtk') == '1.5.0'; print('VMTK_IMPORT_OK')"]
environment_valid = ENV_PYTHON.is_file() and subprocess.run(probe, capture_output=True, text=True).returncode == 0
if not environment_valid:
    if ENV_PREFIX.exists():
        raise RuntimeError('EXISTING_VMTK_ENV_INVALID_REFUSES_OVERWRITE')
    archive_path = Path('/content/micromamba.tar.bz2')
    if not MICROMAMBA.exists():
        urllib.request.urlretrieve('https://micro.mamba.pm/api/micromamba/linux-64/latest', archive_path)
        with tarfile.open(archive_path, 'r:bz2') as archive:
            source = archive.extractfile(archive.getmember('bin/micromamba'))
            if source is None: raise RuntimeError('MICROMAMBA_BINARY_MISSING')
            MICROMAMBA.write_bytes(source.read())
        MICROMAMBA.chmod(0o755)
    create = [str(MICROMAMBA), 'create', '--yes', '--strict-channel-priority', '--prefix', str(ENV_PREFIX), '--channel', 'conda-forge', 'python=3.11', 'vmtk=1.5.0', 'nibabel', 'scipy', 'pandas']
    subprocess.run(create, check=True)
subprocess.run(probe, check=True)
print('ENVIRONMENT_READY_WITHOUT_MUTATING_COLAB_KERNEL')
''',
    '''# CELL 5 — EXACT RUNTIME AND INPUT VALIDATION
for case in BATCH_CASES:
    validation_code = f\'''\nimport importlib.metadata as metadata, importlib.util, json, platform, sys, tempfile\nfrom pathlib import Path\nimport nibabel, numpy, scipy, vtk\nfrom vmtk import vmtkscripts\nif metadata.version('vmtk') != '1.5.0': raise RuntimeError('VMTK_VERSION_MISMATCH')\nprint('VMTK_IMPORT_OK')\nspec=importlib.util.spec_from_file_location('deepbridge_vmtk_runner', {str(RUNNER_SCRIPT)!r})\nmodule=importlib.util.module_from_spec(spec); sys.modules[spec.name]=module; spec.loader.exec_module(module)\nwith tempfile.TemporaryDirectory(dir='/content') as temporary:\n    verified=module.verify_and_extract_inputs(Path({str(SECOND_BY_CASE[case.case_uid])!r}), Path({str(TOTAL_BY_CASE[case.case_uid])!r}), Path(temporary)/'verified')\n    if verified.case_uid != {case.case_uid!r} or verified.source_sha256 != {case.source_sha256!r}: raise RuntimeError('BATCH_IDENTITY_MISMATCH')\n    print(json.dumps({{'case_uid':verified.case_uid,'source_sha256':verified.source_sha256,'python':platform.python_version(),'vmtk':metadata.version('vmtk'),'vtk':vtk.vtkVersion.GetVTKVersion(),'numpy':numpy.__version__,'scipy':scipy.__version__,'nibabel':nibabel.__version__}}, indent=2))\n\'''
    subprocess.run([str(ENV_PYTHON), '-c', validation_code], check=True)
print('READY_FOR_REAL_GEOMETRY')
''',
    '''# CELL 6 — REAL VMTK GEOMETRY
OUTPUT_ROOT = Path('/content/deepbridge_geometry_batch_results')
OUTPUT_ROOT.mkdir(mode=0o700, exist_ok=True)
for case in BATCH_CASES:
    try:
        if GEOMETRY_CHECKPOINT.can_skip(case.case_uid):
            GEOMETRY_CHECKPOINT.mark(case.case_uid, 'SKIPPED_ALREADY_VALIDATED', artifacts=[Path(path) for path in GEOMETRY_CHECKPOINT.payload['cases'][case.case_uid]['artifacts']], summary=GEOMETRY_CHECKPOINT.payload['cases'][case.case_uid]['summary'])
            print(case.case_uid, 'SKIPPED_ALREADY_VALIDATED')
            continue
        GEOMETRY_CHECKPOINT.mark(case.case_uid, 'RUNNING')
        case_root = OUTPUT_ROOT / case.case_uid
        case_root.mkdir(mode=0o700, exist_ok=True)
        state_path = case_root / 'run_state.json'
        existing = json.loads(state_path.read_text()) if state_path.is_file() else {'sides': {}}
        side_return_codes = {}
        for side in ('left', 'right'):
            side_state = existing.get('sides', {}).get(side, {})
            if side_state and side_state.get('geometry_status') != 'NOT_REQUESTED_YET':
                print(case.case_uid, side, 'SKIPPED_ALREADY_EXECUTED', side_state.get('geometry_status'))
                continue
            command = [str(ENV_PYTHON), str(RUNNER_SCRIPT), '--second-model-private', str(SECOND_BY_CASE[case.case_uid]), '--totalsegmentator-private', str(TOTAL_BY_CASE[case.case_uid]), '--output-root', str(case_root), '--side', side]
            completed = subprocess.run(command, capture_output=True, text=True, check=False)
            side_return_codes[side] = completed.returncode
            print(f'===== {case.case_uid} SIDE {side.upper()} RETURN CODE: {completed.returncode} =====')
            print(completed.stdout); print(completed.stderr)
            side_root = case_root / f'private_{case.case_uid}' / side
            stage_log = side_root / 'stage_logs.json'
            if stage_log.is_file(): print(stage_log.read_text())
            for stderr_log in sorted((side_root / 'logs').glob('*.stderr.txt')):
                content = stderr_log.read_text(errors='replace')
                if content.strip(): print(f'--- {stderr_log.name} ---\\n{content}')
            existing = json.loads(state_path.read_text()) if state_path.is_file() else {'sides': {}}
        sanitized = case_root / f'deepbridge_geometry_result_{case.case_uid}.zip'
        private = case_root / f'deepbridge_geometry_private_artifacts_{case.case_uid}.zip'
        if not sanitized.is_file() or not private.is_file():
            raise RuntimeError('GEOMETRY_OUTPUT_BUNDLES_MISSING')
        final_state = json.loads(state_path.read_text())
        side_summary = {side: final_state['sides'][side].get('geometry_status') for side in ('left', 'right')}
        unresolved = [side for side, status in side_summary.items() if not status or status == 'NOT_REQUESTED_YET']
        summary = {'source_sha256_verified': True, 'sides': side_summary, 'parent_return_codes': side_return_codes}
        if unresolved:
            GEOMETRY_CHECKPOINT.mark(case.case_uid, 'FAILED', artifacts=[sanitized, private], summary=summary, error=f'sides_not_final:{unresolved}')
            print(case.case_uid, 'PARTIAL_BUNDLES_PRESERVED', unresolved)
            continue
        GEOMETRY_CHECKPOINT.mark(case.case_uid, 'PASS', artifacts=[sanitized, private], summary=summary)
    except Exception as exc:
        case_root = OUTPUT_ROOT / case.case_uid
        partial = [path for path in (case_root / f'deepbridge_geometry_result_{case.case_uid}.zip', case_root / f'deepbridge_geometry_private_artifacts_{case.case_uid}.zip') if path.is_file()]
        GEOMETRY_CHECKPOINT.mark(case.case_uid, 'FAILED', artifacts=partial, error=f'{type(exc).__name__}:{exc}')
        print(case.case_uid, 'FAILED', type(exc).__name__, str(exc))
print(json.dumps(GEOMETRY_CHECKPOINT.rows(), indent=2))
print('CASE_UID | LEFT_SURFACE | LEFT_CENTERLINE_ARTIFACT | RIGHT_SURFACE | RIGHT_CENTERLINE_ARTIFACT | GEOMETRY_STATUS | RESULT_BUNDLE')
for row in GEOMETRY_CHECKPOINT.rows():
    case_root = OUTPUT_ROOT / row['case_uid']
    state_path = case_root / 'run_state.json'
    state = json.loads(state_path.read_text()) if state_path.is_file() else {'sides': {}}
    values = []
    for side in ('left', 'right'):
        side_state = state.get('sides', {}).get(side, {})
        values.extend([str(side_state.get('surface_status', 'NOT_AVAILABLE')), str(side_state.get('centerline_status', 'NOT_AVAILABLE'))])
    result_name = next((Path(path).name for path in row['artifacts'] if 'deepbridge_geometry_result_' in Path(path).name), '-')
    print(' | '.join([row['case_uid'], *values, row['status'], result_name]))
print('GEOMETRY_BATCH_FINISHED_WITH_HONEST_STATUS')
''',
    '''# CELL 7 — VERIFY AND DOWNLOAD BOTH RESULTS
import zipfile
for row in GEOMETRY_CHECKPOINT.rows():
    if not row['artifacts']:
        print(row['case_uid'], 'NO_COMPLETE_BUNDLE_PAIR', row['error'])
        continue
    case = next(item for item in BATCH_CASES if item.case_uid == row['case_uid'])
    for artifact_name in row['artifacts']:
        path = Path(artifact_name)
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f'OUTPUT_INVALID:{path.name}')
        with zipfile.ZipFile(path) as archive:
            manifest_name = 'provenance_manifest.json' if 'private_artifacts' in path.name else f'geometry_result_{case.case_uid}.json'
            payload = json.loads(archive.read(manifest_name))
            if payload['case_uid'] != case.case_uid or payload['source_fingerprint']['sha256'] != case.source_sha256:
                raise RuntimeError(f'OUTPUT_IDENTITY_MISMATCH:{path.name}')
        print(path.name, path.stat().st_size, batch.sha256_file(path))
        files.download(str(path))
print('DOWNLOAD ALL PASS RESULTS BEFORE CLOSING THE RUNTIME')
print('Private geometry bundles are SENSITIVE_DERIVED_MEDICAL_DATA — DO_NOT_SHARE.')
''',
]


def main() -> None:
    _write(ROOT / "colab/deepbridge_totalseg_cuda.ipynb", TOTAL_NOTEBOOK)
    _write(ROOT / "colab/deepbridge_carotid_second_model.ipynb", SECOND_NOTEBOOK)
    _write(ROOT / "colab/deepbridge_geometry_vmtk.ipynb", GEOMETRY_NOTEBOOK)


if __name__ == "__main__":
    main()
