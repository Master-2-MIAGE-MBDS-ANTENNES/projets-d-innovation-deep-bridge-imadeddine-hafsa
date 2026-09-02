from __future__ import annotations

import subprocess
import sys


def test_base_cli_help_does_not_import_optional_matplotlib() -> None:
    script = r"""
import builtins
import sys

original_import = builtins.__import__

def guarded_import(name, *args, **kwargs):
    if name == "matplotlib" or name.startswith("matplotlib."):
        raise AssertionError("optional_matplotlib_imported_by_base_cli")
    return original_import(name, *args, **kwargs)

builtins.__import__ = guarded_import
sys.argv = ["deepbridge", "--help"]
from deepbridge.cli import main

try:
    main()
except SystemExit as exc:
    if exc.code not in (0, None):
        raise
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "DeepBridge2026 research pipeline" in completed.stdout
