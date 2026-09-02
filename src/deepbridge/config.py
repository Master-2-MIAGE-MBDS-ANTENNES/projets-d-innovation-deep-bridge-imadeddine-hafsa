from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    root: Path
    data: dict[str, Any]

    def path(self, key: str) -> Path:
        return self.root / self.data["paths"][key]

    @property
    def segmentation(self) -> dict[str, Any]:
        return self.data["segmentation"]


def load_settings(path: Path | None = None) -> Settings:
    config_path = path or PROJECT_ROOT / "config" / "pipeline.toml"
    with config_path.open("rb") as handle:
        data = tomllib.load(handle)
    return Settings(PROJECT_ROOT, data)


def ensure_private_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.chmod(0o700)


def make_private(path: Path) -> None:
    path.chmod(0o600)


def make_tree_private(path: Path) -> None:
    """Remove group/other access from a data or artifact tree."""
    if not path.exists():
        return
    if path.is_dir():
        path.chmod(0o700)
        for child in path.rglob("*"):
            child.chmod(0o700 if child.is_dir() else 0o600)
    else:
        make_private(path)
