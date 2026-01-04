from __future__ import annotations

import pathlib
import subprocess
from dataclasses import dataclass


@dataclass
class DandiConfig:
    dandiset_id: str
    asset_path: str
    version: str = "draft"


def ensure_nwb(raw_dir: pathlib.Path, dandi: DandiConfig | None, nwb_paths: list[str]) -> list[pathlib.Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    discovered = [pathlib.Path(path).expanduser() for path in nwb_paths if path]
    discovered = [path for path in discovered if path.exists()]
    discovered.extend(raw_dir.glob("*.nwb"))
    if discovered:
        return sorted(set(path.resolve() for path in discovered))

    if dandi is None:
        return []

    if not dandi.dandiset_id or not dandi.asset_path:
        return []

    target_dir = raw_dir / f"dandi-{dandi.dandiset_id}"
    target_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "dandi",
        "download",
        "--dandiset",
        dandi.dandiset_id,
        "--version",
        dandi.version,
        "--assets",
        dandi.asset_path,
        "--output-dir",
        str(target_dir),
    ]
    subprocess.run(cmd, check=True)
    return sorted(target_dir.rglob("*.nwb"))
