"""Data versioning: content hashes, configuration and environment for every run."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Dict, Iterable

PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "statsmodels", "torch", "holidays",
            "fastapi", "matplotlib"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit(root: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "not a git repository"


def write_manifest(path: Path, files: Iterable[Path], config: Dict, root: Path) -> Dict:
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            versions[p] = "not installed"
    man = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(root),
        "python": platform.python_version(),
        "packages": versions,
        "files": {str(Path(f).relative_to(root)): {"sha256": sha256(Path(f)),
                                                   "bytes": Path(f).stat().st_size}
                  for f in files if Path(f).exists()},
        "config": config,
    }
    path.write_text(json.dumps(man, indent=2, default=str))
    return man
