"""Machine-readable provenance shared by simulation and analysis commands."""

import hashlib
import json
import platform
import socket
import subprocess
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + "\n")
    temporary.replace(path)


def versions() -> dict:
    result = {"python": platform.python_version(), "hostname": socket.gethostname()}
    for package in (
        "frustration-es",
        "openmm",
        "numpy",
        "mdtraj",
        "MDAnalysis",
        "dadapy",
        "h5py",
        "torch",
    ):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = None
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    result["git_commit"] = commit.stdout.strip() if commit.returncode == 0 else None
    return result


def file_hash(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@dataclass
class RunManifest:
    trajectory_id: str
    seed: int
    status: str = "running"
    parent: dict | None = None

    def save(self, directory: Path):
        write_json(directory / "run_manifest.json", asdict(self))
