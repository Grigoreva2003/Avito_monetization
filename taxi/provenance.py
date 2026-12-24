"""Distinguish historical compatibility hashes from the code running now."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "reproducibility/frozen"
SOURCES = {
    "small": ["hvfhv_data.py", "hvfhv_model.py", "hvfhv_experiment.py"],
    "balanced": [
        "hvfhv_data.py",
        "hvfhv_balanced_data.py",
        "hvfhv_model.py",
        "hvfhv_balanced_experiment.py",
    ],
    "scale": [
        "hvfhv_data.py",
        "hvfhv_scale_data.py",
        "hvfhv_model.py",
        "hvfhv_scale_experiment.py",
    ],
}


def legacy_signature(config: dict, protocol: str) -> str:
    """Match the published signature without rewriting historical receipts."""
    manifest = json.loads((FROZEN / "manifest.json").read_text())["sha256"]
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    for name in SOURCES[protocol]:
        relative = "taxi/" + name
        content = (FROZEN / relative).read_bytes()
        if hashlib.sha256(content).hexdigest() != manifest[relative]:
            raise ValueError(f"Immutable source snapshot changed: {relative}")
        digest.update(content)
    return digest.hexdigest()


def runtime_signature(config: dict, source_dir: Path | None = None) -> str:
    """Freeze all active numerical modules and configuration before evaluation."""
    source_dir = source_dir or ROOT / "taxi"
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    for path in sorted(source_dir.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()
