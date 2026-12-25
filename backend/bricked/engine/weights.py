"""Fetch model files once, check them, and keep them on disk.

    python -m bricked.engine.weights      # download everything ahead of time
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

MODELS = {
    # IS-Net, Apache-2.0: https://github.com/xuebinqin/DIS
    "isnet-general-use.onnx": (
        "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx",
        "60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a",
    ),
}


def models_dir() -> Path:
    default = Path(__file__).resolve().parents[2] / "models"
    return Path(os.environ.get("BRICKED_MODELS_DIR", default))


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(name: str) -> Path:
    """Path to a verified model file, downloading it if it isn't there yet."""
    url, sha = MODELS[name]
    path = models_dir() / name
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    # Download beside the target and rename, so a half-finished file is never used.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        with urllib.request.urlopen(url, timeout=60) as r:
            shutil.copyfileobj(r, tmp)
    part = Path(tmp.name)
    if _digest(part) != sha:
        part.unlink()
        raise RuntimeError(f"{name} did not match its checksum; the download was thrown away")
    part.replace(path)
    return path


if __name__ == "__main__":
    for model in MODELS:
        print(fetch(model))
