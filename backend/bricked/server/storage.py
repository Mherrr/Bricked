"""Files on disk, addressed by short keys such as ``builds/<id>/photos/<id>.jpg``."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from .settings import settings


def path(key: str) -> Path:
    root = (settings().data_dir / "files").resolve()
    full = (root / key).resolve()
    if not full.is_relative_to(root) or full == root:
        raise ValueError(f"bad storage key {key!r}")
    return full


def put(key: str, data: bytes) -> str:
    target = path(key)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Write beside the target and rename, so a reader never sees half a file.
    fd, part = tempfile.mkstemp(dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.chmod(part, 0o644)
        os.replace(part, target)
    except BaseException:
        Path(part).unlink(missing_ok=True)
        raise
    return key


def get(key: str) -> bytes:
    return path(key).read_bytes()


def exists(key: str | None) -> bool:
    return bool(key) and path(key).is_file()


def delete(*keys: str | None) -> None:
    for key in keys:
        if key:
            path(key).unlink(missing_ok=True)


def delete_folder(key: str) -> None:
    shutil.rmtree(path(key), ignore_errors=True)
