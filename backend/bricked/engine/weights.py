"""Fetch the cut-out model once, check it, and prepare it for this app.

    python -m bricked.engine.weights      # do it ahead of time, e.g. in a Docker build
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

# IS-Net, Apache-2.0: https://github.com/xuebinqin/DIS
SOURCE = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx"
SHA256 = "60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a"
ORIGINAL_SIDE = 1024
SIDE = 768                  # 1.8x faster than 1024 for 0.001 less overlap on the benchmark


def models_dir() -> Path:
    default = Path(__file__).resolve().parents[2] / "models"
    return Path(os.environ.get("BRICKED_MODELS_DIR", default))


def _download(folder: Path) -> Path:
    part = Path(tempfile.mkstemp(dir=folder, suffix=".part")[1])
    digest = hashlib.sha256()
    with urllib.request.urlopen(SOURCE, timeout=60) as r, part.open("wb") as f:
        while block := r.read(1 << 20):
            digest.update(block)
            f.write(block)
    if digest.hexdigest() != SHA256:
        part.unlink()
        raise RuntimeError("The cut-out model did not match its checksum, so the download was thrown away.")
    return part


def _resize(source: Path, target: Path, side: int) -> None:
    """Rewrite the model for a smaller input.

    The network accepts any size, but the exported file has 1024 and the sizes
    of its inner layers written into it as constants. Each scales the same way.
    """
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(source))
    graph = model.graph
    shape = graph.input[0].type.tensor_type.shape.dim
    shape[2].dim_value = shape[3].dim_value = side
    del graph.value_info[:]
    for out in graph.output:
        out.type.tensor_type.ClearField("shape")
    made_by = {name: node for node in graph.node for name in node.output}
    done = set()
    for node in graph.node:
        if node.op_type != "Resize":
            continue
        for name in made_by[node.input[3]].input:
            maker = made_by.get(name)
            if maker is not None and maker.op_type == "Constant" and name not in done:
                tensor = maker.attribute[0].t
                value = numpy_helper.to_array(tensor)
                tensor.CopyFrom(numpy_helper.from_array(value * side // ORIGINAL_SIDE, tensor.name))
                done.add(name)
    onnx.save(model, str(target))


def cutout_model() -> Path:
    """Path to the prepared model, building it if it isn't there yet."""
    folder = models_dir()
    path = folder / f"isnet-{SIDE}.onnx"
    if path.exists():
        return path
    folder.mkdir(parents=True, exist_ok=True)
    local = os.environ.get("BRICKED_CUTOUT_SOURCE")     # an already downloaded original
    source = Path(shutil.copy(local, tempfile.mkstemp(dir=folder, suffix=".part")[1])) if local else _download(folder)
    draft = Path(tempfile.mkstemp(dir=folder, suffix=".part")[1])
    try:
        _resize(source, draft, SIDE)
        draft.chmod(0o644)
        draft.replace(path)                             # never leave a half-written model behind
    finally:
        source.unlink(missing_ok=True)
        draft.unlink(missing_ok=True)
    return path


if __name__ == "__main__":
    print(cutout_model())
