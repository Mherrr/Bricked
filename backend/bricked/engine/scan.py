"""Read a finished 3D model, such as a LiDAR scan from a phone app, instead of photos."""

from __future__ import annotations

import io
import zipfile

import numpy as np
from scipy import fft, ndimage

from . import photos  # noqa: F401 - it limits the picture formats a texture can have
from .shape import Shape, best_yaw, biggest, spread, surface, trim

DETAIL = 160
POINTS = 600_000
MAX_TRIANGLES = 3_000_000
MAX_UNZIPPED = 400_000_000
TYPES = {"glb", "ply", "stl", "obj", "zip"}


class ScanError(ValueError):
    """The file can't be used. The message is safe to show to the person."""


def _load(data: bytes, kind: str):
    import trimesh

    if kind == "zip":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                if sum(i.file_size for i in z.infolist()) > MAX_UNZIPPED or len(z.infolist()) > 200:
                    raise ScanError("This zip is too large once unpacked.")
        except zipfile.BadZipFile as e:
            raise ScanError("This zip file is damaged.") from e
    try:
        scene = trimesh.load(io.BytesIO(data), file_type=kind, force="scene", process=False)
        meshes = [g for g in scene.dump(concatenate=False) if isinstance(g, trimesh.Trimesh) and len(g.faces)]
    except ScanError:
        raise
    except Exception as e:  # noqa: BLE001 - third-party parsers raise anything at all on bad input
        raise ScanError("We couldn't read this 3D file. Export it as GLB and try again.") from e
    if not meshes:
        raise ScanError("There is no surface in this file. Export a mesh, not a point cloud.")
    if sum(len(m.faces) for m in meshes) > MAX_TRIANGLES:
        raise ScanError("This 3D file has too many triangles. Export a smaller version.")
    return meshes


def _paint(mesh, face: np.ndarray, mix: np.ndarray) -> np.ndarray:
    """sRGB colour at points given by face number and position within the face."""
    visual = mesh.visual
    corners = mesh.faces[face]
    grey = np.full((len(face), 3), 170, np.uint8)
    if visual.kind == "vertex":
        c = np.asarray(visual.vertex_colors)[:, :3].astype(float)
        return (c[corners] * mix[..., None]).sum(1).astype(np.uint8)
    if visual.kind == "face":
        return np.asarray(visual.face_colors)[face, :3].astype(np.uint8)
    material = getattr(visual, "material", None)
    if material is None:
        return grey
    factor = getattr(material, "baseColorFactor", None)
    if factor is None:
        factor = getattr(material, "diffuse", None)
    factor = np.ones(3) if factor is None else np.asarray(factor, float)[:3]
    factor = factor / 255 if factor.max() > 1 else factor
    image = getattr(material, "baseColorTexture", None) or getattr(material, "image", None)
    if image is None or getattr(visual, "uv", None) is None:
        return np.full((len(face), 3), np.clip(factor * 255, 0, 255), np.uint8)
    image.thumbnail((2048, 2048))
    pixels = np.asarray(image.convert("RGB"))
    uv = (np.asarray(visual.uv, float)[corners] * mix[..., None]).sum(1) % 1.0
    h, w = pixels.shape[:2]
    found = pixels[((1 - uv[:, 1]) * (h - 1) + 0.5).astype(int), (uv[:, 0] * (w - 1) + 0.5).astype(int)]
    # glTF multiplies in linear light; close enough in sRGB for tints near white.
    return np.clip(found * np.clip(factor, 0, 1) ** (1 / 2.2), 0, 255).astype(np.uint8)


def _samples(meshes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points spread evenly over the surface, with normals and sRGB colours."""
    rng = np.random.default_rng(1)
    total = max(sum(m.area for m in meshes), 1e-12)
    pts, normals, colours = [], [], []
    for m in meshes:
        n = max(200, int(POINTS * m.area / total))
        areas = m.area_faces
        if areas.sum() <= 0:
            continue
        face = np.searchsorted(np.cumsum(areas) / areas.sum(), rng.random(n)).clip(0, len(areas) - 1)
        r, q = np.sqrt(rng.random(n)), rng.random(n)
        mix = np.column_stack([1 - r, r * (1 - q), r * q])
        pts.append((m.vertices[m.faces[face]] * mix[..., None]).sum(1))
        normals.append(m.face_normals[face])
        try:
            colours.append(_paint(m, face, mix))
        except Exception:  # noqa: BLE001 - an odd material shouldn't cost the person their shape
            colours.append(np.full((n, 3), 170, np.uint8))
    if not pts:
        raise ScanError("There is no surface in this file. Export a mesh, not a point cloud.")
    return np.concatenate(pts), np.concatenate(normals), np.concatenate(colours)


def _inside(pts: np.ndarray, normals: np.ndarray, dims: np.ndarray) -> np.ndarray:
    """Which voxels are inside a surface that may have holes.

    Scans are rarely closed: the underside is missing and dark spots leave
    gaps. The inside is found as the function whose slope best matches the
    surface normals (Poisson reconstruction), solved with a Fourier transform.
    """
    pad = 12
    n = np.array([fft.next_fast_len(int(d) + 2 * pad) for d in dims])
    at = pts + pad
    low = np.floor(at - 0.5).astype(int)
    t = at - 0.5 - low
    field = np.zeros((3, *n), np.float32)
    count = np.zeros(tuple(n), np.float32)
    for corner in np.ndindex(2, 2, 2):
        c = np.array(corner)
        w = np.prod(np.where(c, t, 1 - t), axis=1)
        flat = np.ravel_multi_index(tuple((low + c).T), tuple(n))
        count += np.bincount(flat, w, minlength=count.size).reshape(n).astype(np.float32)
        for a in range(3):
            field[a] += np.bincount(flat, -w * normals[:, a], minlength=count.size).reshape(n).astype(np.float32)
    # Even out sampling density, then take the divergence in frequency space.
    dense = ndimage.gaussian_filter(count, 1.2)
    scale = np.where(count > 0, 1 / np.maximum(dense, 1e-3), 0) * np.median(dense[count > 0])
    k = [2j * np.pi * fft.fftfreq(m) for m in n[:2]] + [2j * np.pi * fft.rfftfreq(n[2])]
    k = np.meshgrid(*k, indexing="ij", sparse=True)
    div = sum(k[a] * fft.rfftn(field[a] * scale, workers=-1) for a in range(3))
    square = sum(q ** 2 for q in k)
    square[0, 0, 0] = 1
    chi = fft.irfftn(div / square * np.exp(square.real * 0.35), s=tuple(n), workers=-1)
    level = np.average(chi, weights=count)
    inside = chi > level
    outside = chi[:2].mean()
    if outside > level:                              # normals point inwards throughout
        inside = ~inside
    crop = tuple(slice(pad, pad + int(d)) for d in dims)
    return inside[crop], count[crop] > 0


def read_scan(data: bytes, kind: str, up: str | None = None, detail: int = DETAIL) -> Shape:
    """Voxelise a GLB, OBJ, PLY, STL or zipped OBJ. ``up`` is "y" or "z"; by default it goes by file type."""
    kind = kind.lower().lstrip(".")
    if kind not in TYPES:
        raise ScanError("Use a GLB, OBJ, PLY, STL or ZIP file.")
    pts, normals, colour = _samples(_load(data, kind))
    if not np.isfinite(pts).all() or np.ptp(pts, axis=0).max() <= 0:
        raise ScanError("This 3D file has no size.")
    if (up or ("z" if kind == "stl" else "y")) == "z":
        pts, normals = pts[:, [0, 2, 1]] * [1, 1, -1], normals[:, [0, 2, 1]] * [1, 1, -1]

    def grid(pts):
        lo = pts.min(0)
        step = float(np.ptp(pts, axis=0).max()) / (detail - 2)
        return (pts - lo) / step + 1, step

    rough, _ = grid(pts)
    box = np.zeros(np.ceil(rough.max(0)).astype(int) + 2, bool)
    box[tuple(rough.astype(int).T)] = True
    yaw = best_yaw(box)
    if yaw:
        c, s = np.cos(yaw), np.sin(yaw)
        turn = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        pts, normals = pts @ turn.T, normals @ turn.T
    at, step = grid(pts)
    dims = np.ceil(at.max(0)).astype(int) + 1
    inside, shell = _inside(at, normals, dims)
    solid = biggest(inside | shell)

    total = np.zeros((int(np.prod(dims)), 3))
    flat = np.ravel_multi_index(tuple(at.astype(int).T), tuple(dims))
    for k in range(3):
        total[:, k] = np.bincount(flat, (colour[:, k] / 255.0) ** 2.2, minlength=len(total))
    n = np.bincount(flat, minlength=len(total))
    seen = n > 0
    paint = np.zeros((len(total), 3), np.uint8)
    paint[seen] = np.clip((total[seen] / n[seen, None]) ** (1 / 2.2) * 255 + 0.5, 0, 255)
    paint = spread(paint.reshape(*dims, 3), seen.reshape(dims))
    solid, paint = trim(solid, paint)
    return Shape(solid, paint)
