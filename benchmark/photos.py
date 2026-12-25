"""Render test photos of 3D models the way people really shoot, with exact ground truth.

    python benchmark/photos.py models/*.glb --out scenes

Each object gets sixteen photos: a low lap and a high lap of eight, through a
phone lens, on a table that casts shadows and reflects light. Nothing is
perfect: turns are uneven by about 5 degrees, the phone drifts and tilts, the
object isn't put back on exactly the same spot, and the light stays where the
room is while the object turns.

    <out>/<name>/images/NN.jpg   photos
    <out>/<name>/masks/NN.png    exact outlines
    <out>/<name>/truth.npz       which cells of a 64^3 grid the object fills
    <out>/<name>/shots.json      lens, and the phone's tilt with 1 degree of error

Needs pyrender and trimesh. On Linux without a display:
    PYOPENGL_PLATFORM=egl python benchmark/photos.py ...
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

np.infty = np.inf                   # pyrender still uses the old name
import pyrender  # noqa: E402
import trimesh  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage  # noqa: E402

W, H = 768, 1024
FOCAL = 24 / 43.27 * np.hypot(W, H)  # 24 mm equivalent, the main camera on most phones
GRID = 64


def look_at(eye: np.ndarray, target: np.ndarray, roll: float = 0.0) -> np.ndarray:
    z = (eye - target) / np.linalg.norm(eye - target)
    x = np.cross([0, 1.0, 0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c, s = np.cos(roll), np.sin(roll)
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = c * x + s * y, -s * x + c * y, z, eye
    return pose


def load(path: Path) -> trimesh.Scene:
    """The model, scaled to fit [-1, 1] and made matt: the renderer shows metal as black."""
    scene = trimesh.load(str(path), force="scene")
    lo, hi = scene.bounds
    fit = np.eye(4)
    fit[:3, :3] *= 2 / (hi - lo).max()
    fit[:3, 3] = -(lo + hi) / (hi - lo).max()
    scene.apply_transform(fit)
    for mesh in scene.geometry.values():
        material = getattr(getattr(mesh, "visual", None), "material", None)
        if material is not None and hasattr(material, "metallicFactor"):
            material.metallicFactor = 0.0
            material.roughnessFactor = max(0.6, material.roughnessFactor or 0.0)
    return scene


def truth(scene: trimesh.Scene) -> np.ndarray:
    """The space the object encloses: its surface, with everything the outside air can't reach filled in."""
    mesh = trimesh.util.concatenate([g for g in scene.dump() if hasattr(g, "faces")])
    points, _ = trimesh.sample.sample_surface_even(mesh, 400_000, seed=0)
    cells = np.clip(((points + 1) / 2 * GRID).astype(int), 0, GRID - 1)
    shell = np.zeros((GRID,) * 3, bool)
    shell[tuple(cells.T)] = True
    return ndimage.binary_fill_holes(shell)


def table_top(rng, kind: str) -> Image.Image:
    n, base = 1024, rng.uniform(60, 215, 3)
    if kind == "plain":
        picture = np.ones((n, n, 3)) * base
    elif kind == "wood":
        red = rng.uniform(120, 200)
        grain = cv2.resize(rng.normal(0, 1, (n, 24)).astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC)
        picture = np.array([red, red * 0.75, red * 0.52]) * (1 + 0.10 * grain[..., None])
    else:
        weave = cv2.GaussianBlur(rng.normal(0, 1, (n, n)).astype(np.float32), (0, 0), 6)
        picture = base * (1 + 0.07 * (weave / weave.std())[..., None])
    return Image.fromarray(np.clip(picture, 0, 255).astype(np.uint8))


def shoot(path: Path, out: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(exist_ok=True)
    model = load(path)
    scene = pyrender.Scene.from_trimesh_scene(model, bg_color=[0, 0, 0, 0], ambient_light=[0.32] * 3)
    ground, s = model.bounds[0][1], 14.0
    kind = ("plain", "wood", "cloth")[seed % 3]
    material = trimesh.visual.material.PBRMaterial(baseColorTexture=table_top(rng, kind), metallicFactor=0.0, roughnessFactor=0.95)
    table = trimesh.Trimesh([[-s, ground, -s], [s, ground, -s], [s, ground, s], [-s, ground, s]], [[0, 2, 1], [0, 3, 2]], process=False,
                            visual=trimesh.visual.TextureVisuals(uv=[[0, 0], [3, 0], [3, 3], [0, 3]], material=material))
    table_node = scene.add(pyrender.Mesh.from_trimesh(table, smooth=False))
    camera = scene.add(pyrender.IntrinsicsCamera(FOCAL, FOCAL, W / 2, H / 2, znear=0.05, zfar=60.0), pose=np.eye(4))
    lamp_angle = rng.uniform(0, 2 * np.pi)
    lamp = scene.add(pyrender.DirectionalLight(color=rng.uniform(0.86, 1.0, 3), intensity=2.6), pose=np.eye(4))
    fill = scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=1.1), pose=np.eye(4))
    renderer = pyrender.OffscreenRenderer(W, H)
    wall, cast = rng.uniform(90, 225, 3), rng.uniform(0.93, 1.07, 3)
    laps = [(np.radians(rng.uniform(4, 13)), rng.uniform(3.4, 4.6)), (np.radians(rng.uniform(29, 46)), rng.uniform(3.4, 4.6))]
    framing = rng.normal(0, 0.06, (2, 3))
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    vignette = 1 - 0.56 * (((x - W / 2) / W) ** 2 + ((y - H / 2) / H) ** 2)
    shots = []
    for i in range(16):
        lap = i // 8
        tilt, distance = laps[lap]
        turn = 2 * np.pi * (i % 8) / 8 + np.radians(rng.normal(0, 5.0)) * (i > 0)
        tilt += np.radians(rng.normal(0, 0.8))
        distance *= 1 + rng.normal(0, 0.02)
        aim = framing[lap] + rng.normal(0, 0.05, 3) * [1, 0.3, 1]           # not put back exactly on its spot
        eye = aim + distance * np.array([np.cos(tilt) * np.sin(turn), np.sin(tilt), np.cos(tilt) * np.cos(turn)])
        eye[1] = max(eye[1], ground + 0.15)
        pose = look_at(eye, aim, np.radians(rng.normal(0, 1.2)))
        scene.set_pose(camera, pose)
        scene.set_pose(fill, look_at(eye + [0, 1.0, 0], aim))
        scene.set_pose(lamp, look_at(np.array([np.sin(turn + lamp_angle) * 2.2, 3.6, np.cos(turn + lamp_angle) * 2.2]), np.zeros(3)))
        colour, depth = renderer.render(scene, flags=pyrender.RenderFlags.SHADOWS_DIRECTIONAL)
        table_node.mesh.is_visible = False
        mask = renderer.render(scene, flags=pyrender.RenderFlags.DEPTH_ONLY) > 0
        table_node.mesh.is_visible = True
        room = wall * (1.05 - 0.25 * y[..., None] / H)
        photo = np.where((depth > 0)[..., None], colour.astype(np.float32), room) * vignette[..., None] * cast
        photo = cv2.GaussianBlur(photo, (0, 0), 0.7) + rng.normal(0, 2.5, photo.shape)
        Image.fromarray(np.clip(photo, 0, 255).astype(np.uint8)).save(out / "images" / f"{i:02d}.jpg", quality=90)
        Image.fromarray((mask * 255).astype(np.uint8)).save(out / "masks" / f"{i:02d}.png")
        forward, right = -pose[:3, 2], pose[:3, 0]
        shots.append({"tilt": float(np.arcsin(-forward[1]) + np.radians(rng.normal(0, 1))),
                      "roll": float(np.arcsin(right[1]) + np.radians(rng.normal(0, 1)))})
    renderer.delete()
    np.savez_compressed(out / "truth.npz", solid=truth(model))
    (out / "shots.json").write_text(json.dumps({"focal": float(FOCAL), "table": kind, "shots": shots}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=Path("scenes"))
    a = p.parse_args()
    for k, model_path in enumerate(sorted(a.models)):
        shoot(model_path, a.out / model_path.stem, seed=700 + k)
        print(model_path.stem, flush=True)
