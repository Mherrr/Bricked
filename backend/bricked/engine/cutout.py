"""Separate the object from its background with IS-Net (Apache-2.0) on ONNX Runtime."""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass

import cv2
import numpy as np

from .weights import SIDE, cutout_model

SURE, MAYBE = 128, 96       # mask values: at least SURE is the object, MAYBE could belong to it

_lock = threading.Lock()
_session = None


def _model():
    global _session
    with _lock:
        if _session is None:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            # Without this the runtime keeps every buffer it ever used: 1.6 GB instead of 1.0.
            opts.enable_cpu_mem_arena = False
            opts.enable_mem_pattern = False
            threads = int(os.environ.get("BRICKED_THREADS", "0"))
            if threads:
                opts.intra_op_num_threads = threads
            wanted = ("CUDAExecutionProvider", "CPUExecutionProvider")
            providers = [p for p in wanted if p in ort.get_available_providers()]
            _session = ort.InferenceSession(str(cutout_model()), opts, providers=providers)
    return _session


@dataclass
class Cutout:
    mask: np.ndarray        # uint8 alpha, 0..255, same size as the photo
    share: float            # part of the frame the object covers
    cropped: float          # part of the outline that runs into the frame's edge
    problem: str | None     # what to tell the person, or None if it looks usable


def predict(image: np.ndarray) -> np.ndarray:
    """Soft object mask for a BGR photo, before any clean-up."""
    net = _model()
    x = cv2.resize(image, (SIDE, SIDE), interpolation=cv2.INTER_AREA if image.shape[0] > SIDE else cv2.INTER_LINEAR)
    x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32)
    x = x / max(float(x.max()), 1.0) - 0.5
    y = net.run([net.get_outputs()[0].name], {net.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0][0, 0]
    y = (y - y.min()) / max(float(y.max() - y.min()), 1e-6)
    return cv2.resize((y * 255).astype(np.uint8), image.shape[1::-1], interpolation=cv2.INTER_LINEAR)


def clean(alpha: np.ndarray) -> np.ndarray:
    """Keep the main object, and mark loose bits near it as uncertain.

    The main object is the biggest piece, favouring the middle of the frame. A
    separate bit close by may be a lamp whose chain was too thin to see, or
    just something else on the table. One photo can't tell, so it gets the
    value ``MAYBE``: it never contradicts the other photos, and it only becomes
    part of the model if enough of them show it attached.
    """
    solid = (alpha >= SURE).astype(np.uint8)
    count, label, stats, centre = cv2.connectedComponentsWithStats(solid)
    if count < 2:
        return np.zeros_like(alpha)
    h, w = alpha.shape
    away = np.hypot((centre[1:, 0] - w / 2) / w, (centre[1:, 1] - h / 2) / h)
    main = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA] * np.exp(-4 * away ** 2)))
    body = (label == main).astype(np.uint8)
    # Soft edge pixels stay when they belong to the kept piece, below the level that means "maybe".
    near = cv2.dilate(body, np.ones((7, 7), np.uint8)) > 0
    out = np.where(body > 0, alpha, np.where(near, np.minimum(alpha, MAYBE // 2), 0)).astype(np.uint8)
    size = stats[main]
    reach = 0.35 * np.hypot(size[cv2.CC_STAT_WIDTH], size[cv2.CC_STAT_HEIGHT])
    gap = cv2.distanceTransform(1 - body, cv2.DIST_L2, 5)
    for k in range(1, count):
        if k != main and stats[k, cv2.CC_STAT_AREA] > 0.002 * size[cv2.CC_STAT_AREA]:
            piece = label == k
            if gap[piece].min() < reach:
                out[piece] = MAYBE
    return out


def cut_out(image: np.ndarray) -> Cutout:
    return assess(clean(predict(image)))


def assess(mask: np.ndarray) -> Cutout:
    solid = mask >= SURE
    h, w = mask.shape
    share = float(solid.mean())
    if share < 0.004:
        return Cutout(mask, share, 0.0, "We couldn't find an object in this photo.")
    contours, _ = cv2.findContours(solid.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outline = np.concatenate([c[:, 0] for c in contours])
    edge = (outline[:, 0] < 2) | (outline[:, 1] < 2) | (outline[:, 0] > w - 3) | (outline[:, 1] > h - 3)
    cropped = float(edge.mean())
    problem = None
    if share > 0.9:
        problem = "The object fills the whole photo. Step back so all of it is visible."
    elif cropped > 0.02:
        problem = "Part of the object is cut off. Step back so all of it is visible."
    elif share < 0.012:
        problem = "The object is very small in this photo. Move closer."
    return Cutout(mask, share, cropped, problem)
