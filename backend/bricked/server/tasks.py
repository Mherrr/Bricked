"""What the worker does for each kind of job. Database work is kept in short transactions around the slow parts."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable

import cv2
import numpy as np

from ..engine import pipeline, render
from ..engine.booklet import booklet
from ..engine.cutout import Cutout, assess, cut_out
from ..engine.model import Model
from ..engine.photos import PhotoError, Shot
from ..engine.scan import ScanError, read_scan
from ..engine.shape import Shape
from ..engine.solve import CaptureError
from . import queue, storage
from .db import BrickModel, Build, Photo, now, session

log = logging.getLogger("bricked.tasks")
SORRY = "Something went wrong on our side. Please try again."
FOR_PEOPLE = (CaptureError, ScanError, PhotoError)      # their messages are written for the person using the app


def _read(photo: Photo) -> Shot:
    image = cv2.imdecode(np.frombuffer(storage.get(photo.key), np.uint8), cv2.IMREAD_COLOR)
    known = dict(photo.shot)
    return Shot(image, known.pop("focal") * max(image.shape[:2]), **known)


def _preview(image: np.ndarray, mask: np.ndarray, side: int = 420) -> bytes:
    """The photo with everything but the object faded, so a bad cut-out is obvious at a glance."""
    s = side / max(image.shape[:2])
    small = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    keep = cv2.resize(mask, small.shape[1::-1], interpolation=cv2.INTER_AREA)[..., None].astype(np.float32) / 255
    faded = cv2.cvtColor(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR) * 0.18 + 200
    out = small * keep + faded * (1 - keep)
    return cv2.imencode(".jpg", out.astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()


def _cut(photo: Photo, shot: Shot) -> Cutout:
    """Cut out one photo and store the result."""
    found = cut_out(shot.image)
    folder = photo.key.rsplit(".", 1)[0]
    mask_key = storage.put(f"{folder}.mask.png", cv2.imencode(".png", found.mask)[1].tobytes())
    preview_key = storage.put(f"{folder}.cut.jpg", _preview(shot.image, found.mask))
    problem = pipeline.photo_problem(shot, found)
    with session() as db:
        row = db.get(Photo, photo.id)
        if row is None or row.key != photo.key:         # deleted or retaken in the meantime
            storage.delete(mask_key, preview_key)
        else:
            row.mask_key, row.preview_key, row.problem, row.state = mask_key, preview_key, problem, "ready"
    return found


def cutout(photo_id: str) -> None:
    with session() as db:
        photo = db.get(Photo, photo_id)
    if photo is not None and photo.state == "waiting":
        _cut(photo, _read(photo))


def shape(build_id: str) -> None:
    """Photos to a 3D shape, then straight on to the first brick model."""
    with session() as db:
        build = db.get(Build, build_id)
        if build is None or build.state != "working":
            return
        photos = list(build.photos)
    last = 0.0

    def progress(stage: str, share: float) -> None:
        nonlocal last
        if share < 1 and time.monotonic() - last < 0.4:
            return
        last = time.monotonic()
        with session() as db:
            row = db.get(Build, build_id)
            if row is not None:
                row.stage, row.progress = stage, share

    if build.source == "scan":
        progress("shape", 0.2)
        solid = read_scan(storage.get(build.wanted["file"]), build.wanted["kind"], build.wanted.get("up"))
        report = None
    else:
        shots, cutouts = [], []
        for i, photo in enumerate(photos):
            shot = _read(photo)
            shots.append(shot)
            if storage.exists(photo.mask_key):
                mask = cv2.imdecode(np.frombuffer(storage.get(photo.mask_key), np.uint8), cv2.IMREAD_GRAYSCALE)
                cutouts.append(assess(mask))
            else:
                cutouts.append(_cut(photo, shot))
            progress("cutout", (i + 1) / len(photos))
        solid, found = pipeline.reconstruct(shots, build.turntable, lambda s, v: progress(s, v) if s != "cutout" else None, cutouts)
        report = {"used": len(found.used), "total": len(photos), "rough": found.rough,
                  "left_out": [photos[i].position for i in range(len(photos)) if i not in found.used],
                  "fit": round(found.fit, 5), "explained": round(found.explained, 4)}
        with session() as db:
            for i, text in found.problems.items():
                row = db.get(Photo, photos[i].id)
                if row is not None:
                    row.problem = text
    progress("bricks", 0.0)
    key = storage.put(f"builds/{build_id}/shape.npz", solid.save())
    with session() as db:
        row = db.get(Build, build_id)
        if row is None:                                 # deleted while we were working
            storage.delete_folder(f"builds/{build_id}")
            return
        row.shape_key, row.report = key, report
        first = _want_model(db, row, row.wanted["size"], row.wanted["style"], row.wanted["stand"])
        first_id = first.id
    model(first_id)
    with session() as db:
        row = db.get(Build, build_id)
        if row is not None:
            row.state, row.stage, row.progress, row.error, row.finished_at = "ready", "", 1.0, None, now()


def _want_model(db, build: Build, size: int, style: str, stand: str) -> BrickModel:
    for row in build.models:
        if (row.size, row.style, row.stand) == (size, style, stand):
            return row
    row = BrickModel(build_id=build.id, size=size, style=style, stand=stand)
    build.models.append(row)
    db.flush()
    return row


def model(model_id: str) -> None:
    with session() as db:
        row = db.get(BrickModel, model_id)
        build = db.get(Build, row.build_id) if row is not None else None
    if row is None or build is None or build.shape_key is None:
        return
    made = pipeline.build(Shape.load(storage.get(build.shape_key)), row.size, row.style, row.stand)
    folder = f"builds/{build.id}/models/{row.id}"
    storage.put(f"{folder}/preview.png", render.png(render.draw(made.bricks, 900, 900)))
    key = storage.put(f"{folder}/model.json", json.dumps(made.to_json(), separators=(",", ":")).encode())
    with session() as db:
        fresh = db.get(BrickModel, model_id)
        if fresh is None:
            storage.delete_folder(folder)
        else:
            # A rebuilt shape changes the model, so any old instructions no longer match.
            fresh.key, fresh.pieces, fresh.state, fresh.booklet = key, len(made.bricks), "ready", None


def make_booklet(model_id: str) -> None:
    with session() as db:
        row = db.get(BrickModel, model_id)
        title = db.get(Build, row.build_id).title if row is not None else ""
    if row is None or not storage.exists(row.key):
        return
    made = Model.from_json(json.loads(storage.get(row.key)))
    key = storage.put(row.key.replace("model.json", "instructions.pdf"), booklet(made, title))
    with session() as db:
        fresh = db.get(BrickModel, model_id)
        if fresh is not None:
            fresh.booklet = key


HANDLERS: dict[str, Callable[[str], None]] = {"cutout": cutout, "shape": shape, "model": model, "booklet": make_booklet}


def give_up(kind: str, target: str, message: str) -> None:
    """Record on the thing itself that its job failed, in words for the person waiting."""
    with session() as db:
        if kind == "cutout" and (photo := db.get(Photo, target)):
            photo.state, photo.problem = "failed", message
        elif kind == "shape" and (build := db.get(Build, target)):
            build.state, build.error, build.finished_at = "failed", message, now()
        elif kind == "model" and (row := db.get(BrickModel, target)):
            row.state = "failed"
        elif kind == "booklet" and (row := db.get(BrickModel, target)):
            row.booklet = None


def run(kind: str, target: str) -> str | None:
    """Do one job. Returns an error for the job log, or None."""
    try:
        HANDLERS[kind](target)
        return None
    except FOR_PEOPLE as e:
        give_up(kind, target, str(e))
        return f"{type(e).__name__}: {e}"
    except Exception as e:  # noqa: BLE001 - one bad job must not stop the worker
        log.exception("%s job for %s failed", kind, target)
        give_up(kind, target, SORRY)
        return f"{type(e).__name__}: {e}"[:2000]


__all__ = ["HANDLERS", "SORRY", "give_up", "queue", "run"]
