"""The HTTP API."""

from __future__ import annotations

import json
import re
import secrets
from datetime import timedelta
from typing import Annotated, Literal

import cv2
from fastapi import APIRouter, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from ..engine import export
from ..engine.model import Model
from ..engine.photos import PhotoError, load_shot
from ..engine.pipeline import SIZES
from ..engine.scan import TYPES
from ..engine.solve import MIN_VIEWS
from . import auth, limits, queue, storage
from .db import BrickModel, Build, Photo, User, new_id, now, session
from .settings import settings
from .tasks import _want_model

api = APIRouter(prefix="/api")
Title = Annotated[str, StringConstraints(strip_whitespace=True, max_length=80)]
Email = Annotated[str, StringConstraints(strip_whitespace=True, to_lower=True, max_length=254, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")]
Password = Annotated[str, StringConstraints(min_length=8, max_length=200)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NewBuild(Strict):
    title: Title = ""
    turntable: bool = True


class ChangeBuild(Strict):
    title: Title | None = None
    turntable: bool | None = None


class Wish(Strict):
    """What to make: the longest side in studs, the kind of pieces, and whether to add a stand."""

    size: int = Field(20, ge=SIZES[0], le=SIZES[1])
    style: Literal["bricks", "plates"] = "bricks"
    stand: Literal["auto", "always", "never"] = "auto"


class ShotFacts(Strict):
    """What the capture screen knows about a photo. Angles in radians."""

    position: int = Field(ge=0, lt=1000)
    ring: int | None = Field(None, ge=0, le=9)
    angle: float | None = Field(None, ge=-100, le=100)
    heading: float | None = Field(None, ge=-100, le=100)
    tilt: float | None = Field(None, ge=-1.6, le=1.6)
    roll: float | None = Field(None, ge=-3.2, le=3.2)


class Credentials(Strict):
    email: Email
    password: Password


class ShareWish(Strict):
    model: str


# ---------------------------------------------------------------- describing things

def _photo(p: Photo) -> dict:
    return {"id": p.id, "position": p.position, "ring": p.shot.get("ring"), "state": p.state, "problem": p.problem,
            "preview": f"/api/photos/{p.id}/preview?v={'cut' if p.preview_key else 'raw'}"}


def _model(m: BrickModel) -> dict:
    return {"id": m.id, "size": m.size, "style": m.style, "stand": m.stand, "state": m.state, "pieces": m.pieces,
            "booklet": "none" if m.booklet is None else "waiting" if m.booklet == "waiting" else "ready"}


def _brief(b: Build) -> dict:
    ready = [m for m in b.models if m.state == "ready"]
    return {"id": b.id, "title": b.title, "state": b.state, "source": b.source, "created_at": b.created_at.isoformat(),
            "shared": b.share_slug is not None, "photos": len(b.photos), "pieces": ready[-1].pieces if ready else None,
            "cover": f"/api/models/{ready[-1].id}/preview.png" if ready else None}


def _build(db, b: Build) -> dict:
    photos = [_photo(p) for p in b.photos]
    kept = min((p.created_at for p in b.photos), default=None)
    return {**_brief(b), "turntable": b.turntable, "stage": b.stage, "progress": round(b.progress, 3), "error": b.error,
            "photos": photos, "models": [_model(m) for m in b.models], "report": b.report,
            "ahead": queue.ahead(db, "shape", b.id) if b.state == "working" else 0,
            "photos_until": (kept + timedelta(hours=settings().photo_hours)).isoformat() if kept else None,
            "share": {"slug": b.share_slug, "model": b.shared_model} if b.share_slug else None}


def _me(user: User | None) -> dict:
    return {"signed_in": user is not None and user.email is not None, "email": user.email if user else None}


# ---------------------------------------------------------------- finding things

def _mine(request: Request, db, build_id: str) -> Build:
    user = auth.require(request, db)
    build = db.get(Build, build_id)
    if build is None or build.user_id != user.id:       # same answer either way, so ids can't be probed
        raise HTTPException(404, "We couldn't find that model.")
    return build


def _visible_model(request: Request, db, model_id: str) -> tuple[BrickModel, Build]:
    """A model the caller owns, or one its owner has shared."""
    row = db.get(BrickModel, model_id)
    build = db.get(Build, row.build_id) if row else None
    if build is not None:
        shared = build.share_slug is not None and build.shared_model == row.id
        user = auth.current(request, db)
        if shared or (user is not None and build.user_id == user.id):
            return row, build
    raise HTTPException(404, "We couldn't find that model.")


def _editable(build: Build) -> None:
    if build.state == "working":
        raise HTTPException(409, "This model is being made right now. Wait for it to finish.")


def _read(file: UploadFile, limit: int, too_big: str) -> bytes:
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, too_big)
    return data


# ---------------------------------------------------------------- accounts

@api.get("/me")
def me(request: Request) -> dict:
    with session() as db:
        return _me(auth.current(request, db))


@api.post("/signup")
def sign_up(body: Credentials, request: Request, response: Response) -> dict:
    limits.hit(f"signup:{limits.client(request)}", 10, 3600)
    password = auth.hash_password(body.password)
    try:
        with session() as db:
            user = auth.current(request, db)
            if user is None or user.email is not None:
                user = User()
                db.add(user)
            user.email, user.password = body.email, password
            db.flush()
            auth.log_in(response, db, user)
            return _me(user)
    except IntegrityError:
        raise HTTPException(409, "There's already an account with this email. Sign in instead.") from None


@api.post("/login")
def sign_in(body: Credentials, request: Request, response: Response) -> dict:
    limits.hit(f"login:{limits.client(request)}", 30, 900)
    limits.hit(f"login:{body.email}", 10, 900, "Too many tries for this account. Wait 15 minutes.")
    with session() as db:
        account = db.scalar(select(User).where(User.email == body.email))
        if not auth.check_password(body.password, account.password if account else None):
            raise HTTPException(401, "That email and password don't match.")
        before = auth.current(request, db)
        if before is not None:
            auth.merge(db, before, account)
        auth.log_in(response, db, account)
        return _me(account)


@api.post("/logout")
def sign_out(request: Request, response: Response) -> dict:
    with session() as db:
        auth.log_out(request, response, db)
    return _me(None)


@api.delete("/me")
def delete_account(request: Request, response: Response) -> dict:
    """Delete the account and everything in it."""
    with session() as db:
        user = auth.require(request, db)
        folders = [f"builds/{b}" for b in db.scalars(select(Build.id).where(Build.user_id == user.id))]
        db.delete(user)
        response.delete_cookie(auth.COOKIE, path="/")
    for folder in folders:
        storage.delete_folder(folder)
    return _me(None)


# ---------------------------------------------------------------- builds

@api.get("/builds")
def list_builds(request: Request) -> list[dict]:
    with session() as db:
        user = auth.current(request, db)
        if user is None:
            return []
        rows = db.scalars(select(Build).where(Build.user_id == user.id).order_by(Build.created_at.desc()).limit(200)).all()
        return [_brief(b) for b in rows if b.state != "draft" or b.photos]


@api.post("/builds", status_code=201)
def new_build(body: NewBuild, request: Request, response: Response) -> dict:
    limits.hit(f"new:{limits.client(request)}", settings().builds_per_day * 3, 86400)
    with session() as db:
        user = auth.guest(request, response, db)
        build = Build(user_id=user.id, title=body.title, turntable=body.turntable, wanted={})
        db.add(build)
        db.flush()
        return _build(db, build)


@api.get("/builds/{build_id}")
def get_build(build_id: str, request: Request) -> dict:
    with session() as db:
        return _build(db, _mine(request, db, build_id))


@api.patch("/builds/{build_id}")
def change_build(build_id: str, body: ChangeBuild, request: Request) -> dict:
    with session() as db:
        build = _mine(request, db, build_id)
        if body.title is not None and body.title != build.title:
            build.title = body.title
            for m in build.models:                      # the title is printed on the cover
                if m.booklet != "waiting":
                    m.booklet = None
        if body.turntable is not None:
            _editable(build)
            build.turntable = body.turntable
        return _build(db, build)


@api.delete("/builds/{build_id}")
def delete_build(build_id: str, request: Request) -> dict:
    with session() as db:
        db.delete(_mine(request, db, build_id))
    storage.delete_folder(f"builds/{build_id}")
    return {"deleted": build_id}


# ---------------------------------------------------------------- photos and scans

@api.post("/builds/{build_id}/photos", status_code=201)
def add_photo(build_id: str, request: Request, file: Annotated[UploadFile, File()], facts: Annotated[str, Form()],
              exif: Annotated[UploadFile | None, File()] = None) -> dict:
    """Store one photo and queue its cut-out. Sending the same position again replaces the photo."""
    limits.hit(f"photo:{limits.client(request)}", 600, 3600)
    s = settings()
    try:
        known = ShotFacts.model_validate_json(facts)
    except ValueError as e:
        raise HTTPException(422, "The photo's details were not understood.") from e
    with session() as db:                               # check before doing any work
        build = _mine(request, db, build_id)
        _editable(build)
        if len(build.photos) >= s.max_photos and all(p.position != known.position for p in build.photos):
            raise HTTPException(409, f"That's the limit: {s.max_photos} photos.")
    data = _read(file, s.max_photo_bytes, "This photo is too large. Use one under 25 MB.")
    extra = _read(exif, 200_000, "This photo's details are too large.") if exif else None
    try:
        shot = load_shot(data, extra, **known.model_dump(exclude={"position"}))
    except PhotoError as e:
        raise HTTPException(422, str(e)) from e
    # What's stored is a fresh, upright copy: no location, no serial numbers, nothing the phone wrote.
    photo_id = new_id()
    clean = cv2.imencode(".jpg", shot.image, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
    key = storage.put(f"builds/{build_id}/photos/{photo_id}.jpg", clean)
    facts_kept = {"focal": shot.focal / max(shot.image.shape[:2]), "focal_known": shot.focal_known, "tilt": shot.tilt,
                  "roll": shot.roll, "heading": shot.heading, "ring": shot.ring, "angle": shot.angle}
    stale: list[str | None] = []
    try:
        with session() as db:
            build = _mine(request, db, build_id)
            _editable(build)
            old = db.scalar(select(Photo).where(Photo.build_id == build_id, Photo.position == known.position))
            if old is not None:
                stale = [old.key, old.mask_key, old.preview_key]
                db.delete(old)
                db.flush()
            photo = Photo(id=photo_id, build_id=build_id, position=known.position, key=key, shot=facts_kept)
            db.add(photo)
            build.source = "photos"
            queue.add(db, "cutout", photo_id, priority=1)
            db.flush()
            out = _photo(photo)
    except (HTTPException, IntegrityError) as e:
        storage.delete(key)
        if isinstance(e, HTTPException):
            raise
        raise HTTPException(409, "This photo was sent twice at the same moment. Try again.") from e
    storage.delete(*stale)
    return out


@api.delete("/builds/{build_id}/photos/{photo_id}")
def delete_photo(build_id: str, photo_id: str, request: Request) -> dict:
    with session() as db:
        build = _mine(request, db, build_id)
        _editable(build)
        photo = db.get(Photo, photo_id)
        if photo is None or photo.build_id != build.id:
            raise HTTPException(404, "That photo is already gone.")
        keys = [photo.key, photo.mask_key, photo.preview_key]
        db.delete(photo)
    storage.delete(*keys)
    return {"deleted": photo_id}


@api.get("/photos/{photo_id}/preview")
def photo_preview(photo_id: str, request: Request) -> Response:
    with session() as db:
        user = auth.require(request, db)
        photo = db.get(Photo, photo_id)
        if photo is None or db.get(Build, photo.build_id).user_id != user.id:
            raise HTTPException(404, "That photo is gone.")
        key = photo.preview_key or photo.key
    if not storage.exists(key):
        raise HTTPException(404, "That photo is gone.")
    return FileResponse(storage.path(key), media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})


@api.post("/builds/{build_id}/scan")
def add_scan(build_id: str, request: Request, file: Annotated[UploadFile, File()],
             up: Annotated[Literal["y", "z"] | None, Form()] = None) -> dict:
    """Use a 3D file instead of photos."""
    limits.hit(f"scan:{limits.client(request)}", 40, 3600)
    kind = (file.filename or "").rsplit(".", 1)[-1].lower()
    if kind not in TYPES:
        raise HTTPException(415, "Use a GLB, OBJ, PLY, STL or ZIP file.")
    with session() as db:
        _editable(_mine(request, db, build_id))
    data = _read(file, settings().max_scan_bytes, "This 3D file is too large. Use one under 80 MB.")
    key = storage.put(f"builds/{build_id}/scan.{kind}", data)
    with session() as db:
        build = _mine(request, db, build_id)
        _editable(build)
        build.source = "scan"
        build.wanted = {**build.wanted, "file": key, "kind": kind, "up": up}
        if not build.title:
            build.title = re.sub(r"[_\-.]+", " ", (file.filename or "").rsplit(".", 1)[0]).strip()[:80]
        return _build(db, build)


@api.post("/builds/{build_id}/start", status_code=202)
def start(build_id: str, body: Wish, request: Request) -> dict:
    """Make the shape and its first brick model."""
    with session() as db:
        build = _mine(request, db, build_id)
        _editable(build)
        if build.source == "photos" and len(build.photos) < MIN_VIEWS:
            raise HTTPException(409, f"Add at least {MIN_VIEWS} photos. Sixteen gives a much better model.")
        if build.source == "scan" and not storage.exists(build.wanted.get("file")):
            raise HTTPException(409, "Add the 3D file again.")
        owner = build.user_id
    limits.hit(f"build:{owner}", settings().builds_per_day, 86400, "You've reached today's limit. Come back tomorrow.")
    with session() as db:
        build = _mine(request, db, build_id)
        _editable(build)
        old = [m.id for m in build.models]
        build.models.clear()                            # a new shape makes the old models wrong
        build.share_slug = build.shared_model = None
        build.wanted = {**build.wanted, **body.model_dump()}
        build.state, build.stage, build.progress, build.error = "working", "queued", 0.0, None
        build.started_at, build.finished_at = now(), None
        queue.add(db, "shape", build.id, priority=3)
        db.flush()
        out = _build(db, build)
    for m in old:
        storage.delete_folder(f"builds/{build_id}/models/{m}")
    return out


# ---------------------------------------------------------------- brick models

@api.post("/builds/{build_id}/models", status_code=202)
def want_model(build_id: str, body: Wish, request: Request) -> dict:
    """The same shape at another size or in other pieces. Takes a second or two."""
    with session() as db:
        build = _mine(request, db, build_id)
        if build.shape_key is None or build.state != "ready":
            raise HTTPException(409, "The shape isn't ready yet.")
        owner = build.user_id
        row = next((m for m in build.models if (m.size, m.style, m.stand) == (body.size, body.style, body.stand)), None)
        if row is not None and row.state != "failed":
            return _model(row)
    limits.hit(f"model:{owner}", 300, 86400)
    with session() as db:
        row = _want_model(db, _mine(request, db, build_id), body.size, body.style, body.stand)
        if row.state != "ready":
            row.state = "waiting"
            queue.add(db, "model", row.id, priority=2)
        return _model(row)


@api.get("/models/{model_id}/state")
def model_state(model_id: str, request: Request) -> dict:
    with session() as db:
        return _model(_visible_model(request, db, model_id)[0])


@api.post("/models/{model_id}/booklet", status_code=202)
def want_booklet(model_id: str, request: Request) -> dict:
    limits.hit(f"booklet:{limits.client(request)}", 60, 3600)
    with session() as db:
        row, _ = _visible_model(request, db, model_id)
        if row.state != "ready":
            raise HTTPException(409, "This model isn't ready yet.")
        if row.booklet is None:
            row.booklet = "waiting"
            queue.add(db, "booklet", row.id, priority=4)
        return _model(row)


def _filename(title: str, ending: str) -> str:
    base = re.sub(r"[^A-Za-z0-9]+", "-", title).strip("-").lower()[:50] or "brick-model"
    return f'attachment; filename="{base}{ending}"'


@api.get("/models/{model_id}/{name}")
def model_file(model_id: str, name: str, request: Request) -> Response:
    with session() as db:
        row, build = _visible_model(request, db, model_id)
    if row.state != "ready" or not storage.exists(row.key):
        raise HTTPException(409, "This model isn't ready yet.")
    cache = {"Cache-Control": "private, max-age=86400"}
    if name == "model.json":
        return FileResponse(storage.path(row.key), media_type="application/json", headers=cache)
    if name == "preview.png":
        return FileResponse(storage.path(row.key.replace("model.json", "preview.png")), media_type="image/png", headers=cache)
    if name == "instructions.pdf":
        if not storage.exists(row.booklet if row.booklet != "waiting" else None):
            raise HTTPException(409, "The instructions aren't ready yet.")
        return FileResponse(storage.path(row.booklet), media_type="application/pdf",
                            headers={"Content-Disposition": _filename(build.title, "-instructions.pdf"), "Cache-Control": "private, no-cache"})
    text = {
        "parts.json": ("application/json", ".json", lambda m: json.dumps(m.parts_list())),
        "model.ldr": ("text/plain", ".ldr", lambda m: export.ldraw(m, build.title)),
        "bricklink.xml": ("application/xml", "-bricklink.xml", export.bricklink_xml),
        "rebrickable.csv": ("text/csv", "-rebrickable.csv", export.rebrickable_csv),
        "parts.csv": ("text/csv", "-parts.csv", export.parts_csv),
    }.get(name)
    if text is None:
        raise HTTPException(404, "There is no such file.")
    kind, ending, make = text
    model = Model.from_json(json.loads(storage.get(row.key)))
    headers = cache if name == "parts.json" else {**cache, "Content-Disposition": _filename(build.title, ending)}
    return PlainTextResponse(make(model), media_type=kind, headers=headers)


# ---------------------------------------------------------------- sharing

@api.post("/builds/{build_id}/share")
def share(build_id: str, body: ShareWish, request: Request) -> dict:
    """Give a model a link anyone can open. Photos are never shared."""
    with session() as db:
        build = _mine(request, db, build_id)
        if all(m.id != body.model or m.state != "ready" for m in build.models):
            raise HTTPException(409, "This model isn't ready yet.")
        build.share_slug = build.share_slug or secrets.token_urlsafe(9)
        build.shared_model = body.model
        return {"slug": build.share_slug, "model": build.shared_model}


@api.delete("/builds/{build_id}/share")
def unshare(build_id: str, request: Request) -> dict:
    with session() as db:
        build = _mine(request, db, build_id)
        build.share_slug = build.shared_model = None
    return {"slug": None}


def shared(slug: str) -> dict | None:
    with session() as db:
        build = db.scalar(select(Build).where(Build.share_slug == slug))
        row = db.get(BrickModel, build.shared_model) if build else None
        if row is None or row.state != "ready":
            return None
        return {"title": build.title, "model": _model(row)}


@api.get("/shared/{slug}")
def get_shared(slug: str) -> dict:
    found = shared(slug)
    if found is None:
        raise HTTPException(404, "This link no longer works. Its owner may have stopped sharing.")
    return found


@api.get("/health")
def health() -> dict:
    """For the load balancer: is the database there, and is the queue moving?"""
    from .db import Job

    with session() as db:
        waiting, oldest = db.execute(select(func.count(), func.min(Job.created_at)).where(Job.state == "queued")).one()
    return {"ok": True, "waiting": waiting, "oldest_seconds": round((now() - oldest).total_seconds()) if oldest else 0}
