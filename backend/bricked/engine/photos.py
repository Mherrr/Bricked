"""Turn an uploaded file into pixels plus everything the phone recorded about the shot."""

from __future__ import annotations

import io
import math
import struct
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageOps, UnidentifiedImageError

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:  # HEIC is optional; phones convert to JPEG in the browser
    pass

LONG_SIDE = 1280
MAX_PIXELS = 110_000_000
FULL_FRAME_DIAGONAL = 43.267     # mm, what "35 mm equivalent" is measured against
DEFAULT_EQUIVALENT = 25.0        # mm, the main camera on most phones

Image.MAX_IMAGE_PIXELS = MAX_PIXELS
Image.init()
# What phones and browsers produce. Pillow reads forty other formats, which would only be more ways in.
FORMATS = [f for f in ("JPEG", "PNG", "WEBP", "HEIF", "AVIF") if f in Image.OPEN]
Image.ID[:] = FORMATS            # the same for textures inside 3D scans, which trimesh opens

_EXIF_IFD, _MAKER_NOTE, _FOCAL_35MM = 0x8769, 0x927C, 0xA405
_SRGB = ImageCms.createProfile("sRGB")


class PhotoError(ValueError):
    """The file can't be used. The message is safe to show to the person."""


@dataclass
class Shot:
    """One photo and what is known about how it was taken. Angles are radians."""

    image: np.ndarray               # BGR uint8, upright, long side <= LONG_SIDE
    focal: float                    # pixels, at this image's size
    focal_known: bool = False
    tilt: float | None = None       # how far the lens points below the horizon
    roll: float | None = None
    heading: float | None = None    # compass-like yaw from the browser's motion sensors
    ring: int | None = None
    angle: float | None = None      # intended turn angle within the ring


def focal_pixels(equivalent_mm: float, width: int, height: int) -> float:
    """Focal length in pixels for a photo that may have been cropped from a 4:3 sensor.

    The equivalent focal length refers to the full 4:3 frame. A square or 16:9
    photo keeps one side of that frame, so the full diagonal is rebuilt from it.
    """
    short, long = sorted((width, height))
    diagonal = max(short * 5 / 3, long * 5 / 4)
    return equivalent_mm / FULL_FRAME_DIAGONAL * diagonal


def _gravity(maker_note: bytes) -> tuple[float, float, float] | None:
    """The accelerometer reading an iPhone stores with each photo (Apple tag 8)."""
    if not maker_note.startswith(b"Apple iOS\x00") or len(maker_note) < 16:
        return None
    try:
        for i in range(struct.unpack(">H", maker_note[14:16])[0]):
            tag, kind, count, offset = struct.unpack(">HHII", maker_note[16 + 12 * i:28 + 12 * i])
            if (tag, kind, count) == (8, 10, 3):
                raw = struct.unpack(">6i", maker_note[offset:offset + 24])
                g = tuple(raw[2 * k] / raw[2 * k + 1] for k in range(3))
                return g if 0.8 < math.hypot(*g) < 1.2 else None   # moving: not a level
    except (struct.error, ZeroDivisionError):
        pass
    return None


def _tilt_and_roll(g: tuple[float, float, float]) -> tuple[float, float]:
    x, y, z = g
    tilt = math.asin(max(-1.0, min(1.0, -z / math.hypot(x, y, z))))
    # Rotating a photo by quarter turns is normal, so only the remainder matters.
    roll = math.atan2(-x, -y)
    return tilt, (roll + math.pi / 4) % (math.pi / 2) - math.pi / 4


def read_exif(exif: Image.Exif) -> dict:
    """The useful facts from a photo's metadata; missing ones are left out."""
    found: dict = {}
    try:
        details = exif.get_ifd(_EXIF_IFD)
        mm = float(details.get(_FOCAL_35MM) or 0)
        if 8 <= mm <= 400:
            found["equivalent_mm"] = mm
        g = _gravity(bytes(details.get(_MAKER_NOTE) or b""))
        if g:
            tilt, roll = _tilt_and_roll(g)
            if abs(tilt) < math.radians(75):    # looking straight down, roll is meaningless
                found["tilt"], found["roll"] = tilt, roll
    except (KeyError, TypeError, ValueError, SyntaxError):
        pass
    return found


def load_shot(data: bytes, exif: bytes | None = None, **known) -> Shot:
    """Decode one photo. ``exif`` is metadata a browser saved before shrinking the file."""
    try:
        with Image.open(io.BytesIO(data), formats=FORMATS) as im:
            if im.width * im.height > MAX_PIXELS:
                raise Image.DecompressionBombError
            meta = im.getexif()
            if exif:
                meta = Image.Exif()
                meta.load(exif)
            facts = read_exif(meta)
            profile = im.info.get("icc_profile")
            im.thumbnail((LONG_SIDE, LONG_SIDE), Image.Resampling.LANCZOS)
            im = ImageOps.exif_transpose(im)
            if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
                im = im.convert("RGBA")
                back = Image.new("RGBA", im.size, (255, 255, 255, 255))
                im = Image.alpha_composite(back, im)
            im = im.convert("RGB")
            if profile:                          # iPhones save Display P3, not sRGB
                try:
                    im = ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(profile)), _SRGB)
                except (ImageCms.PyCMSError, OSError):
                    pass
            rgb = np.asarray(im)
    except Image.DecompressionBombError as e:
        raise PhotoError("This photo is too large. Use one under 100 megapixels.") from e
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as e:
        raise PhotoError("This file isn't a photo we can read. Use a JPEG, PNG or HEIC.") from e
    h, w = rgb.shape[:2]
    if min(h, w) < 240:
        raise PhotoError("This photo is too small. Use one at least 240 pixels on each side.")
    mm = facts.pop("equivalent_mm", None)
    facts.update({k: v for k, v in known.items() if v is not None})
    return Shot(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), focal_pixels(mm or DEFAULT_EQUIVALENT, w, h), mm is not None, **facts)


def sharpness(image: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Detail score at a fixed size, so it means the same for every camera."""
    s = 640 / max(image.shape[:2])
    grey = cv2.cvtColor(cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    detail = cv2.Laplacian(grey, cv2.CV_32F)
    if mask is not None:
        m = cv2.resize(mask, grey.shape[::-1], interpolation=cv2.INTER_AREA) >= 128
        m = cv2.dilate(m.astype(np.uint8), np.ones((9, 9))) > 0
        return float(detail[m].var()) if m.any() else 0.0
    return float(detail.var())
