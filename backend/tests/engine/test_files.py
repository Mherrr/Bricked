import io
import struct

import numpy as np
import pytest
import trimesh
from PIL import Image

from bricked.engine.photos import LONG_SIDE, PhotoError, _gravity, _tilt_and_roll, focal_pixels, load_shot, sharpness
from bricked.engine.pipeline import build
from bricked.engine.scan import ScanError, read_scan


def picture(w=800, h=600, **save) -> bytes:
    im = Image.new("RGB", (w, h), (60, 120, 200))
    im.paste((255, 0, 0), (0, 0, w // 4, h // 4))           # red top-left corner
    out = io.BytesIO()
    im.save(out, "JPEG", **save)
    return out.getvalue()


def test_rotated_phone_photos_come_out_upright():
    exif = Image.Exif()
    exif[274] = 6                                           # "turn 90 degrees clockwise to view"
    shot = load_shot(picture(exif=exif))
    assert shot.image.shape == (800, 600, 3)
    assert shot.image[20, -20].argmax() == 2                # the red corner is now top right (BGR)


def test_large_photos_are_reduced():
    shot = load_shot(picture(4000, 3000))
    assert max(shot.image.shape) == LONG_SIDE and not shot.focal_known


def test_focal_length_survives_cropping():
    full = focal_pixels(24, 4032, 3024)
    assert focal_pixels(24, 3024, 3024) == pytest.approx(full)      # square crop
    assert focal_pixels(24, 4032, 2268) == pytest.approx(full)      # 16:9 crop
    assert focal_pixels(24, 3024, 4032) == pytest.approx(full)      # portrait


def test_apple_level_is_read():
    """Rebuild the few bytes of Apple's private note that hold the accelerometer reading."""
    def note(x, y, z):
        body = b"".join(struct.pack(">ii", int(v * 10000), 10000) for v in (x, y, z))
        head = b"Apple iOS\x00\x00\x01MM" + struct.pack(">H", 1)
        return head + struct.pack(">HHII", 8, 10, 3, len(head) + 12) + body

    tilt, roll = _tilt_and_roll(_gravity(note(0.0, -np.cos(0.5), -np.sin(0.5))))
    assert tilt == pytest.approx(0.5, abs=1e-3) and roll == pytest.approx(0, abs=1e-3)
    sideways, _ = _tilt_and_roll(_gravity(note(-np.cos(0.3), 0.0, -np.sin(0.3))))
    assert sideways == pytest.approx(0.3, abs=1e-3)
    assert _gravity(note(0, -2.0, 0)) is None                       # shaken, not level
    assert _gravity(b"Apple iOS\x00\x00\x01MM\xff\xff") is None and _gravity(b"") is None


@pytest.mark.parametrize("data", [b"", b"not a photo", picture()[:200], b"\xff\xd8" + b"\x00" * 500])
def test_broken_files_are_refused_politely(data):
    with pytest.raises(PhotoError):
        load_shot(data)


def test_tiny_photos_are_refused():
    with pytest.raises(PhotoError, match="too small"):
        load_shot(picture(200, 150))


def test_transparent_and_grey_images_load():
    out = io.BytesIO()
    Image.new("LA", (300, 300), (0, 0)).save(out, "PNG")
    assert (load_shot(out.getvalue()).image == 255).all()


def test_blur_lowers_sharpness():
    noise = np.random.default_rng(0).integers(0, 255, (600, 600, 3), np.uint8)
    import cv2
    assert sharpness(cv2.GaussianBlur(noise, (0, 0), 4)) < 0.1 * sharpness(noise)


def exported(mesh, kind="glb") -> bytes:
    data = mesh.export(file_type=kind)
    return data if isinstance(data, bytes) else data.encode()


def test_scan_keeps_proportions_and_colour():
    box = trimesh.creation.box((4, 1, 2))
    box.visual.vertex_colors = np.tile([20, 90, 200, 255], (len(box.vertices), 1))
    shape = read_scan(exported(box), "glb")
    x, y, z = shape.solid.shape
    assert sorted((round(x / y), round(z / y))) == [2, 4]
    assert shape.solid.mean() > 0.97                                # filled, not a shell
    assert np.abs(shape.colour[shape.surface()].mean(0) - [20, 90, 200]).max() < 6
    model = build(shape, 16, "bricks")
    assert model.notes["separate_parts"] == 1 and len({int(c) for c in model.bricks[:, 6]}) == 1


def test_scan_with_holes_is_still_solid():
    ball = trimesh.creation.icosphere(4)
    open_ball = trimesh.Trimesh(ball.vertices, ball.faces[ball.triangles_center[:, 1] > -0.8], process=False)
    whole, holed = read_scan(exported(ball, "ply"), "ply"), read_scan(exported(open_ball, "ply"), "ply")
    assert holed.solid.mean() > 0.85 * whole.solid.mean()


def test_stl_is_z_up():
    tower = trimesh.creation.box((1, 1, 5))
    assert np.argmax(read_scan(exported(tower, "stl"), "stl").solid.shape) == 1
    assert np.argmax(read_scan(exported(tower, "stl"), "stl", up="y").solid.shape) != 1


@pytest.mark.parametrize("data, kind", [(b"junk", "glb"), (b"PK\x03\x04junk", "zip"), (b"", "ply"), (b"solid x\nendsolid x", "stl"), (b"x", "exe")])
def test_bad_3d_files_are_refused_politely(data, kind):
    with pytest.raises(ScanError):
        read_scan(data, kind)


def test_iphone_originals_keep_their_metadata():
    """HEIC files go to the server as they are, because browsers can't read their lens and tilt."""
    pillow_heif = pytest.importorskip("pillow_heif")
    exif = Image.Exif()
    exif[274] = 6
    exif.get_ifd(0x8769)[0xA405] = 24                       # 24 mm equivalent
    im = Image.new("RGB", (800, 600), (60, 120, 200))
    im.paste((255, 0, 0), (0, 0, 200, 150))
    out = io.BytesIO()
    pillow_heif.from_pillow(im).save(out, exif=exif.tobytes())
    shot = load_shot(out.getvalue())
    assert shot.focal_known and shot.focal == pytest.approx(focal_pixels(24, 800, 600))
    assert shot.image.shape == (800, 600, 3) and shot.image[20, -20].argmax() == 2      # upright, red corner top right


@pytest.mark.parametrize("kind", ["TIFF", "GIF", "BMP", "EPS"])
def test_only_photo_formats_are_opened(kind):
    out = io.BytesIO()
    Image.new("RGB", (400, 300), (200, 40, 30)).save(out, kind)
    with pytest.raises(PhotoError, match="JPEG, PNG or HEIC"):
        load_shot(out.getvalue())


def test_enormous_photos_are_refused_before_they_are_decoded():
    out = io.BytesIO()
    Image.new("1", (12_000, 10_000)).save(out, "PNG")       # 120 megapixels in a few kilobytes
    assert len(out.getvalue()) < 100_000
    with pytest.raises(PhotoError, match="too large"):
        load_shot(out.getvalue())
