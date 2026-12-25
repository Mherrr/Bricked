import io
import json
import os

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from bricked.engine.cutout import assess
from bricked.engine.sample import cameras, photograph, teapot
from bricked.server import db, settings, tasks, worker

BACKDROP = np.array([120, 140, 120])


@pytest.fixture(autouse=True)
def fresh(tmp_path, monkeypatch):
    """Every test gets its own folder and an empty database (PostgreSQL if TEST_DATABASE_URL is set)."""
    monkeypatch.setenv("BRICKED_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("BRICKED_INLINE_WORKER", "0")
    monkeypatch.setenv("DATABASE_URL", os.environ.get("TEST_DATABASE_URL", ""))
    for cached in (settings.settings, db.engine, db._sessions):
        cached.cache_clear()
    if os.environ.get("TEST_DATABASE_URL"):
        with db.engine().begin() as c:
            c.exec_driver_sql("DROP SCHEMA public CASCADE")
            c.exec_driver_sql("CREATE SCHEMA public")
    # The real cut-out model is 170 MB; made-up photos have a flat backdrop, which is easy to remove.
    monkeypatch.setattr(tasks, "cut_out", lambda im: assess(
        cv2.morphologyEx(((np.abs(im.astype(int) - BACKDROP).max(2) > 24) * 255).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3)))))
    monkeypatch.setattr(tasks.pipeline, "BLURRED", 0.0)
    yield
    db.engine().dispose()


@pytest.fixture
def app():
    from bricked.server.app import app
    with TestClient(app) as c:                      # runs start-up, which creates the tables
        yield c.app


@pytest.fixture
def client(app):
    return TestClient(app)


@pytest.fixture
def other(app):
    """Somebody else, in another browser."""
    return TestClient(app)


@pytest.fixture(scope="session")
def photos():
    shots, _ = photograph(teapot(), cameras(seed=11))
    return [(cv2.imencode(".jpg", s.image, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes(), s.tilt) for s in shots]


def drain(limit: int = 200) -> int:
    n = 0
    while worker.work_once():
        n += 1
        assert n < limit
    return n


def send(client, build, position, data, **facts):
    return client.post(f"/api/builds/{build}/photos", files={"file": ("p.jpg", io.BytesIO(data), "image/jpeg")},
                       data={"facts": json.dumps({"position": position, **facts})})


def finished(client, photos, **wish) -> dict:
    """A build taken all the way to its first model."""
    build = client.post("/api/builds", json={"title": "Tea pot"}).json()["id"]
    for i, (data, tilt) in enumerate(photos):
        assert send(client, build, i, data, ring=i // 8, tilt=tilt, roll=0).status_code == 201
    assert client.post(f"/api/builds/{build}/start", json={"size": 14, **wish}).status_code == 202
    drain()
    out = client.get(f"/api/builds/{build}").json()
    assert out["state"] == "ready", out["error"]
    return out
