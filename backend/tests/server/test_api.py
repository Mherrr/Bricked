import io
from datetime import timedelta

import pytest
import trimesh
from PIL import Image
from sqlalchemy import select, update

from bricked.server import queue, settings, storage, tasks, worker
from bricked.server.db import Build, Job, Photo, User, now, session

from .conftest import drain, finished, send


def test_photos_to_a_finished_model(client, photos):
    build = client.post("/api/builds", json={"title": "Tea pot"}).json()["id"]
    for i, (data, tilt) in enumerate(photos):
        assert send(client, build, i, data, ring=i // 8, tilt=tilt).json()["state"] == "waiting"
    assert drain() == 16                                # each photo is cut out as it arrives
    before = client.get(f"/api/builds/{build}").json()
    assert {p["state"] for p in before["photos"]} == {"ready"} and not any(p["problem"] for p in before["photos"])
    assert client.get(before["photos"][0]["preview"]).headers["content-type"] == "image/jpeg"

    assert client.post(f"/api/builds/{build}/start", json={"size": 14}).json()["state"] == "working"
    drain()
    done = client.get(f"/api/builds/{build}").json()
    assert done["state"] == "ready" and done["report"]["used"] == 16 and not done["report"]["rough"]
    model = done["models"][0]
    assert (model["size"], model["style"], model["state"]) == (14, "bricks", "ready") and model["pieces"] > 40

    at = f"/api/models/{model['id']}"
    assert len(client.get(f"{at}/model.json").json()["bricks"]) == 10 * model["pieces"]
    assert sum(r["quantity"] for r in client.get(f"{at}/parts.json").json()) == model["pieces"]
    assert client.get(f"{at}/preview.png").content.startswith(b"\x89PNG")
    ldr = client.get(f"{at}/model.ldr")
    assert ldr.text.startswith("0 Tea pot") and "tea-pot.ldr" in ldr.headers["content-disposition"]
    for name in ("bricklink.xml", "rebrickable.csv", "parts.csv"):
        assert client.get(f"{at}/{name}").status_code == 200
    assert client.get(f"{at}/secret.txt").status_code == 404

    assert client.get(f"{at}/instructions.pdf").status_code == 409
    assert client.post(f"{at}/booklet").json()["booklet"] == "waiting"
    drain()
    assert client.get(f"{at}/instructions.pdf").content.startswith(b"%PDF")
    client.patch(f"/api/builds/{build}", json={"title": "Kettle"})     # the cover has the old name on it
    assert client.get(f"{at}/state").json()["booklet"] == "none"


def test_other_sizes_reuse_the_shape(client, photos):
    build = finished(client, photos)
    url = f"/api/builds/{build['id']}/models"
    first = client.post(url, json={"size": 18, "style": "plates"}).json()
    assert first["state"] == "waiting" and client.post(url, json={"size": 18, "style": "plates"}).json()["id"] == first["id"]
    assert drain() == 1
    assert client.get(f"/api/models/{first['id']}/state").json()["pieces"] > build["models"][0]["pieces"]
    assert client.post(url, json={"size": 500}).status_code == 422


def test_nobody_else_can_see_or_change_a_build(client, other, photos):
    build = finished(client, photos)
    model, photo = build["models"][0]["id"], build["photos"][0]["id"]
    other.post("/api/builds", json={})                  # gives the other browser a session of its own
    for method, url in [("get", f"/api/builds/{build['id']}"), ("delete", f"/api/builds/{build['id']}"), ("get", f"/api/photos/{photo}/preview"),
                        ("get", f"/api/models/{model}/model.json"), ("post", f"/api/models/{model}/booklet"),
                        ("delete", f"/api/builds/{build['id']}/photos/{photo}")]:
        assert getattr(other, method)(url).status_code == 404, url
    assert other.get("/api/builds").json() == []


def test_sharing_opens_one_model_and_can_be_undone(client, other, photos):
    build = finished(client, photos)
    model = build["models"][0]["id"]
    slug = client.post(f"/api/builds/{build['id']}/share", json={"model": model}).json()["slug"]
    seen = other.get(f"/api/shared/{slug}").json()
    assert seen["title"] == "Tea pot" and seen["model"]["id"] == model and "photos" not in seen
    assert other.get(f"/api/models/{model}/model.json").status_code == 200
    assert other.get(f"/api/photos/{build['photos'][0]['id']}/preview").status_code in (401, 404)
    client.delete(f"/api/builds/{build['id']}/share")
    assert other.get(f"/api/shared/{slug}").status_code == 404
    assert other.get(f"/api/models/{model}/model.json").status_code == 404


def test_a_retake_replaces_the_photo(client, photos):
    build = client.post("/api/builds", json={}).json()["id"]
    first = send(client, build, 0, photos[0][0]).json()["id"]
    second = send(client, build, 0, photos[1][0]).json()["id"]
    assert first != second and [p["id"] for p in client.get(f"/api/builds/{build}").json()["photos"]] == [second]
    assert not storage.exists(f"builds/{build}/photos/{first}.jpg")
    drain()                                             # the first photo's job finds nothing to do
    assert client.get(f"/api/builds/{build}").json()["photos"][0]["state"] == "ready"


def test_photos_lose_their_location(client):
    exif = Image.Exif()
    exif[0x0110] = "SecretPhone"
    exif.get_ifd(0x8825).update({1: "N", 2: (33.0, 39.0, 0.0)})
    out = io.BytesIO()
    Image.effect_noise((640, 480), 60).convert("RGB").save(out, "JPEG", exif=exif)
    assert b"SecretPhone" in out.getvalue()
    build = client.post("/api/builds", json={}).json()["id"]
    photo = send(client, build, 0, out.getvalue()).json()["id"]
    kept = storage.get(f"builds/{build}/photos/{photo}.jpg")
    assert b"SecretPhone" not in kept and not Image.open(io.BytesIO(kept)).getexif()


def test_bad_uploads_get_a_clear_answer(client, photos):
    build = client.post("/api/builds", json={}).json()["id"]
    assert "photo we can read" in send(client, build, 0, b"hello").json()["detail"]
    assert send(client, build, -1, photos[0][0]).status_code == 422
    assert send(client, build, 0, photos[0][0], tilt=99).status_code == 422
    assert client.post(f"/api/builds/{build}/start", json={}).status_code == 409        # no photos yet
    assert client.post(f"/api/builds/{build}/scan", files={"file": ("a.exe", b"MZ")}).status_code == 415
    object.__setattr__(settings.settings(), "max_photo_bytes", 1000)
    assert send(client, build, 0, photos[0][0]).status_code == 413


def test_photos_that_do_not_fit_together_explain_why(client, photos):
    build = client.post("/api/builds", json={}).json()["id"]
    order = [0, 5, 2, 7, 4, 1, 6, 3, 12, 9, 14, 11, 8, 15, 10, 13]
    for i, k in enumerate(order):
        send(client, build, i, photos[k][0], ring=i // 8)
    client.post(f"/api/builds/{build}/start", json={})
    drain()
    out = client.get(f"/api/builds/{build}").json()
    assert out["state"] == "failed" and "in order" in out["error"]
    assert client.post(f"/api/builds/{build}/start", json={}).status_code == 202       # and can be tried again


def test_a_3d_file_works_instead_of_photos(client):
    box = trimesh.creation.box((3, 1, 2))
    box.visual.vertex_colors = [[200, 30, 20, 255]] * len(box.vertices)
    build = client.post("/api/builds", json={}).json()["id"]
    out = client.post(f"/api/builds/{build}/scan", files={"file": ("my_red-box.glb", box.export(file_type="glb"))}).json()
    assert out["source"] == "scan" and out["title"] == "my red box"
    client.post(f"/api/builds/{build}/start", json={"size": 12})
    drain()
    done = client.get(f"/api/builds/{build}").json()
    assert done["state"] == "ready" and done["models"][0]["pieces"] > 10


def test_signing_up_keeps_guest_models_and_works_elsewhere(client, other, photos):
    build = finished(client, photos)["id"]
    login = {"email": "Ada@Example.com ", "password": "correct horse"}
    assert client.get("/api/me").json() == {"signed_in": False, "email": None}
    assert client.post("/api/signup", json=login).json() == {"signed_in": True, "email": "ada@example.com"}
    assert client.post("/api/signup", json={**login, "password": "something else"}).status_code == 409
    assert other.post("/api/login", json={**login, "password": "wrong password"}).status_code == 401
    assert other.post("/api/login", json={"email": "no@one.com", "password": "correct horse"}).status_code == 401
    mine = other.post("/api/builds", json={"title": "Made before signing in"}).json()["id"]
    send(other, mine, 0, photos[0][0])
    assert other.post("/api/login", json=login).json()["signed_in"]
    assert {b["id"] for b in other.get("/api/builds").json()} == {build, mine}
    other.post("/api/logout")
    assert other.get("/api/builds").json() == []
    client.delete("/api/me")
    assert client.get("/api/builds").json() == [] and not storage.path(f"builds/{build}").exists()
    assert other.post("/api/login", json=login).status_code == 401


def test_cookies_and_passwords_are_kept_safe(client):
    r = client.post("/api/signup", json={"email": "a@b.co", "password": "correct horse"})
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie
    with session() as db:
        user = db.scalar(select(User))
        assert "correct" not in user.password and user.password.startswith("scrypt$")
    assert client.post("/api/signup", json={"email": "c@d.co", "password": "short"}).status_code == 422


def test_other_sites_cannot_act_for_you(client):
    assert client.post("/api/builds", json={}, headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.post("/api/builds", json={}, headers={"Origin": "http://testserver"}).status_code == 201


def test_limits(client, monkeypatch):
    for _ in range(10):
        client.post("/api/login", json={"email": "x@y.co", "password": "wrong password"})
    r = client.post("/api/login", json={"email": "x@y.co", "password": "wrong password"})
    assert r.status_code == 429 and int(r.headers["retry-after"]) > 0
    # The address a client claims for itself is ignored unless we run a proxy that sets it.
    monkeypatch.setattr("bricked.server.web.settings", lambda: type("S", (), {"builds_per_day": 1})())
    codes = [client.post("/api/builds", json={}, headers={"X-Forwarded-For": f"1.2.3.{i}"}).status_code for i in range(4)]
    assert codes == [201, 201, 201, 429]


def test_a_job_goes_to_one_worker_and_survives_a_crash(client, monkeypatch):
    with session() as db:
        queue.add(db, "cutout", "a")
        queue.add(db, "cutout", "a")                    # already waiting
        queue.add(db, "shape", "b", priority=1)
    with session() as db:
        first, second, third = (queue.take(db) for _ in range(3))
        assert (first.target, second.target, third) == ("b", "a", None)
    with session() as db:                               # the worker holding "b" dies
        db.execute(update(Job).where(Job.target == "b").values(locked_until=now() - timedelta(seconds=1)))
    with session() as db:
        again = queue.take(db)
        assert again.target == "b" and again.attempts == 2
        db.execute(update(Job).where(Job.target == "b").values(locked_until=now() - timedelta(seconds=1), attempts=3))
    ran = []
    monkeypatch.setattr(tasks, "run", lambda *a: ran.append(a))
    assert worker.work_once() and not ran               # it keeps killing workers, so it is not tried again
    with session() as db:
        assert db.scalar(select(Job.state).where(Job.target == "b")) == "failed"


def test_a_broken_job_says_sorry_and_the_worker_carries_on(client, photos, monkeypatch):
    build = client.post("/api/builds", json={}).json()["id"]
    send(client, build, 0, photos[0][0])
    monkeypatch.setitem(tasks.HANDLERS, "cutout", lambda _: 1 / 0)
    assert drain() == 1
    photo = client.get(f"/api/builds/{build}").json()["photos"][0]
    assert photo["state"] == "failed" and photo["problem"] == tasks.SORRY and "zero" not in photo["problem"]


def test_old_photos_and_idle_guests_are_deleted(client, photos):
    build = finished(client, photos)
    files = storage.path(f"builds/{build['id']}/photos")
    worker.tidy()
    assert len(list(files.iterdir())) == 48             # photo, mask and preview for sixteen shots
    with session() as db:
        db.execute(update(Photo).values(created_at=now() - timedelta(hours=25)))
    worker.tidy()
    assert list(files.iterdir()) == []
    after = client.get(f"/api/builds/{build['id']}").json()
    assert after["photos"] == [] and after["models"][0]["state"] == "ready"     # the model stays
    with session() as db:
        db.execute(update(User).values(seen_at=now() - timedelta(days=31)))
    worker.tidy()
    with session() as db:
        assert db.scalar(select(Build)) is None and not storage.path(f"builds/{build['id']}").exists()


@pytest.mark.parametrize("key", ["../outside", "/etc/passwd", "", "builds/../../x"])
def test_storage_keys_cannot_escape(key):
    with pytest.raises(ValueError):
        storage.path(key)


def test_pages(app, client, tmp_path, monkeypatch, photos):
    web = tmp_path / "web"
    (web / "assets").mkdir(parents=True)
    (web / "index.html").write_text("<html><head></head><body>app</body></html>")
    (web / "assets" / "x.js").write_text("1")
    import bricked.server.app as module
    monkeypatch.setattr(module, "settings", lambda: type("S", (), {"web_dir": web, "allowed_origins": []})())
    build = finished(client, photos)
    client.patch(f"/api/builds/{build['id']}", json={"title": '<script>"x"'})
    slug = client.post(f"/api/builds/{build['id']}/share", json={"model": build["models"][0]["id"]}).json()["slug"]
    page = client.get(f"/m/{slug}").text
    assert "og:image" in page and "<script>" not in page
    assert "og:image" not in client.get("/m/nothing").text
    assert client.get("/api/nothing").status_code == 404
    assert client.get("/health").status_code in (200, 503)


def test_many_workers_never_share_a_job(client):
    import threading

    with session() as db:
        for i in range(40):
            queue.add(db, "cutout", f"job{i}")
    taken: list[str] = []

    def grab():
        while True:
            with session() as db:
                job = queue.take(db)
                if job is None:
                    return
                taken.append(job.target)

    threads = [threading.Thread(target=grab) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(taken) == sorted(f"job{i}" for i in range(40))
