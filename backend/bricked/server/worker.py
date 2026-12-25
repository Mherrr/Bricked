"""Takes jobs from the queue, one at a time, and tidies up old files between them.

    python -m bricked.server.worker
"""

from __future__ import annotations

import logging
import signal
import threading
import time
from datetime import timedelta

from sqlalchemy import delete, select

from . import queue, storage, tasks
from .db import Build, Counter, Job, Login, Photo, User, migrate, now, session
from .settings import settings

log = logging.getLogger("bricked.worker")
IDLE_SECONDS = 0.4
TIDY_SECONDS = 600


def _keep_lease(job_id: int, done: threading.Event) -> None:
    while not done.wait(queue.LEASE.total_seconds() / 3):
        with session() as db:
            queue.renew(db, job_id)


def work_once() -> bool:
    """Run the next job, if there is one."""
    with session() as db:
        job = queue.take(db)
        if job is None:
            return False
        job_id, kind, target, attempts = job.id, job.kind, job.target, job.attempts
    if attempts > queue.MAX_ATTEMPTS:                   # it has taken a worker down with it before
        tasks.give_up(kind, target, tasks.SORRY)
        with session() as db:
            queue.finish(db, job_id, "gave up after repeated crashes")
        return True
    done = threading.Event()
    threading.Thread(target=_keep_lease, args=(job_id, done), daemon=True).start()
    start = time.monotonic()
    try:
        error = tasks.run(kind, target)
    finally:
        done.set()
    with session() as db:
        queue.finish(db, job_id, error)
    log.info("%s %s in %.1fs%s", kind, target, time.monotonic() - start, f" ({error})" if error else "")
    return True


def tidy() -> None:
    """Delete photos after a day, idle guests after a month, and stale rows."""
    s, t = settings(), now()
    with session() as db:
        old = db.scalars(select(Photo).join(Build).where(
            Photo.created_at < t - timedelta(hours=s.photo_hours), Build.state != "working")).all()
        keys = [k for p in old for k in (p.key, p.mask_key, p.preview_key)]
        for p in old:
            db.delete(p)
        guests = db.scalars(select(User).where(User.email.is_(None), User.seen_at < t - timedelta(days=s.guest_days))).all()
        folders = [f"builds/{b}" for b in db.scalars(select(Build.id).where(Build.user_id.in_([g.id for g in guests])))]
        for g in guests:
            db.delete(g)
        db.execute(delete(Login).where(Login.expires_at < t))
        db.execute(delete(Job).where(Job.finished_at < t - timedelta(days=7)))
        db.execute(delete(Counter).where(Counter.window < int(t.timestamp()) - 3 * 86400))
    # Files go after the rows are gone for good, so nothing ever points at a missing file.
    storage.delete(*keys)
    for folder in folders:
        storage.delete_folder(folder)


def _get_ready() -> None:
    """Load the model and compile the numeric code now, so the first person doesn't wait for it."""
    from ..engine.sample import warm_up

    start = time.monotonic()
    try:
        warm_up()
        log.info("ready in %.0f s", time.monotonic() - start)
    except Exception:  # noqa: BLE001 - a job will show the same problem to someone who can act on it
        log.exception("could not warm up")


def loop(stop: threading.Event) -> None:
    _get_ready()
    next_tidy = 0.0
    while not stop.is_set():
        try:
            if time.monotonic() >= next_tidy:
                next_tidy = time.monotonic() + TIDY_SECONDS
                tidy()
            if not work_once():
                stop.wait(IDLE_SECONDS)
        except Exception:  # noqa: BLE001 - a database hiccup shouldn't end the worker
            log.exception("worker error; trying again shortly")
            stop.wait(3)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    migrate()
    stop = threading.Event()
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: stop.set())
    loop(stop)


if __name__ == "__main__":
    main()
