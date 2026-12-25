"""A small job queue in the database, so there is no broker to run.

A worker takes a job by setting a lease on it. If the worker dies, the lease
runs out and another worker picks the job up; after a few tries it is failed.
"""

from __future__ import annotations

from datetime import timedelta

from sqlalchemy import or_, select, update
from sqlalchemy.orm import Session

from .db import Job, now

LEASE = timedelta(seconds=90)
MAX_ATTEMPTS = 3


def add(db: Session, kind: str, target: str, priority: int = 5) -> None:
    """Queue a job unless the same one is already waiting."""
    waiting = db.scalar(select(Job.id).where(Job.kind == kind, Job.target == target, Job.state == "queued"))
    if waiting is None:
        db.add(Job(kind=kind, target=target, priority=priority))


def take(db: Session, kinds: tuple[str, ...] | None = None) -> Job | None:
    """Claim the next job, or one whose worker stopped renewing its lease."""
    free = or_(Job.state == "queued", (Job.state == "running") & (Job.locked_until < now()))
    pick = select(Job.id).where(free).order_by(Job.priority, Job.id).limit(1).with_for_update(skip_locked=True)
    if kinds:
        pick = pick.where(Job.kind.in_(kinds))
    return db.scalar(
        update(Job).where(Job.id == pick.scalar_subquery(), free)
        .values(state="running", attempts=Job.attempts + 1, locked_until=now() + LEASE)
        .returning(Job).execution_options(synchronize_session=False))


def renew(db: Session, job_id: int) -> None:
    db.execute(update(Job).where(Job.id == job_id, Job.state == "running").values(locked_until=now() + LEASE))


def finish(db: Session, job_id: int, error: str | None = None) -> None:
    db.execute(update(Job).where(Job.id == job_id).values(
        state="failed" if error else "done", error=error, finished_at=now(), locked_until=None))


def ahead(db: Session, kind: str, target: str) -> int:
    """How many jobs will run before this one."""
    mine = db.scalar(select(Job).where(Job.kind == kind, Job.target == target, Job.state == "queued"))
    if mine is None:
        return 0
    earlier = or_(Job.priority < mine.priority, (Job.priority == mine.priority) & (Job.id < mine.id))
    return len(db.scalars(select(Job.id).where(Job.state.in_(("queued", "running")), earlier)).all())
