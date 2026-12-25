"""Tables and database sessions. PostgreSQL in production, SQLite when nothing is configured."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache

from sqlalchemy import (JSON, Boolean, DateTime, Float, ForeignKey, Index, Integer, String, Text, TypeDecorator,
                        UniqueConstraint, create_engine, event)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

from .settings import settings


def now() -> datetime:
    return datetime.now(timezone.utc)


def new_id() -> str:
    return uuid.uuid4().hex


class UTC(TypeDecorator):
    """Aware UTC datetimes everywhere, including SQLite, which drops the time zone."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value, dialect):
        return None if value is None else value.astimezone(timezone.utc)

    def process_result_value(self, value, dialect):
        if value is not None and value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value


class Base(DeclarativeBase):
    pass


class User(Base):
    """A person. Guests have no email until they choose to sign up, and keep their models when they do."""

    __tablename__ = "users"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    email: Mapped[str | None] = mapped_column(String(254), unique=True)
    password: Mapped[str | None] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(UTC, default=now)
    seen_at: Mapped[datetime] = mapped_column(UTC, default=now, index=True)


class Login(Base):
    __tablename__ = "logins"
    token_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[datetime] = mapped_column(UTC, default=now)
    expires_at: Mapped[datetime] = mapped_column(UTC, index=True)


class Build(Base):
    """One object someone is turning into bricks."""

    __tablename__ = "builds"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    title: Mapped[str] = mapped_column(String(80), default="")
    source: Mapped[str] = mapped_column(String(10), default="photos")       # photos | scan
    turntable: Mapped[bool] = mapped_column(Boolean, default=True)
    state: Mapped[str] = mapped_column(String(10), default="draft")         # draft | working | ready | failed
    stage: Mapped[str] = mapped_column(String(20), default="")
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    error: Mapped[str | None] = mapped_column(Text)
    wanted: Mapped[dict] = mapped_column(JSON, default=dict)                # size and style of the first model
    report: Mapped[dict | None] = mapped_column(JSON)
    shape_key: Mapped[str | None] = mapped_column(String(200))
    share_slug: Mapped[str | None] = mapped_column(String(24), unique=True)
    shared_model: Mapped[str | None] = mapped_column(String(32))
    created_at: Mapped[datetime] = mapped_column(UTC, default=now, index=True)
    updated_at: Mapped[datetime] = mapped_column(UTC, default=now, onupdate=now)
    started_at: Mapped[datetime | None] = mapped_column(UTC)
    finished_at: Mapped[datetime | None] = mapped_column(UTC)
    photos: Mapped[list[Photo]] = relationship(cascade="all, delete-orphan", passive_deletes=True, order_by="Photo.position")
    models: Mapped[list[BrickModel]] = relationship(cascade="all, delete-orphan", passive_deletes=True, order_by="BrickModel.created_at")


class Photo(Base):
    __tablename__ = "photos"
    __table_args__ = (UniqueConstraint("build_id", "position"),)
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    build_id: Mapped[str] = mapped_column(ForeignKey("builds.id", ondelete="CASCADE"), index=True)
    position: Mapped[int] = mapped_column(Integer)
    key: Mapped[str] = mapped_column(String(200))
    mask_key: Mapped[str | None] = mapped_column(String(200))
    preview_key: Mapped[str | None] = mapped_column(String(200))
    state: Mapped[str] = mapped_column(String(10), default="waiting")       # waiting | ready | failed
    problem: Mapped[str | None] = mapped_column(Text)
    shot: Mapped[dict] = mapped_column(JSON, default=dict)                  # focal, tilt, ring... as the engine takes them
    created_at: Mapped[datetime] = mapped_column(UTC, default=now, index=True)


class BrickModel(Base):
    """One brick version of a build: a size, a style and a stand choice."""

    __tablename__ = "models"
    __table_args__ = (UniqueConstraint("build_id", "size", "style", "stand"),)
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    build_id: Mapped[str] = mapped_column(ForeignKey("builds.id", ondelete="CASCADE"), index=True)
    size: Mapped[int] = mapped_column(Integer)
    style: Mapped[str] = mapped_column(String(10))
    stand: Mapped[str] = mapped_column(String(10), default="auto")
    state: Mapped[str] = mapped_column(String(10), default="waiting")       # waiting | ready | failed
    pieces: Mapped[int | None] = mapped_column(Integer)
    key: Mapped[str | None] = mapped_column(String(200))
    booklet: Mapped[str | None] = mapped_column(String(200))                # storage key, or "waiting"
    created_at: Mapped[datetime] = mapped_column(UTC, default=now)


class Job(Base):
    __tablename__ = "jobs"
    __table_args__ = (Index("ix_jobs_next", "state", "priority", "id"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    kind: Mapped[str] = mapped_column(String(20))
    target: Mapped[str] = mapped_column(String(32), index=True)
    state: Mapped[str] = mapped_column(String(10), default="queued")        # queued | running | done | failed
    priority: Mapped[int] = mapped_column(Integer, default=5)               # lower runs first
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    locked_until: Mapped[datetime | None] = mapped_column(UTC)
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(UTC, default=now)
    finished_at: Mapped[datetime | None] = mapped_column(UTC)


class Counter(Base):
    """Rate-limit counters, one row per key and time window."""

    __tablename__ = "counters"
    key: Mapped[str] = mapped_column(String(120), primary_key=True)
    window: Mapped[int] = mapped_column(Integer, primary_key=True)
    used: Mapped[int] = mapped_column(Integer, default=0)


@lru_cache(maxsize=1)
def engine():
    url = settings().db_url
    if not url.startswith("sqlite"):
        return create_engine(url, pool_pre_ping=True, pool_size=10, max_overflow=10)
    eng = create_engine(url, connect_args={"timeout": 30, "check_same_thread": False})

    @event.listens_for(eng, "connect")
    def _pragmas(connection, _record):
        cursor = connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")       # readers don't block the writer
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    return eng


@lru_cache(maxsize=1)
def _sessions() -> sessionmaker[Session]:
    return sessionmaker(engine(), expire_on_commit=False)


@contextmanager
def session() -> Iterator[Session]:
    """A transaction: commits on success, rolls back on any error."""
    with _sessions()() as s, s.begin():
        yield s


def migrate() -> None:
    """Bring the database up to date. Safe to run from several processes at once."""
    from alembic import command
    from alembic.config import Config

    from .settings import ROOT

    config = Config()
    config.set_main_option("script_location", str(ROOT / "migrations"))
    config.attributes["engine"] = engine()
    command.upgrade(config, "head")
