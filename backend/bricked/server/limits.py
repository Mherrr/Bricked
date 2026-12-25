"""Rate limits, counted in the database so they hold across processes."""

from __future__ import annotations

import time

from fastapi import HTTPException, Request
from sqlalchemy.dialects import postgresql, sqlite

from .db import Counter, session
from .settings import settings


def client(request: Request) -> str:
    """The caller's address. Forwarded headers count only for as many proxies as we run."""
    hops = settings().trusted_proxies
    if hops:
        chain = [p.strip() for p in request.headers.get("x-forwarded-for", "").split(",") if p.strip()]
        if len(chain) >= hops:
            return chain[-hops]
    return request.client.host if request.client else "unknown"


def hit(key: str, limit: int, seconds: int, message: str = "That's a lot of requests. Please wait a little.") -> None:
    """Count one use of ``key`` and refuse once there are more than ``limit`` per window."""
    window = int(time.time()) // seconds * seconds
    with session() as db:
        insert = (postgresql if db.bind.dialect.name == "postgresql" else sqlite).insert
        used = db.scalar(insert(Counter).values(key=key[:120], window=window, used=1).on_conflict_do_update(
            index_elements=["key", "window"], set_={"used": Counter.used + 1}).returning(Counter.used))
    if used > limit:
        raise HTTPException(429, message, headers={"Retry-After": str(max(1, window + seconds - int(time.time())))})
