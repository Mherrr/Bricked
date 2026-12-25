"""Who is asking. Everyone starts as a guest; signing up just adds an email and a password."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from datetime import timedelta

from fastapi import HTTPException, Request, Response
from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session

from .db import Build, Login, User, now
from .settings import settings

COOKIE = "bricked"
DAYS = 180
N, R, P = 2 ** 15, 8, 1                                 # scrypt cost: about 32 MB and 0.1 s a try


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    key = hashlib.scrypt(password.encode(), salt=salt, n=N, r=R, p=P, maxmem=2 ** 26)
    return f"scrypt${N}${R}${P}${salt.hex()}${key.hex()}"


def check_password(password: str, stored: str | None) -> bool:
    # Spend the same time when there is no such account, so timing doesn't reveal who has one.
    kind, n, r, p, salt, key = (stored or f"scrypt${N}${R}${P}${'00' * 16}${'00' * 64}").split("$")
    found = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=int(n), r=int(r), p=int(p), maxmem=2 ** 26)
    return hmac.compare_digest(found, bytes.fromhex(key)) and stored is not None


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def current(request: Request, db: Session) -> User | None:
    token = request.cookies.get(COOKIE)
    if not token:
        return None
    user = db.scalar(select(User).join(Login).where(Login.token_hash == _digest(token), Login.expires_at > now()))
    if user is not None and now() - user.seen_at > timedelta(hours=1):
        user.seen_at = now()
    return user


def require(request: Request, db: Session) -> User:
    user = current(request, db)
    if user is None:
        raise HTTPException(401, "Please start again: this browser has no session.")
    return user


def log_in(response: Response, db: Session, user: User) -> None:
    token = secrets.token_urlsafe(32)
    db.add(Login(token_hash=_digest(token), user_id=user.id, expires_at=now() + timedelta(days=DAYS)))
    response.set_cookie(COOKIE, token, max_age=DAYS * 86400, httponly=True, samesite="lax", secure=settings().secure_cookies, path="/")


def log_out(request: Request, response: Response, db: Session) -> None:
    db.execute(delete(Login).where(Login.token_hash == _digest(request.cookies.get(COOKIE, ""))))
    response.delete_cookie(COOKIE, path="/")


def guest(request: Request, response: Response, db: Session) -> User:
    """The current user, creating a guest on first use."""
    user = current(request, db)
    if user is None:
        user = User()
        db.add(user)
        db.flush()
        log_in(response, db, user)
    return user


def merge(db: Session, guest_: User, account: User) -> None:
    """Move a guest's models into the account they just signed in to."""
    if guest_.email is None and guest_.id != account.id:
        db.execute(update(Build).where(Build.user_id == guest_.id).values(user_id=account.id))
        db.flush()
        db.delete(guest_)
