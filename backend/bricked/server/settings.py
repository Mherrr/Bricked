"""Configuration from environment variables. Every one has a default that works on a laptop."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _flag(name: str, default: bool) -> bool:
    return os.environ.get(name, "1" if default else "0").strip().lower() in ("1", "true", "yes", "on")


def _list(name: str) -> list[str]:
    return [v.strip().rstrip("/") for v in os.environ.get(name, "").split(",") if v.strip()]


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("BRICKED_DATA_DIR", ROOT / "data")))
    database_url: str = field(default_factory=lambda: os.environ.get("DATABASE_URL", ""))
    web_dir: Path = field(default_factory=lambda: Path(os.environ.get("BRICKED_WEB_DIR", ROOT.parent / "frontend" / "dist")))
    # Run jobs inside the web process. Handy on a laptop; production runs `python -m bricked.server.worker`.
    inline_worker: bool = field(default_factory=lambda: _flag("BRICKED_INLINE_WORKER", True))
    # Behind HTTPS cookies must be Secure. Browsers ignore Secure cookies on plain http://.
    secure_cookies: bool = field(default_factory=lambda: _flag("BRICKED_SECURE_COOKIES", False))
    # Number of proxies in front that set X-Forwarded-For. 0 means the socket address is the client.
    trusted_proxies: int = field(default_factory=lambda: int(os.environ.get("BRICKED_TRUSTED_PROXIES", "0")))
    allowed_origins: list[str] = field(default_factory=lambda: _list("BRICKED_ALLOWED_ORIGINS"))
    photo_hours: float = field(default_factory=lambda: float(os.environ.get("BRICKED_PHOTO_HOURS", "24")))
    guest_days: float = field(default_factory=lambda: float(os.environ.get("BRICKED_GUEST_DAYS", "30")))
    builds_per_day: int = field(default_factory=lambda: int(os.environ.get("BRICKED_BUILDS_PER_DAY", "30")))
    max_photos: int = 48
    max_photo_bytes: int = 25_000_000
    max_scan_bytes: int = 80_000_000

    @property
    def db_url(self) -> str:
        if not self.database_url:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            return f"sqlite:///{self.data_dir / 'bricked.db'}"
        # Hosts hand out postgres:// URLs; SQLAlchemy wants the driver spelled out.
        for prefix in ("postgres://", "postgresql://"):
            if self.database_url.startswith(prefix):
                return "postgresql+psycopg://" + self.database_url[len(prefix):]
        return self.database_url


@lru_cache(maxsize=1)
def settings() -> Settings:
    return Settings()
