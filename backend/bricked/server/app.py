"""Puts the API, the web pages and (on a laptop) the worker together.

    uvicorn bricked.server.app:app
"""

from __future__ import annotations

import html
import logging
import threading
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .db import migrate
from .settings import settings
from .web import api, shared
from .worker import loop

PAGE_POLICY = ("default-src 'self'; img-src 'self' blob: data:; media-src 'self' blob:; style-src 'self' 'unsafe-inline'; "
               "worker-src 'self' blob:; connect-src 'self' blob: data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'")


@asynccontextmanager
async def _running(app: FastAPI):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    migrate()
    stop = threading.Event()
    if settings().inline_worker:
        threading.Thread(target=loop, args=(stop,), daemon=True, name="worker").start()
    yield
    stop.set()


app = FastAPI(title="Bricked", lifespan=_running, docs_url="/api/docs", openapi_url="/api/openapi.json", redoc_url=None)


def _same_site(request: Request) -> bool:
    """Browsers send Origin with every change request, so a request from another site gives itself away."""
    origin = request.headers.get("origin")
    if origin is None:
        return True                                     # not a browser: it has no cookies to abuse
    return origin.rstrip("/") in settings().allowed_origins or urlsplit(origin).netloc == request.headers.get("host")


@app.middleware("http")
async def _guard(request: Request, call_next):
    if request.method not in ("GET", "HEAD", "OPTIONS") and not _same_site(request):
        return JSONResponse({"detail": "This request came from another site."}, 403)
    response = await call_next(request)
    h = response.headers
    h.setdefault("X-Content-Type-Options", "nosniff")
    h.setdefault("Referrer-Policy", "same-origin")
    h.setdefault("Permissions-Policy", "camera=(self), gyroscope=(self), accelerometer=(self), microphone=(), geolocation=()")
    if request.url.path.startswith("/api/"):
        h.setdefault("Cache-Control", "no-store")
    elif not request.url.path.startswith("/api"):
        h.setdefault("Content-Security-Policy", PAGE_POLICY)
    return response


app.include_router(api)


@app.get("/api/{rest:path}", include_in_schema=False)
def _no_such_call(rest: str) -> JSONResponse:
    return JSONResponse({"detail": "There is no such address."}, 404)


def _page(title: str | None = None, text: str = "", image: str | None = None) -> HTMLResponse:
    """The single-page app, with a title and picture for link previews in chat apps."""
    index = settings().web_dir / "index.html"
    if not index.is_file():
        return HTMLResponse("<p>The web pages haven't been built yet. Run <code>npm run build</code> in <code>frontend/</code>.</p>", 503)
    page = index.read_text(encoding="utf-8")
    if title:
        tags = [("og:title", title), ("og:description", text), ("og:type", "website"), ("twitter:card", "summary_large_image")]
        tags += [("og:image", image)] if image else []
        head = "".join(f'<meta property="{k}" content="{html.escape(v, quote=True)}">' for k, v in tags)
        page = page.replace("</head>", f"<title>{html.escape(title)} · Bricked</title>{head}</head>", 1)
    return HTMLResponse(page, headers={"Cache-Control": "no-cache"})


@app.get("/m/{slug}", include_in_schema=False)
def _shared_page(slug: str, request: Request) -> HTMLResponse:
    found = shared(slug)
    if found is None:
        return _page()
    m = found["model"]
    return _page(found["title"] or "A brick model", f"{m['pieces']:,} pieces, with step-by-step instructions.",
                 str(request.base_url).rstrip("/") + f"/api/models/{m['id']}/preview.png")


class _Pages(StaticFiles):
    """Static files, falling back to the app for addresses it handles itself."""

    async def check_config(self) -> None:
        """Don't fail when the pages haven't been built: the API is still useful, and _page explains."""

    async def get_response(self, path: str, scope):
        full, stat = self.lookup_path(path)
        if stat is None or path in ("", ".", "index.html"):
            return _page()
        response = await super().get_response(path, scope)
        if path.startswith("assets/"):                  # these file names change when their contents do
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return response


app.mount("/", _Pages(directory=settings().web_dir, check_dir=False), name="pages")
