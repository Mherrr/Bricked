"""Use a running server like a person would: send photos, wait, and download the results.

    python tools/smoke_test.py http://localhost:8000 TestImageSet

Only the standard library, so it runs anywhere.
"""

import http.cookiejar
import json
import re
import sys
import time
import urllib.request
import uuid
from pathlib import Path

base, folder = sys.argv[1].rstrip("/"), Path(sys.argv[2])
browser = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))


def call(method: str, path: str, body=None, files: dict | None = None) -> bytes:
    headers, data = {}, None
    if files:
        mark = uuid.uuid4().hex
        parts = [f'--{mark}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in (body or {}).items()]
        parts += [f'--{mark}\r\nContent-Disposition: form-data; name="{k}"; filename="{k}"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode()
                  + v + b"\r\n" for k, v in files.items()]
        data, headers["Content-Type"] = b"".join(parts) + f"--{mark}--\r\n".encode(), f"multipart/form-data; boundary={mark}"
    elif body is not None:
        data, headers["Content-Type"] = json.dumps(body).encode(), "application/json"
    return browser.open(urllib.request.Request(base + path, data, headers, method=method), timeout=120).read()


def wait(path: str, done, limit: float = 600) -> dict:
    until = time.time() + limit
    while time.time() < until:
        found = json.loads(call("GET", path))
        if done(found):
            return found
        time.sleep(1)
    raise SystemExit(f"gave up waiting for {path}")


start = time.time()
photos = sorted((p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".heic")),
                key=lambda p: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name)])
build = json.loads(call("POST", "/api/builds", {"title": "Smoke test"}))["id"]
for i, p in enumerate(photos):
    call("POST", f"/api/builds/{build}/photos", {"facts": json.dumps({"position": i})}, {"file": p.read_bytes()})
print(f"sent {len(photos)} photos in {time.time() - start:.0f} s")
call("POST", f"/api/builds/{build}/start", {"size": 20, "style": "plates"})
result = wait(f"/api/builds/{build}", lambda b: b["state"] in ("ready", "failed"))
if result["state"] == "failed":
    raise SystemExit(f"failed: {result['error']}")
model = result["models"][0]
print(f"{model['pieces']} pieces from {result['report']['used']} photos after {time.time() - start:.0f} s")
assert result["report"]["used"] == len(photos) and not result["report"]["rough"], result["report"]
assert b"<ITEM>" in call("GET", f"/api/models/{model['id']}/bricklink.xml")
call("POST", f"/api/models/{model['id']}/booklet")
wait(f"/api/models/{model['id']}/state", lambda m: m["booklet"] == "ready")
assert call("GET", f"/api/models/{model['id']}/instructions.pdf").startswith(b"%PDF")
assert b'<div id="root">' in call("GET", "/")
call("DELETE", f"/api/builds/{build}")
print(f"all good in {time.time() - start:.0f} s")
