from __future__ import annotations

from urllib.parse import urlsplit

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _is_loopback_authority(authority: str | None) -> bool:
    if not authority:
        return False
    candidate = authority.strip()
    if not candidate:
        return False
    parsed = urlsplit(candidate if "://" in candidate else f"//{candidate}")
    try:
        host = parsed.hostname
    except ValueError:
        return False
    return host is not None and host.lower() in _LOOPBACK_HOSTS


class LoopbackWriteMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        if request.method in {"POST", "PUT", "DELETE"}:
            host = request.headers.get("host")
            origin = request.headers.get("origin")
            if not _is_loopback_authority(host) or (origin is not None and not _is_loopback_authority(origin)):
                return JSONResponse({"detail": "State-changing requests must originate from loopback"}, status_code=403)
        return await call_next(request)


__all__ = ["LoopbackWriteMiddleware"]