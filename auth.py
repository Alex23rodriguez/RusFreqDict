"""One password for everything that comes in from the internet.

The browser asks for it (HTTP Basic, any user name). The dashboard then runs over a
websocket, where not every browser repeats a Basic login, so a correct password also
sets a cookie, and the websocket goes by the cookie alone. Browsers don't send that
cookie from other sites' pages.

Other services on this server, such as LyricsLangLearn, read ``/api`` directly over
the Docker network. Only the public proxy adds ``X-Forwarded-For``, so an ``/api``
request without it came from inside and needs no password. The API only reads.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
from http.cookies import CookieError, SimpleCookie

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import PlainTextResponse

COOKIE = "rusfreq_login"
DAYS = 90


class PasswordMiddleware:
    """Plain ASGI, because Starlette's own helper does not cover websockets."""

    def __init__(self, app, password: str) -> None:
        self.app = app
        self.password = password.encode()
        # Changing the password makes every old cookie invalid.
        self.token = hmac.new(self.password, b"rusfreqdict login", hashlib.sha256).hexdigest()

    def _has_cookie(self, headers: Headers) -> bool:
        try:
            cookie = SimpleCookie(headers.get("cookie", "")).get(COOKIE)
        except CookieError:
            return False
        return cookie is not None and hmac.compare_digest(
            cookie.value.encode(), self.token.encode()
        )

    def _has_password(self, headers: Headers) -> bool:
        scheme, _, given = headers.get("authorization", "").partition(" ")
        if scheme.lower() != "basic":
            return False
        try:
            _, _, password = base64.b64decode(given, validate=True).partition(b":")
        except (binascii.Error, ValueError):
            return False
        return hmac.compare_digest(password, self.password)

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        headers = Headers(scope=scope)
        inside = "x-forwarded-for" not in headers
        if scope["type"] == "http" and inside and scope["path"].startswith("/api/"):
            return await self.app(scope, receive, send)
        if not self.password:
            # Closed rather than open, while the services inside keep working.
            return await self._refuse(scope, receive, send, 503, "Set APP_PASSWORD to open the dashboard.")
        if self._has_cookie(headers):
            return await self.app(scope, receive, send)
        if scope["type"] == "http" and self._has_password(headers):
            secure = "; Secure" if headers.get("x-forwarded-proto") == "https" else ""
            cookie = (
                f"{COOKIE}={self.token}; Path=/; Max-Age={DAYS * 86400}; "
                f"HttpOnly; SameSite=Lax{secure}"
            )

            async def send_with_cookie(message) -> None:
                if message["type"] == "http.response.start":
                    MutableHeaders(scope=message).append("Set-Cookie", cookie)
                await send(message)

            return await self.app(scope, receive, send_with_cookie)
        return await self._refuse(scope, receive, send, 401, "Password needed")

    async def _refuse(self, scope, receive, send, status: int, text: str) -> None:
        if scope["type"] == "websocket":
            await receive()
            return await send({"type": "websocket.close", "code": 1008})
        headers = {"WWW-Authenticate": 'Basic realm="RusFreqDict", charset="UTF-8"'} if status == 401 else {}
        await PlainTextResponse(text, status, headers)(scope, receive, send)
