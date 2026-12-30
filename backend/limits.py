"""Request limits: size, enforced on the bytes received, and rate per client."""

import threading
import time
from collections import deque
from collections.abc import Callable

from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from backend.errors import error_response

MESSAGE = "The request is too large."


class RequestSizeLimitMiddleware:
    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        # Reject early when the client admits the body is too large.
        declared = dict(scope["headers"]).get(b"content-length", b"")
        if declared.isdigit() and int(declared) > self.max_bytes:
            await error_response(413, MESSAGE)(scope, receive, send)
            return

        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    raise HTTPException(413, MESSAGE)
            return message

        await self.app(scope, limited_receive, send)


class RateLimiter:
    """At most `limit` requests per client in any 60 seconds. Held in memory, per process."""

    def __init__(self, limit: int, clock: Callable[[], float] = time.monotonic) -> None:
        self.limit, self.clock = limit, clock
        self.history: dict[str, deque[float]] = {}
        self.lock = threading.Lock()

    def check(self, client: str) -> None:
        now = self.clock()
        with self.lock:
            for key in [k for k, times in self.history.items() if times[-1] <= now - 60]:
                del self.history[key]
            times = self.history.setdefault(client, deque())
            while times and times[0] <= now - 60:
                times.popleft()
            if len(times) >= self.limit:
                wait = str(int(times[0] + 60 - now) + 1)
                raise HTTPException(429, "Too many requests.", headers={"Retry-After": wait})
            times.append(now)
