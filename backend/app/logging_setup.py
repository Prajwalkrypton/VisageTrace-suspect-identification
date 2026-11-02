import logging
import re
import time
import uuid

logger = logging.getLogger("visagetrace.backend")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

# A client-supplied id is echoed only if it is short and safe to put in a header and a log line.
_SAFE_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


class RequestLoggingMiddleware:
    """One log line per request: request_id, method, path, status, ms and query_id when a route set one."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        req_id = None
        for k, v in scope.get("headers", []):
            if k.lower() == b"x-request-id":
                candidate = v.decode("latin1")
                req_id = candidate if _SAFE_ID.match(candidate) else None
                break
        req_id = req_id or uuid.uuid4().hex

        state = scope.setdefault("state", {})
        state["request_id"] = req_id

        start = time.perf_counter()
        status_code = 500

        async def send_wrapper(message):
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message.get("status", 200)
                headers = [(k, v) for k, v in message.get("headers", []) if k.lower() != b"x-request-id"]
                headers.append((b"x-request-id", req_id.encode("latin1")))
                message["headers"] = headers
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            ms = (time.perf_counter() - start) * 1000.0
            query_id = state.get("query_id")
            logger.info(
                "request_id=%s method=%s path=%s status=%s ms=%.1f%s",
                req_id, scope.get("method"), scope.get("path"), status_code, ms,
                f" query_id={query_id}" if query_id else "",
            )
