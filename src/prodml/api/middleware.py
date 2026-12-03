import logging
import re
import uuid

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from prodml.config.logging_conf import correlation_id

HEADER = "X-Request-ID"
_HEADER_BYTES = HEADER.lower().encode()  # ASGI header names are lowercase bytes
_VALID_ID = re.compile(r"^[A-Za-z0-9._-]{8,64}$")  # whitelist, length-bounded
logger = logging.getLogger("prodml.api")


def _resolve_id(scope: Scope) -> str:
    for name, value in scope["headers"]:
        if name == _HEADER_BYTES:
            candidate = value.decode("latin-1")
            if _VALID_ID.fullmatch(candidate):
                return candidate
            break  # present but invalid -> ignore it
    return str(uuid.uuid4())


class CorrelationIDMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":  # lifespan / websocket: pass through
            await self.app(scope, receive, send)
            return

        cid = _resolve_id(scope)
        token = correlation_id.set(cid)  # set the ContextVar directly, keep the token
        started = False

        async def send_with_header(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
                headers = list(message.get("headers", []))
                headers.append((_HEADER_BYTES, cid.encode()))
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, receive, send_with_header)
        except Exception:
            logger.exception(
                "Unhandled exception", extra={"extra_fields": {"path": scope["path"]}}
            )
            if started:
                raise  # headers already sent; can't change the response
            response = JSONResponse(
                status_code=500,
                content={
                    "error": "internal_server_error",
                    "detail": "An unexpected error occurred.",
                    "correlation_id": cid,
                },
            )
            await response(scope, receive, send_with_header)
        finally:
            correlation_id.reset(token)  # always restore the previous value
