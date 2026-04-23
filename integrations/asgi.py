from __future__ import annotations

from typing import Mapping

from llm_observability.core.context import IdentityManager, get_identity_manager


class ASGIMiddleware:
    """Bind request context values from HTTP headers for ASGI apps."""

    def __init__(
        self,
        app,
        *,
        session_id_header: str = "x-session-id",
        user_id_header: str = "x-user-id",
        level_header: str = "x-log-level",
        identity_manager: IdentityManager | None = None,
    ) -> None:
        self.app = app
        self.session_id_header = session_id_header.lower()
        self.user_id_header = user_id_header.lower()
        self.level_header = level_header.lower()
        self.identity_manager = identity_manager or get_identity_manager()

    @staticmethod
    def _headers_to_mapping(raw_headers: list[tuple[bytes, bytes]]) -> Mapping[str, str]:
        header_map: dict[str, str] = {}
        for key, value in raw_headers:
            try:
                header_map[key.decode("latin-1").lower()] = value.decode("latin-1")
            except Exception:
                continue
        return header_map

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        headers = self._headers_to_mapping(scope.get("headers", []))
        session_id = headers.get(self.session_id_header)
        user_id = headers.get(self.user_id_header)
        level = headers.get(self.level_header)

        with self.identity_manager.request_context(
            session_id=session_id,
            user_id=user_id,
            level=level,
        ):
            await self.app(scope, receive, send)


ContextFromHeadersMiddleware = ASGIMiddleware
