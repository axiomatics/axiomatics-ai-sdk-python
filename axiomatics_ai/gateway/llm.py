"""``LlmRoute``: the gateway's LLM route, for OpenAI-compatible APIs and Anthropic's Messages API.

**Experimental**: not production grade; the gateway will move to its own package.

Apps keep their usual client and point it at the gateway: the base URL is the route
(``http://gateway/llm``) and the credential is the user's token. The gateway verifies that token
through the config's context provider, decides, and calls the upstream with its own key
(``Route.upstream_api_key``), so callers never hold the real key.

Two wire dialects:

* ``"openai"``: ``POST /chat/completions`` and ``POST /responses``, under an API base such as
  ``https://api.openai.com/v1``. The OpenAI client sends its ``api_key`` as
  ``Authorization: Bearer``; the key goes upstream the same way, or in the header
  ``Route.upstream_api_key_header`` names (Azure OpenAI's ``api-key``).
* ``"anthropic"``: ``POST /v1/messages`` and ``POST /v1/messages/count_tokens``, under
  ``https://api.anthropic.com``. The Anthropic client sends ``auth_token`` (and Claude Code
  ``ANTHROPIC_AUTH_TOKEN``) as ``Authorization: Bearer``, and ``api_key`` as ``x-api-key``;
  either carries the user's token. The key goes upstream as ``x-api-key``.

Per request:

1. ``TOOL_VISIBILITY`` (when enforced): the request's ``tools`` are decided in one batch and the
   denied ones removed, so the model never sees them. A tool is decided by its name (a hosted
   OpenAI tool without one by its ``type``).
2. ``BEFORE_MODEL`` (always): one decision whose resource is the model
   (``attribute_names.model``). When the point is enforced and the request ends with new user
   text, its enrichers classify that text and their attributes join the resource. A deny
   answers HTTP 403 and the upstream is never called.
3. ``AFTER_MODEL`` (when enforced): the answer's text is classified and decided before the
   caller gets it; a deny answers HTTP 403. A streamed answer is held back until it is
   complete, so the guard sees all of it. Without the point, a stream passes through as it
   arrives.

The gateway does not run tools: the app does, so it is the app's enforcement (or the MCP
route) that authorizes a tool call the model makes.
"""
from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Any, Literal
from collections.abc import Awaitable, Callable

import httpx

from axiomatics_ai.core.authz_helpers import resolve_authz_context
from axiomatics_ai.core.config import (
    AuthZConfig,
    DefaultServerContextProvider,
    EnforcementPoint,
    block_message_for,
)
from axiomatics_ai.core.enforcement import authorized_tools, enrich_and_authorize

logger = logging.getLogger(__name__)

Scope = dict[str, Any]
Receive = Callable[[], Awaitable[dict[str, Any]]]
Send = Callable[[dict[str, Any]], Awaitable[None]]

# A request body over this is refused (413) before it is parsed.
MAX_REQUEST_BYTES = 32 * 1024 * 1024

_MODEL_DENIED = "This model request was blocked by your organization's authorization policy."

# Response headers not relayed: hop-by-hop, and the length and encoding of a body httpx has
# already decoded (and, when buffered, may have replaced).
_DROP_RESPONSE_HEADERS = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-connection", "te", "trailer",
    "transfer-encoding", "upgrade", "content-length", "content-encoding",
}


# ── The two dialects ─────────────────────────────────────────────────────────


@dataclass(frozen=True)
class _Dialect:
    apis: dict[str, str]                 # served path below the mount → API name
    answering: frozenset[str]            # the APIs that produce an answer (the others count)
    forwarded_headers: tuple[str, ...]   # caller headers passed upstream; never their token
    key_header: str                      # where the upstream key goes by default
    surface: str


_OPENAI = _Dialect(
    apis={"/chat/completions": "chat.completions", "/responses": "responses"},
    answering=frozenset({"chat.completions", "responses"}),
    forwarded_headers=("accept", "openai-beta"),
    key_header="authorization",
    surface="gateway_openai",
)
_ANTHROPIC = _Dialect(
    apis={"/v1/messages": "messages", "/v1/messages/count_tokens": "messages.count_tokens"},
    answering=frozenset({"messages"}),
    forwarded_headers=("accept", "anthropic-version", "anthropic-beta"),
    key_header="x-api-key",
    surface="gateway_anthropic",
)
_DIALECTS = {"openai": _OPENAI, "anthropic": _ANTHROPIC}


class LlmRoute:
    """An ASGI app that authorizes model requests and forwards them.

    ``build_gateway`` mounts one per ``Route(protocol="openai")`` or ``Route(protocol="anthropic")``.

    Args:
        target_url (str): The upstream API base: ``https://api.openai.com/v1``,
            ``https://api.anthropic.com``.
        config (AuthZConfig): The route's config (PDP, enforcement, verifying provider).
        protocol (str): ``"openai"`` or ``"anthropic"``: the wire dialect.
        upstream_api_key (str, optional): The provider's key, sent upstream.
        upstream_api_key_header (str, optional): The header the key goes in; None uses the
            dialect's (``Authorization: Bearer`` for OpenAI, ``x-api-key`` for Anthropic). Any
            other header gets the bare key (Azure OpenAI: ``"api-key"``).
        forward_authorization (bool): Send the caller's ``Authorization`` upstream instead
            (an upstream that verifies the same tokens). Not with ``upstream_api_key``.
        client (httpx.AsyncClient, optional): The client for upstream calls (tests pass one).
    """

    def __init__(
        self,
        target_url: str,
        config: AuthZConfig,
        *,
        protocol: Literal["openai", "anthropic"] = "openai",
        upstream_api_key: str | None = None,
        upstream_api_key_header: str | None = None,
        forward_authorization: bool = False,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.target_url = target_url.rstrip("/")
        self.config = config
        self.protocol = protocol
        self._dialect = _DIALECTS[protocol]
        self._provider = config.context_provider or DefaultServerContextProvider()
        self._pdp = config.build_pdp_client()
        self._cache = config.build_cache()
        self._upstream_api_key = upstream_api_key
        self._key_header = (upstream_api_key_header or self._dialect.key_header).lower()
        self._forward_authorization = forward_authorization
        self._client = client
        self._owns_client = client is None

    def __repr__(self) -> str:
        return f"LlmRoute({self.protocol!r}, {self.target_url!r})"   # never the key

    async def aclose(self) -> None:
        """Close the HTTP client this route created (the gateway's lifespan calls it)."""
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            # Models are slow to answer and a stream can run for minutes.
            self._client = httpx.AsyncClient(timeout=httpx.Timeout(600, connect=10))
        return self._client

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Authorize one model request, then forward it, or answer with the dialect's error.

        Args:
            scope (dict[str, Any]): The ASGI scope.
            receive (Callable): The ASGI receive channel.
            send (Callable): The ASGI send channel.
        """
        if scope.get("type") != "http":
            return
        path, root = scope.get("path", ""), scope.get("root_path", "")
        sub_path = path[len(root):] if root and path.startswith(root) else path
        api = self._dialect.apis.get(sub_path)
        if api is None or scope.get("method") != "POST":
            served = " and ".join(f"POST {p}" for p in self._dialect.apis)
            await self._error(send, 404, f"This gateway route serves {served} only.")
            return
        raw = await _read_body(receive, MAX_REQUEST_BYTES)
        if raw is None:
            await self._error(send, 413, "The request body is too large.")
            return
        body = _json_object(raw)
        if body is None or not isinstance(body.get("model"), str):
            await self._error(send, 400, "Expected a JSON object with a string 'model'.")
            return

        headers = _caller_headers(scope)
        # The PDP calls (and any token verification or classifier call) block: run them on a
        # worker thread so they don't stall every other request on the event loop.
        denial = await asyncio.to_thread(self._authorize_request, api, body, headers)
        if denial is not None:
            await self._error(send, 403, denial)
            return
        await self._forward(sub_path, api, body, headers, send)

    # ── Request phase ────────────────────────────────────────────────────────

    def _authorize_request(self, api: str, body: dict, headers: dict[str, str]) -> str | None:
        """Filter the request's tools and decide the model; return the refusal text, or None."""
        resolved = resolve_authz_context(self._provider, headers)
        if self.config.enforces(EnforcementPoint.TOOL_VISIBILITY) and isinstance(body.get("tools"), list):
            body["tools"] = self._permitted_tools(body["tools"], resolved, headers)
            if not body["tools"]:
                # An empty list (with a tool_choice naming a removed tool) is an upstream error.
                for key in ("tools", "tool_choice", "parallel_tool_calls"):
                    body.pop(key, None)

        enforcer = self.config.enforcer(EnforcementPoint.BEFORE_MODEL)
        classify = enforcer is not None and api in self._dialect.answering
        prompt = _new_user_text(api, body) if classify else ""
        enrichers = enforcer.enrichers if classify and prompt else []
        result = enrich_and_authorize(
            pdp=self._pdp,
            cache=self._cache,
            config=self.config,
            surface=self._dialect.surface,
            enforcement_point=EnforcementPoint.BEFORE_MODEL.value,
            subject=resolved.subject,
            action=self._provider.get_action(
                enforcer.action_name if enforcer is not None else EnforcementPoint.BEFORE_MODEL.value, headers,
            ),
            resource=self._model_resource(api, body, headers),
            environment=resolved.environment,
            enrichers=enrichers,
            content=prompt,
            on_unavailable=enforcer.on_unavailable if enforcer is not None else "fail_closed",
            block_reason=block_message_for(enforcer, EnforcementPoint.BEFORE_MODEL) if enrichers else _MODEL_DENIED,
        )
        return result.reason if result.is_block else None

    def _permitted_tools(self, tools: list, resolved: Any, headers: dict[str, str]) -> list:
        names = [_tool_name(tool) for tool in tools]
        enforcer = self.config.enforcer(EnforcementPoint.TOOL_VISIBILITY)
        permitted = authorized_tools(
            pdp=self._pdp,
            cache=self._cache,
            config=self.config,
            surface=self._dialect.surface,
            subject=resolved.subject,
            action=self._provider.get_action(enforcer.action_name, headers),
            tool_names=sorted({name for name in names if name}),
            environment=resolved.environment,
        )
        return [tool for tool, name in zip(tools, names, strict=True) if name in permitted]

    def _model_resource(self, api: str, body: dict, headers: dict[str, str]) -> dict:
        return self._provider.get_resource(
            body["model"], headers, args={"api": api, "stream": body.get("stream") is True},
            resource_name_attribute=self.config.attribute_names.model,
        )

    # ── Response phase ───────────────────────────────────────────────────────

    async def _forward(self, sub_path: str, api: str, body: dict, headers: dict[str, str], send: Send) -> None:
        request = self._http().build_request(
            "POST", self.target_url + sub_path, content=json.dumps(body).encode(),
            headers=self._upstream_headers(headers),
        )
        try:
            response = await self._http().send(request, stream=True)
        except httpx.HTTPError as exc:
            logger.warning("LLM upstream %s unreachable: %s", self.target_url, type(exc).__name__)
            await self._error(send, 502, "The model provider could not be reached.")
            return
        try:
            streamed = body.get("stream") is True
            guarded = (
                self.config.enforces(EnforcementPoint.AFTER_MODEL)
                and api in self._dialect.answering and response.status_code == 200
            )
            if streamed and not guarded:
                await _relay_stream(response, send)
                return
            data = await response.aread()
            if guarded:
                denial = await asyncio.to_thread(self._guard_answer, api, body, headers, data, streamed)
                if denial is not None:
                    await self._error(send, 403, denial)
                    return
            await _send_buffered(response, data, send)
        finally:
            await response.aclose()

    def _guard_answer(self, api: str, body: dict, headers: dict[str, str], data: bytes, streamed: bool) -> str | None:
        """Classify and decide the answer's text (AFTER_MODEL); return the refusal text, or None."""
        text = _answer_text(api, data, streamed)
        if not text:
            return None
        enforcer = self.config.enforcer(EnforcementPoint.AFTER_MODEL)
        resolved = resolve_authz_context(self._provider, headers)
        result = enrich_and_authorize(
            pdp=self._pdp,
            cache=self._cache,
            config=self.config,
            surface=self._dialect.surface,
            enforcement_point=EnforcementPoint.AFTER_MODEL.value,
            subject=resolved.subject,
            action=self._provider.get_action(enforcer.action_name, headers),
            resource=self._model_resource(api, body, headers),
            environment=resolved.environment,
            enrichers=enforcer.enrichers,
            content=text,
            on_unavailable=enforcer.on_unavailable,
            block_reason=block_message_for(enforcer, EnforcementPoint.AFTER_MODEL),
        )
        return result.reason if result.is_block else None

    def _upstream_headers(self, headers: dict[str, str]) -> dict[str, str]:
        out = {"content-type": "application/json"}
        out.update({name: headers[name] for name in self._dialect.forwarded_headers if name in headers})
        if self._upstream_api_key:
            bearer = self._key_header == "authorization"
            out[self._key_header] = f"Bearer {self._upstream_api_key}" if bearer else self._upstream_api_key
        elif self._forward_authorization and "authorization" in headers:
            out["authorization"] = headers["authorization"]
        return out

    async def _error(self, send: Send, status: int, message: str) -> None:
        """Answer with the dialect's error shape, which its clients raise as their own exceptions."""
        if self._dialect is _ANTHROPIC:
            payload = {"type": "error", "error": {"type": _ANTHROPIC_ERRORS[status], "message": message}}
        else:
            kind, code = _OPENAI_ERRORS[status]
            payload = {"error": {"message": message, "type": kind, "param": None, "code": code}}
        await _send_json(send, status, payload)


_OPENAI_ERRORS = {
    400: ("invalid_request_error", "invalid_body"), 403: ("permission_error", "access_denied"),
    404: ("invalid_request_error", "not_found"), 413: ("invalid_request_error", "too_large"),
    502: ("api_error", "bad_gateway"),
}
_ANTHROPIC_ERRORS = {
    400: "invalid_request_error", 403: "permission_error", 404: "not_found_error",
    413: "request_too_large", 502: "api_error",
}


# ── Reading the request and answer shapes ────────────────────────────────────


def _tool_name(tool: Any) -> str | None:
    """A tool's name (both OpenAI shapes, and Anthropic's), else a hosted OpenAI tool's type."""
    if not isinstance(tool, dict):
        return None
    function = tool.get("function")
    if isinstance(function, dict) and isinstance(function.get("name"), str):
        return function["name"]                       # Chat Completions
    if isinstance(tool.get("name"), str):
        return tool["name"]                           # Responses functions; every Anthropic tool
    return tool.get("type") if isinstance(tool.get("type"), str) else None


def _new_user_text(api: str, body: dict) -> str:
    """The text of the user messages that end the request (since the model last answered).

    Empty when the request ends with anything else: a tool result (a tool-loop turn), which an
    Anthropic request carries in a user message of ``tool_result`` blocks.
    """
    items = body.get("input" if api == "responses" else "messages")
    if api == "responses" and isinstance(items, str):
        return items                                  # Responses: a plain string input
    texts: list[str] = []
    for item in reversed(items if isinstance(items, list) else []):
        if isinstance(item, dict) and item.get("role") == "system":
            continue                                  # Anthropic: an operator message in between
        if not _is_user_prompt(item):
            break
        texts.append(_content_text(item.get("content")))
    return "\n\n".join(t for t in reversed(texts) if t)


def _is_user_prompt(item: Any) -> bool:
    if not isinstance(item, dict) or item.get("role") != "user":
        return False
    content = item.get("content")
    return not (isinstance(content, list) and any(
        isinstance(part, dict) and part.get("type") == "tool_result" for part in content
    ))


def _content_text(content: Any) -> str:
    """The text parts of a message's content (``text``, or the Responses ``input_text``)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            part["text"] for part in content
            if isinstance(part, dict) and part.get("type") in ("text", "input_text") and isinstance(part.get("text"), str)
        )
    return ""


def _answer_text(api: str, data: bytes, streamed: bool) -> str:
    """The text of a model answer, from a JSON body or a whole SSE stream."""
    return _streamed_answer_text(api, data) if streamed else _json_answer_text(api, data)


def _streamed_answer_text(api: str, data: bytes) -> str:
    events = _sse_events(data)
    if api == "responses":
        return "".join(
            e["delta"] for e in events
            if e.get("type") == "response.output_text.delta" and isinstance(e.get("delta"), str)
        )
    if api == "messages":
        deltas = [e.get("delta") for e in events if e.get("type") == "content_block_delta"]
        return "".join(
            d["text"] for d in deltas
            if isinstance(d, dict) and d.get("type") == "text_delta" and isinstance(d.get("text"), str)
        )
    return "".join(_chat_delta_text(e) for e in events)


def _json_answer_text(api: str, data: bytes) -> str:
    answer = _json_object(data) or {}
    if api == "responses":
        return "".join(_responses_item_text(item) for item in answer.get("output") or [])
    if api == "messages":
        return _content_text(answer.get("content"))
    return "\n".join(
        _content_text(choice["message"].get("content")) for choice in answer.get("choices") or []
        if isinstance(choice, dict) and isinstance(choice.get("message"), dict)
    )


def _chat_delta_text(event: dict) -> str:
    deltas = [c.get("delta") for c in event.get("choices") or [] if isinstance(c, dict)]
    return "".join(d["content"] for d in deltas if isinstance(d, dict) and isinstance(d.get("content"), str))


def _responses_item_text(item: Any) -> str:
    if not isinstance(item, dict) or item.get("type") != "message":
        return ""
    return "".join(
        part["text"] for part in item.get("content") or []
        if isinstance(part, dict) and part.get("type") == "output_text" and isinstance(part.get("text"), str)
    )


def _sse_events(data: bytes) -> list[dict]:
    events = []
    for line in data.decode("utf-8", "replace").splitlines():
        if line.startswith("data:"):
            event = _json_object(line[5:].strip().encode())
            if event is not None:
                events.append(event)
    return events


def _json_object(raw: bytes) -> dict | None:
    try:
        value = json.loads(raw)
    except ValueError:              # UnicodeDecodeError included
        return None
    return value if isinstance(value, dict) else None


# ── ASGI helpers ─────────────────────────────────────────────────────────────

_START = "http.response.start"
_BODY = "http.response.body"


def _caller_headers(scope: Scope) -> dict[str, str]:
    """Lowercased request headers, with the caller's credential as ``authorization``.

    An Anthropic client sends its ``api_key`` as ``x-api-key``: with no ``Authorization``, that
    is the caller's token. More than one credential header means none (no identity).
    """
    pairs = [(k.decode("latin-1").lower(), v.decode("latin-1")) for k, v in scope.get("headers", [])]
    headers = dict(pairs)
    if sum(k == "authorization" for k, _ in pairs) > 1 or sum(k == "x-api-key" for k, _ in pairs) > 1:
        logger.warning("LLM request with more than one credential header: treated as anonymous")
        headers.pop("authorization", None)
        headers.pop("x-api-key", None)
    api_key = headers.pop("x-api-key", None)
    if api_key and "authorization" not in headers:
        headers["authorization"] = f"Bearer {api_key}"
    return headers


async def _read_body(receive: Receive, limit: int) -> bytes | None:
    """The whole request body, or None once it passes ``limit`` bytes."""
    chunks: list[bytes] = []
    size = 0
    while True:
        message = await receive()
        if message["type"] != "http.request":
            break
        chunk = message.get("body", b"")
        size += len(chunk)
        if size > limit:
            return None
        chunks.append(chunk)
        if not message.get("more_body", False):
            break
    return b"".join(chunks)


def _relayed_headers(response: httpx.Response) -> list[tuple[bytes, bytes]]:
    return [
        (k.encode("latin-1"), v.encode("latin-1"))
        for k, v in response.headers.multi_items() if k.lower() not in _DROP_RESPONSE_HEADERS
    ]


async def _relay_stream(response: httpx.Response, send: Send) -> None:
    await send({"type": _START, "status": response.status_code, "headers": _relayed_headers(response)})
    async for chunk in response.aiter_bytes():
        await send({"type": _BODY, "body": chunk, "more_body": True})
    await send({"type": _BODY, "body": b""})


async def _send_buffered(response: httpx.Response, data: bytes, send: Send) -> None:
    headers = [*_relayed_headers(response), (b"content-length", str(len(data)).encode())]
    await send({"type": _START, "status": response.status_code, "headers": headers})
    await send({"type": _BODY, "body": data})


async def _send_json(send: Send, status: int, payload: dict) -> None:
    data = json.dumps(payload).encode()
    await send({
        "type": _START,
        "status": status,
        "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(data)).encode())],
    })
    await send({"type": _BODY, "body": data})
