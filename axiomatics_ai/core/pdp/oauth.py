"""OAuth 2.0 client credentials (RFC 6749 §4.4) for calling a PDP that requires a bearer token.

``OAuthClientCredentials`` is an ``httpx.Auth``: give it to ``PdpConnection(oauth=...)``. It
fetches a token from the token endpoint, caches it until shortly before it expires, and on a
401 from the PDP fetches a new one and sends the request once more. A token endpoint that
refuses the credentials raises ``PdpRequestError``: a misconfiguration, never masked by
``fail_open``. One that can't be reached is an outage like the PDP's own.
"""
from __future__ import annotations

import threading
import time
from collections.abc import Generator
from ipaddress import ip_address
from urllib.parse import urlsplit

import httpx

from axiomatics_ai.core.pdp.client import PdpRequestError

# A token is renewed this long before it expires, so it doesn't expire in flight.
_EXPIRY_MARGIN_SECONDS = 30.0
# Used when the token endpoint gives no expires_in.
_DEFAULT_LIFETIME_SECONDS = 300.0


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


class OAuthClientCredentials(httpx.Auth):
    """Bearer tokens from an OAuth 2.0 token endpoint, with the client credentials grant.

    Args:
        token_url (str): The token endpoint. Must be HTTPS (plain HTTP only to a loopback
            address, for local testing): the client secret is sent to it.
        client_id (str): The client's id.
        client_secret (str): The client's secret. Kept out of ``repr``.
        scope (str, optional): The scopes to ask for, space-separated.
        audience (str, optional): An ``audience`` parameter, for identity providers that
            want one (Auth0, Okta).
        client_auth (str): ``"client_secret_basic"`` (default, HTTP Basic) or
            ``"client_secret_post"`` (in the form body).
        timeout (float): HTTP timeout of the token request, in seconds.
        verify (Any): TLS verification of the token endpoint, as httpx takes it.

    Raises:
        ValueError: ``token_url`` is not HTTPS, a credential is empty, or ``client_auth`` is
            unknown.
    """

    def __init__(
        self,
        token_url: str,
        client_id: str,
        client_secret: str,
        *,
        scope: str | None = None,
        audience: str | None = None,
        client_auth: str = "client_secret_basic",
        timeout: float = 10.0,
        verify: object = True,
    ) -> None:
        parts = urlsplit(token_url)
        if parts.scheme != "https" and not (parts.scheme == "http" and _is_loopback(parts.hostname or "")):
            raise ValueError("OAuthClientCredentials: token_url must be https:// (the client secret is sent to it)")
        if not client_id or not client_secret:
            raise ValueError("OAuthClientCredentials: client_id and client_secret must not be empty")
        if client_auth not in ("client_secret_basic", "client_secret_post"):
            raise ValueError("OAuthClientCredentials: client_auth must be client_secret_basic or client_secret_post")
        self.token_url = token_url
        self.client_id = client_id
        self._client_secret = client_secret
        self.scope = scope
        self.audience = audience
        self.client_auth = client_auth
        self.timeout = timeout
        self._verify = verify
        self._transport: httpx.BaseTransport | None = None   # tests swap in a mock transport
        self._token: str | None = None
        self._expires_at = 0.0
        self._lock = threading.Lock()

    def __repr__(self) -> str:
        return f"OAuthClientCredentials(token_url={self.token_url!r}, client_id={self.client_id!r}, scope={self.scope!r})"

    def sync_auth_flow(self, request: httpx.Request) -> Generator[httpx.Request, httpx.Response, None]:
        """Send ``request`` with a bearer token; on a 401, once more with a new token.

        Args:
            request (httpx.Request): The request to the PDP.

        Yields:
            httpx.Request: The request, with its ``Authorization`` header.
        """
        token = self.token()
        request.headers["Authorization"] = f"Bearer {token}"
        response = yield request
        if response.status_code == 401:
            request.headers["Authorization"] = f"Bearer {self.token(refresh_from=token)}"
            yield request

    async def async_auth_flow(self, request: httpx.Request):  # pragma: no cover - sync client only
        """Not supported: the PDP client is synchronous.

        Args:
            request (httpx.Request): The request.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError("OAuthClientCredentials is for the PDP client's synchronous httpx.Client")
        # Unreachable on purpose: the yield makes this the async generator httpx expects.
        yield request  # NOSONAR

    def token(self, *, refresh_from: str | None = None) -> str:
        """A valid access token: the cached one, or a new one.

        Args:
            refresh_from (str, optional): A token the PDP refused: fetch a new one unless
                another thread already has.

        Returns:
            str: The access token.

        Raises:
            PdpRequestError: The token endpoint refused the request or answered without a token.
            httpx.TransportError: The token endpoint can't be reached.
        """
        with self._lock:
            stale = refresh_from is not None and self._token == refresh_from
            if self._token is None or stale or time.time() >= self._expires_at:
                self._token, lifetime = self._fetch()
                self._expires_at = time.time() + max(lifetime - _EXPIRY_MARGIN_SECONDS, lifetime / 2)
            return self._token

    def _fetch(self) -> tuple[str, float]:
        form = {"grant_type": "client_credentials"}
        if self.scope:
            form["scope"] = self.scope
        if self.audience:
            form["audience"] = self.audience
        auth = None
        if self.client_auth == "client_secret_basic":
            auth = httpx.BasicAuth(self.client_id, self._client_secret)
        else:
            form.update(client_id=self.client_id, client_secret=self._client_secret)
        with httpx.Client(
            timeout=self.timeout, verify=self._verify, follow_redirects=False, transport=self._transport,
        ) as client:
            response = client.post(self.token_url, data=form, auth=auth, headers={"Accept": "application/json"})
        return self._read_token(response)

    def _read_token(self, response: httpx.Response) -> tuple[str, float]:
        if response.status_code >= 500:
            response.raise_for_status()   # transient, like a PDP outage
        try:
            body = response.json()
        except ValueError:
            body = None
        if response.status_code != 200 or not isinstance(body, dict) or not isinstance(body.get("access_token"), str):
            error = body.get("error") if isinstance(body, dict) else None
            raise PdpRequestError(
                f"The token endpoint {self.token_url} gave no access token (HTTP {response.status_code}"
                f"{', ' + str(error) if error else ''}); check the client credentials and scope."
            )
        token_type = body.get("token_type", "bearer")
        if not isinstance(token_type, str) or token_type.lower() != "bearer":
            raise PdpRequestError(f"The token endpoint {self.token_url} issued a {token_type!r} token, not a bearer token")
        lifetime = body.get("expires_in")
        lifetime = float(lifetime) if isinstance(lifetime, (int, float)) and lifetime > 0 else _DEFAULT_LIFETIME_SECONDS
        return body["access_token"], lifetime
