"""
The PDP connection: OAuth client credentials (token cached, renewed on expiry and once on a
401, a refused credential never masked by fail_open) and retries (connection errors, 5xx and
429 only, then fail closed).
"""
from __future__ import annotations

import base64
from urllib.parse import parse_qs

import httpx
import pytest

from axiomatics_ai import AuthZConfig, OAuthClientCredentials, PdpConnection
from axiomatics_ai.core.pdp import PdpClient, PdpRequestError
from axiomatics_ai.core.pdp import client as client_module
from axiomatics_ai.core.pdp import oauth as oauth_module

PERMIT = {"Response": [{"Decision": "Permit"}]}
DENY_ALL = {"subject": {"user_id": "alice"}, "action": {"name": "read"}, "resource": {"id": "doc"}, "environment": {}}


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    slept: list[float] = []
    monkeypatch.setattr(client_module.time, "sleep", slept.append)
    return slept


def _check(client: PdpClient, **kw) -> bool:
    return client.check_permission(**DENY_ALL, **kw)


class _TokenEndpoint:
    """A token endpoint that issues tok-1, tok-2, ... and records each request."""

    def __init__(self, *, status=200, expires_in=3600, kind="Bearer", body=None):
        self.requests: list[httpx.Request] = []
        self.status, self.expires_in, self.kind, self.body = status, expires_in, kind, body

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.body is not None:
            return httpx.Response(self.status, json=self.body)
        token = {"access_token": f"tok-{len(self.requests)}", "token_type": self.kind,
                 "expires_in": self.expires_in}
        return httpx.Response(self.status, json=token)


def _oauth(endpoint, **kw) -> OAuthClientCredentials:
    oauth = OAuthClientCredentials("https://idp.example/token", "agent", "s3cret", **kw)
    oauth._transport = httpx.MockTransport(endpoint)
    return oauth


def _pdp(oauth, handler) -> tuple[PdpClient, list[dict]]:
    sent: list[dict] = []   # each request's headers as sent (httpx reuses the request on a retry)

    def record(request):
        sent.append(dict(request.headers))
        return handler(request)

    http = httpx.Client(transport=httpx.MockTransport(record), auth=oauth)
    return PdpClient("http://pdp", http_client=http), sent


class TestOAuthClientCredentials:
    def test_token_is_fetched_once_and_sent_as_bearer(self):
        endpoint = _TokenEndpoint()
        pdp, sent = _pdp(_oauth(endpoint, scope="pdp.evaluate"), lambda r: httpx.Response(200, json=PERMIT))
        assert _check(pdp)
        assert _check(pdp)
        assert len(endpoint.requests) == 1
        assert [r["authorization"] for r in sent] == ["Bearer tok-1", "Bearer tok-1"]
        form = parse_qs(endpoint.requests[0].content.decode())
        assert form == {"grant_type": ["client_credentials"], "scope": ["pdp.evaluate"]}
        basic = base64.b64decode(endpoint.requests[0].headers["authorization"].split()[1]).decode()
        assert basic == "agent:s3cret"

    def test_client_secret_post_sends_the_credentials_in_the_form(self):
        endpoint = _TokenEndpoint()
        pdp, _ = _pdp(_oauth(endpoint, client_auth="client_secret_post", audience="ads"),
                      lambda r: httpx.Response(200, json=PERMIT))
        assert _check(pdp)
        form = parse_qs(endpoint.requests[0].content.decode())
        assert form["client_id"] == ["agent"]
        assert form["client_secret"] == ["s3cret"]
        assert form["audience"] == ["ads"]
        assert "authorization" not in endpoint.requests[0].headers

    def test_a_token_is_renewed_before_it_expires(self, monkeypatch):
        now = [1000.0]
        monkeypatch.setattr(oauth_module.time, "time", lambda: now[0])
        endpoint = _TokenEndpoint(expires_in=300)
        pdp, sent = _pdp(_oauth(endpoint), lambda r: httpx.Response(200, json=PERMIT))
        _check(pdp)
        now[0] += 265   # 35 s left: still used
        _check(pdp)
        now[0] += 10    # 25 s left: inside the margin, renewed
        _check(pdp)
        assert [r["authorization"] for r in sent] == ["Bearer tok-1", "Bearer tok-1", "Bearer tok-2"]

    def test_a_401_gets_one_new_token_and_one_more_try(self):
        endpoint = _TokenEndpoint()
        answers = iter([httpx.Response(401), httpx.Response(200, json=PERMIT)])
        pdp, sent = _pdp(_oauth(endpoint), lambda r: next(answers))
        assert _check(pdp)
        assert [r["authorization"] for r in sent] == ["Bearer tok-1", "Bearer tok-2"]

    def test_a_401_with_a_fresh_token_is_a_misconfiguration(self):
        pdp, sent = _pdp(_oauth(_TokenEndpoint()), lambda r: httpx.Response(401, text="nope"))
        with pytest.raises(PdpRequestError, match="HTTP 401"):
            _check(pdp, fail_open=True)
        assert len(sent) == 2   # the original and one retry with a new token, no more

    @pytest.mark.parametrize("endpoint", [
        _TokenEndpoint(status=401, body={"error": "invalid_client"}),
        _TokenEndpoint(status=200, body={"token_type": "Bearer"}),
        _TokenEndpoint(kind="DPoP"),
    ])
    def test_a_refused_or_odd_token_answer_is_never_masked_by_fail_open(self, endpoint):
        pdp, sent = _pdp(_oauth(endpoint), lambda r: httpx.Response(200, json=PERMIT))
        with pytest.raises(PdpRequestError, match="token endpoint"):
            _check(pdp, fail_open=True)
        assert sent == []

    def test_an_unreachable_token_endpoint_is_an_outage(self):
        def down(request):
            raise httpx.ConnectError("refused")

        pdp, sent = _pdp(_oauth(down), lambda r: httpx.Response(200, json=PERMIT))
        assert _check(pdp) is False
        assert _check(pdp, fail_open=True) is True
        assert sent == []

    def test_the_secret_stays_out_of_reprs(self):
        oauth = OAuthClientCredentials("https://idp.example/token", "agent", "s3cret")
        assert "s3cret" not in repr(oauth)
        connection = PdpConnection(oauth=oauth)
        assert "s3cret" not in repr(connection)
        assert "oauth" not in repr(connection)
        assert "s3cret" not in repr(AuthZConfig(connection=connection))

    @pytest.mark.parametrize("url", ["http://idp.example/token", "ftp://idp.example/token"])
    def test_the_token_url_must_be_https(self, url):
        with pytest.raises(ValueError, match="https"):
            OAuthClientCredentials(url, "agent", "s3cret")

    @pytest.mark.parametrize("url", ["http://localhost:8180/token", "http://127.0.0.1/token", "http://[::1]/token"])
    def test_plain_http_is_allowed_to_loopback_only(self, url):
        OAuthClientCredentials(url, "agent", "s3cret")

    def test_empty_credentials_and_unknown_client_auth_are_refused(self):
        with pytest.raises(ValueError, match="empty"):
            OAuthClientCredentials("https://idp/token", "agent", "")
        with pytest.raises(ValueError, match="client_auth"):
            OAuthClientCredentials("https://idp/token", "agent", "s", client_auth="private_key_jwt")

    def test_oauth_and_auth_are_exclusive(self):
        oauth = OAuthClientCredentials("https://idp/token", "agent", "s3cret")
        with pytest.raises(ValueError, match="oauth or auth"):
            PdpConnection(oauth=oauth, auth=("u", "p"))

    def test_the_config_hands_the_oauth_to_the_client(self):
        oauth = OAuthClientCredentials("https://idp/token", "agent", "s3cret")
        client = AuthZConfig(connection=PdpConnection(oauth=oauth, retries=1)).build_pdp_client()
        assert client._client_settings["auth"] is oauth
        assert client.retries == 1


class TestRetries:
    @staticmethod
    def _client(handler, **kw) -> tuple[PdpClient, list[httpx.Request]]:
        sent: list[httpx.Request] = []

        def record(request):
            sent.append(request)
            return handler(request, len(sent))

        http = httpx.Client(transport=httpx.MockTransport(record))
        return PdpClient("http://pdp", http_client=http, **kw), sent

    @pytest.mark.parametrize("status", [500, 502, 503, 504, 429])
    def test_a_transient_status_is_retried(self, status, no_sleep):
        client, sent = self._client(lambda r, n: httpx.Response(status if n == 1 else 200, json=PERMIT))
        assert _check(client) is True
        assert len(sent) == 2
        assert no_sleep == [0.2]

    def test_connection_errors_are_retried(self, no_sleep):
        def handler(request, n):
            if n < 3:
                raise httpx.ConnectError("refused")
            return httpx.Response(200, json=PERMIT)

        client, sent = self._client(handler)
        assert _check(client) is True
        assert len(sent) == 3
        assert no_sleep == [0.2, 0.4]

    def test_after_the_last_retry_it_fails_closed(self):
        client, sent = self._client(lambda r, n: httpx.Response(503))
        assert _check(client) is False
        assert len(sent) == 3
        assert _check(client, fail_open=True) is True

    def test_a_final_429_is_an_outage_not_a_misconfiguration(self):
        client, sent = self._client(lambda r, n: httpx.Response(429), retries=0)
        assert _check(client) is False
        assert len(sent) == 1

    @pytest.mark.parametrize("status", [400, 401, 403, 404])
    def test_a_client_error_is_not_retried(self, status):
        client, sent = self._client(lambda r, n: httpx.Response(status, text="bad"))
        with pytest.raises(PdpRequestError):
            _check(client)
        assert len(sent) == 1

    def test_retry_after_is_honoured_up_to_a_cap(self, no_sleep):
        answers = {1: httpx.Response(429, headers={"Retry-After": "3"}),
                   2: httpx.Response(503, headers={"Retry-After": "120"})}
        client, _ = self._client(lambda r, n: answers.get(n) or httpx.Response(200, json=PERMIT))
        assert _check(client) is True
        assert no_sleep == [3.0, 5.0]

    def test_retries_can_be_turned_off(self):
        client, sent = self._client(lambda r, n: httpx.Response(500), retries=0)
        assert _check(client) is False
        assert len(sent) == 1

    def test_negative_settings_are_refused(self):
        with pytest.raises(ValueError, match="negative"):
            PdpClient("http://pdp", retries=-1)


def test_oauth_module_needs_no_extra():
    # Core dependencies only: httpx is always installed.
    assert oauth_module.httpx is httpx
