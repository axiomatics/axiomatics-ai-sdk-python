"""A fake XACML PDP behind real HTTP: the SDK's own PdpClient builds and sends every request
(single and MultiRequests) and parses the answers; only the PDP's policy is Python.

``xacml_pdp(policy)`` routes ``httpx.Client.post`` to it. ``policy(request)`` gets the request
flattened to ``{"subject": {...}, "action": {...}, "resource": {...}, "environment": {...}}``
(a single value as itself, several as a list) and returns ``"Permit"``, ``"Deny"``, or
``(decision, obligations)``. Every flattened request is kept in ``pdp.requests``. A reverse
query (partial evaluation, for RAG) is answered by ``reverse_query(body)``: a condition tree.
"""
from __future__ import annotations

from collections.abc import Callable

import httpx
import pytest

from tests.pdp_fakes import patch_pdp_http

_CATEGORIES = {"access-subject": "subject", "action": "action", "resource": "resource", "environment": "environment"}
_MULTI = {"AccessSubject": "subject", "Action": "action", "Resource": "resource", "Environment": "environment"}


def _values(attributes: list) -> dict:
    flat = {}
    for attribute in attributes:
        value = attribute.get("Value")
        flat[attribute["AttributeId"]] = value[0] if isinstance(value, list) and len(value) == 1 else value
    return flat


class FakeXacmlPdp:
    def __init__(self, policy: Callable[[dict], object], reverse_query: Callable[[dict], dict] | None = None):
        self.policy = policy
        self.reverse_query = reverse_query
        self.requests: list[dict] = []

    def __call__(self, url, **kwargs):
        if "Request" not in kwargs["json"]:
            self.requests.append(kwargs["json"])
            return httpx.Response(200, json={"response": self.reverse_query(kwargs["json"])}, request=httpx.Request("POST", url))
        body = kwargs["json"]["Request"]
        if "MultiRequests" in body:
            results = [self._multi(body, ref["ReferenceId"]) for ref in body["MultiRequests"]["RequestReference"]]
        else:
            request = {name: {} for name in _CATEGORIES.values()}
            for category in body.get("Category", []):
                request[_CATEGORIES[category["CategoryId"].rsplit(":", 1)[-1]]] = _values(category["Attribute"])
            results = [self._answer(request)]
        return httpx.Response(200, json={"Response": results}, request=httpx.Request("POST", url))

    def _multi(self, body: dict, reference_ids: list[str]) -> dict:
        request = {name: {} for name in _MULTI.values()}
        echoed = []
        for key, name in _MULTI.items():
            for entry in body.get(key, []):
                if entry["Id"] in reference_ids:
                    request[name] = _values(entry["Attribute"])
                    echoed += [a for a in entry["Attribute"] if a.get("IncludeInResult")]
        result = self._answer(request)
        result["Category"] = [{"Attribute": [{"AttributeId": a["AttributeId"], "Value": a["Value"]} for a in echoed]}]
        return result

    def _answer(self, request: dict) -> dict:
        self.requests.append(request)
        answer = self.policy(request)
        decision, obligations = answer if isinstance(answer, tuple) else (answer, [])
        result = {"Decision": decision}
        if obligations:
            result["Obligations"] = [{"Id": o} for o in obligations]
        return result


@pytest.fixture
def xacml_pdp(monkeypatch):
    def install(policy, reverse_query=None):
        pdp = FakeXacmlPdp(policy, reverse_query)
        patch_pdp_http(monkeypatch, "post", pdp)
        return pdp
    return install
