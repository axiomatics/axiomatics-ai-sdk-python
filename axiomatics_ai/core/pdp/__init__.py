"""pdp — talking to the Policy Decision Point.

- ``client``      — ``PdpClient``: transport, ``fail_open``, single and batch decisions, the
  partial-evaluation (reverse) query.
- ``xacml`` / ``authzen`` — each wire protocol's request builders and response parsers.
- ``decision``    — what a PDP returns: ``Decision``, ``Obligation``, ``Advice``, ``PdpDecision``.
- ``obligations`` — what the PEP does with obligations and advice, including human approval.
- ``attributes``  — the values a request can carry (the value guard).
- ``oauth``       — ``OAuthClientCredentials``, a bearer token for a PDP that requires one.

The import paths of this package and of its ``xacml`` and ``authzen`` modules are stable: an
app that builds its own wire requests can use ``xacml.build_request`` /
``xacml.build_multi_request`` and ``authzen.build_request`` directly.
"""
from axiomatics_ai.core.pdp import authzen, xacml
from axiomatics_ai.core.pdp.attributes import sendable_attributes, strip_none
from axiomatics_ai.core.pdp.client import (
    HealthCheckResult,
    PdpClient,
    PdpEndpoints,
    PdpRequestError,
    PermittedNames,
    flatten_to_provided_attributes,
)
from axiomatics_ai.core.pdp.decision import Advice, Decision, Obligation, PdpDecision
from axiomatics_ai.core.pdp.oauth import OAuthClientCredentials
from axiomatics_ai.core.pdp.obligations import (
    ApprovalConfig,
    ApprovalDecision,
    ApprovalRequest,
    ObligationContext,
    ObligationsAndAdviceConfig,
    Outcome,
    Resolution,
)

__all__ = [
    "Advice",
    "ApprovalConfig",
    "ApprovalDecision",
    "ApprovalRequest",
    "Decision",
    "HealthCheckResult",
    "OAuthClientCredentials",
    "Obligation",
    "ObligationContext",
    "ObligationsAndAdviceConfig",
    "Outcome",
    "PdpClient",
    "PdpDecision",
    "PdpEndpoints",
    "PdpRequestError",
    "PermittedNames",
    "Resolution",
    "authzen",
    "flatten_to_provided_attributes",
    "sendable_attributes",
    "strip_none",
    "xacml",
]
