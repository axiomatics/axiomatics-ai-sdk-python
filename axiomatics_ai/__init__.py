"""Top-level exports.

Every public name of ``axiomatics_ai.core`` (no optional dependencies) is imported here
directly. The adapters' entry points are imported on first use (module ``__getattr__``), so
``import axiomatics_ai`` stays lean, and a name whose extra is not installed raises an
``ImportError`` that says which extra to add.

The gateway is experimental and not exported here: import it from ``axiomatics_ai.gateway``.
"""
from __future__ import annotations

import importlib
from typing import Any

from axiomatics_ai.core import (
    Advice,
    AgentIdentityAttributes,
    AgentIdentityContextProvider,
    ApprovalConfig,
    ApprovalDecision,
    ApprovalRequest,
    AttributeNames,
    AuditLogHook,
    AuthZConfig,
    AuthZDecisionCache,
    AuthZHook,
    AuthorizationResult,
    Authorizer,
    Claim,
    ClaimMap,
    ClientIdMetadata,
    ColumnMaskStrategy,
    ContextProvider,
    Decision,
    DecisionEvent,
    DefaultClientContextProvider,
    DefaultServerContextProvider,
    EnforcementPoint,
    Enforcer,
    EnricherSpec,
    EnrichmentEvent,
    EnrichmentOutcome,
    HealthCheckResult,
    InvalidationEvent,
    JwtVerification,
    LLMAttributeEnricher,
    LoggingHook,
    OAuthClientCredentials,
    OpenTelemetryHook,
    Obligation,
    ObligationContext,
    ObligationsAndAdviceConfig,
    PdpClient,
    PdpConnection,
    PdpDecision,
    PdpEndpoints,
    PdpRequestError,
    PdpRequestEvent,
    PdpResponseEvent,
    PermittedNames,
    PostInvocationContext,
    PostInvocationStrategy,
    RarMapping,
    RecordFilterStrategy,
    RetrievalConfig,
    SignalRejected,
    SsfReceiver,
    TokenVerificationError,
    decode_bearer_jwt_unverified,
    default_resource,
    intent_enricher,
    pii_enricher,
    indirect_injection_enricher,
    prompt_injection_enricher,
    standard_tool_enforcement,
    toxicity_enricher,
    verify_access_token,
    verify_audit_trail,
)

_A2A = "axiomatics_ai.a2a"
_FASTMCP = "axiomatics_ai.fastmcp"
_LANGCHAIN_AGENTS = "axiomatics_ai.langchain_agents"
_RAG = "axiomatics_ai.rag"
_TOOL_DECORATOR = "axiomatics_ai.tool_decorator"

# The adapters' entry points, and the subpackage each lives in.
_ADAPTER_NAMES: dict[str, str] = {
    "A2AAuthZMiddleware": _A2A,
    "A2AAuthorizationError": _A2A,
    "A2AClientAuthZ": _A2A,
    "FastMCPAuthZMiddleware": _FASTMCP,
    "LangChainAgentAuthZMiddleware": _LANGCHAIN_AGENTS,
    "authorized_adk_agent": "axiomatics_ai.google_adk",
    "authorized_claude_options": "axiomatics_ai.claude_agent",
    "authorized_fastmcp_server": _FASTMCP,
    "authorized_mcp_tools": "axiomatics_ai.langchain_mcp",
    "authorized_openai_agent": "axiomatics_ai.openai_agents",
    "authorized_strands_agent": "axiomatics_ai.strands",
    "authorized_vectorstore": _RAG,
    "authz_context": _RAG,
    "configure_authz_decorator": _TOOL_DECORATOR,
    "create_authorized_agent": _LANGCHAIN_AGENTS,
    "create_authorized_deep_agent": _LANGCHAIN_AGENTS,
    "protected_tool": _TOOL_DECORATOR,
}

# Kept literal for type checkers and linters; tests/core/test_exports.py checks it against
# core.__all__ and _ADAPTER_NAMES.
__all__ = [
    "A2AAuthZMiddleware",
    "A2AAuthorizationError",
    "A2AClientAuthZ",
    "Advice",
    "AgentIdentityAttributes",
    "AgentIdentityContextProvider",
    "ApprovalConfig",
    "ApprovalDecision",
    "ApprovalRequest",
    "AttributeNames",
    "AuditLogHook",
    "AuthZConfig",
    "AuthZDecisionCache",
    "AuthZHook",
    "AuthorizationResult",
    "Authorizer",
    "Claim",
    "ClaimMap",
    "ClientIdMetadata",
    "ColumnMaskStrategy",
    "ContextProvider",
    "Decision",
    "DecisionEvent",
    "DefaultClientContextProvider",
    "DefaultServerContextProvider",
    "EnforcementPoint",
    "Enforcer",
    "EnricherSpec",
    "EnrichmentEvent",
    "EnrichmentOutcome",
    "FastMCPAuthZMiddleware",
    "HealthCheckResult",
    "InvalidationEvent",
    "JwtVerification",
    "LLMAttributeEnricher",
    "LangChainAgentAuthZMiddleware",
    "LoggingHook",
    "OAuthClientCredentials",
    "Obligation",
    "ObligationContext",
    "ObligationsAndAdviceConfig",
    "OpenTelemetryHook",
    "PdpClient",
    "PdpConnection",
    "PdpDecision",
    "PdpEndpoints",
    "PdpRequestError",
    "PdpRequestEvent",
    "PdpResponseEvent",
    "PermittedNames",
    "PostInvocationContext",
    "PostInvocationStrategy",
    "RarMapping",
    "RecordFilterStrategy",
    "RetrievalConfig",
    "SignalRejected",
    "SsfReceiver",
    "TokenVerificationError",
    "authorized_adk_agent",
    "authorized_claude_options",
    "authorized_fastmcp_server",
    "authorized_mcp_tools",
    "authorized_openai_agent",
    "authorized_strands_agent",
    "authorized_vectorstore",
    "authz_context",
    "configure_authz_decorator",
    "create_authorized_agent",
    "create_authorized_deep_agent",
    "decode_bearer_jwt_unverified",
    "default_resource",
    "indirect_injection_enricher",
    "intent_enricher",
    "pii_enricher",
    "prompt_injection_enricher",
    "protected_tool",
    "standard_tool_enforcement",
    "toxicity_enricher",
    "verify_access_token",
    "verify_audit_trail",
]


def __getattr__(name: str) -> Any:
    """Import an adapter's entry point on first use.

    Args:
        name (str): The attribute asked for.

    Returns:
        Any: The adapter's entry point.

    Raises:
        ImportError: The adapter's extra is not installed (the message names it).
        AttributeError: ``name`` is not an export of this package.
    """
    module = _ADAPTER_NAMES.get(name)
    if module is None:
        raise AttributeError(f"module 'axiomatics_ai' has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_ADAPTER_NAMES})
