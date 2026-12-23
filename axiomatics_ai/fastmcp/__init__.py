"""Server-side authorization for FastMCP servers.

``FastMCPAuthZMiddleware`` enforces tool visibility, invocation (with human approval by
elicitation) and post-invocation on an MCP server; ``authorized_fastmcp_server`` adds it
to a server.
"""
from axiomatics_ai._extras import requires_extra

with requires_extra("fastmcp", "axiomatics_ai.fastmcp"):
    from axiomatics_ai.fastmcp.fastmcp_middleware import FastMCPAuthZMiddleware
    from axiomatics_ai.fastmcp.wrap import authorized_fastmcp_server

__all__ = [
    "FastMCPAuthZMiddleware",
    "authorized_fastmcp_server",
]
