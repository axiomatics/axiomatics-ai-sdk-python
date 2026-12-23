"""
Human approval on the FastMCP server path: with no approver configured, a tool call the
policy wants approved asks the MCP client's user (approve / reject): by elicitation on MCP
2025-11-25 and earlier, with an InputRequiredResult the client answers by calling again on
2026-07-28. Every test runs on both (the ``mode`` fixture). The client must support
elicitation; one that doesn't is a deny. In-memory client; PDP stubbed.
"""
from __future__ import annotations

import asyncio
import json
import secrets

import jwt
import pytest
from fastmcp import Client, FastMCP
from fastmcp.client.elicitation import ElicitResult

import axiomatics_ai.core.enforcement as enforcement_module
import axiomatics_ai.fastmcp.fastmcp_middleware as fmw_module
from axiomatics_ai import AuthZConfig, standard_tool_enforcement
from axiomatics_ai.core.pdp import ApprovalConfig, ApprovalDecision, ObligationsAndAdviceConfig
from axiomatics_ai.fastmcp import FastMCPAuthZMiddleware
from tests.approval_fakes import ApprovalPdp, DecisionRecorder

# A throwaway signing key for the demo token (the server reads it without verifying).
_SECRET = secrets.token_hex(32)


@pytest.fixture(params=["legacy", "2026-07-28"])
def mode(request):
    """The client's protocol era: the initialize handshake (2025-11-25), or 2026-07-28."""
    return request.param


@pytest.fixture
def pdp(monkeypatch):
    fake = ApprovalPdp()
    monkeypatch.setattr(enforcement_module, "evaluate_tool_call", fake)
    token = jwt.encode({"username": "alice"}, _SECRET, algorithm="HS256")
    monkeypatch.setattr(fmw_module, "get_http_headers", lambda **kw: {"authorization": f"Bearer {token}"})
    return fake


def _server(approver=None, recorder=None) -> FastMCP:
    mcp = FastMCP("payments")

    @mcp.tool
    def pay_invoice(invoice_id: str) -> str:
        return f"paid {invoice_id}"

    mcp.add_middleware(FastMCPAuthZMiddleware(AuthZConfig(
        enforcement=standard_tool_enforcement(visibility=False, post_invocation=False),
        obligations_and_advice=ObligationsAndAdviceConfig(approval=ApprovalConfig(approver=approver)),
        hooks=[recorder] if recorder else [],
    )))
    return mcp


def _call(mcp, answer="__no_handler__", mode="legacy", arguments=None):
    """Call pay_invoice; the client answers the elicitation with ``answer``. Returns the
    tool's text, or the error message, and the prompts the client was shown."""
    prompts: list[str] = []

    async def handler(message, response_type, params, context):
        prompts.append(message)
        return answer

    async def main():
        kwargs = {} if answer == "__no_handler__" else {"elicitation_handler": handler}
        async with Client(mcp, mode=mode, **kwargs) as client:
            try:
                result = await client.call_tool("pay_invoice", arguments or {"invoice_id": "INV-43"})
                return result.content[0].text
            except Exception as exc:  # the ToolError the middleware raises on deny
                return f"error: {exc}"
    return asyncio.run(main()), prompts


def test_approve_by_elicitation(pdp, mode):
    recorder = DecisionRecorder()
    text, prompts = _call(_server(recorder=recorder), "approve", mode)
    assert text == "paid INV-43"
    assert "pay_invoice" in prompts[0]
    assert "Payments over 100 need approval" in prompts[0]
    assert pdp.environments[-1] == {"approval_granted": True}
    assert recorder.decisions == ["approval_required", "approved", "permit"]


@pytest.mark.parametrize("answer", ["reject", ElicitResult(action="decline"), ElicitResult(action="cancel")])
def test_reject_decline_or_cancel_denies(pdp, answer, mode):
    recorder = DecisionRecorder()
    text, _ = _call(_server(recorder=recorder), answer, mode)
    assert text == "error: 'pay_invoice' was not approved, so it did not run."
    assert recorder.decisions == ["approval_required", "rejected", "deny"]
    assert recorder.events[1].detail["source"] == "interrupt"     # a human answered


def test_client_without_elicitation_support_denies(pdp):
    recorder = DecisionRecorder()
    text, _ = _call(_server(recorder=recorder), mode="legacy")
    assert text == "error: 'pay_invoice' was not approved, so it did not run."
    rejected = recorder.events[-2]
    assert rejected.detail["note"] == "the client could not be asked (elicitation)"
    # Nobody was asked: logged like a missing approver, not like a human's rejection.
    assert rejected.detail["source"] == "none"
    assert recorder.decisions[-1] == "deny"


def test_modern_client_without_elicitation_support_cannot_run_the_tool(pdp):
    # The client gets the InputRequiredResult and can't answer it: the tool never runs.
    recorder = DecisionRecorder()
    text, _ = _call(_server(recorder=recorder), mode="2026-07-28")
    assert text.startswith("error:")
    assert recorder.decisions == ["approval_required"]


def test_an_approver_answers_without_eliciting(pdp, mode):
    text, prompts = _call(_server(approver=lambda r: ApprovalDecision(True)), "reject", mode)
    assert text == "paid INV-43"
    assert prompts == []


def test_elicitation_does_not_ask_the_pdp_again(pdp, monkeypatch, mode):
    monkeypatch.setattr(AuthZConfig, "build_cache", lambda self: None)   # every check is a PDP call
    recorder = DecisionRecorder()
    text, _ = _call(_server(recorder=recorder), "approve", mode)
    assert text == "paid INV-43"
    assert pdp.environments == [{}, {"approval_granted": True}]
    assert len({e.correlation_id for e in recorder.events}) == 1


# ── MCP 2026-07-28: the answer comes back with the client's next call ─────────────


def _modern_call_with(mcp, input_responses, request_state):
    """One raw tools/call round carrying the given answer and echoed state (no client driver)."""
    async def main():
        async with Client(mcp, mode="2026-07-28") as client:
            return await client.session.call_tool(
                "pay_invoice", {"invoice_id": "INV-43"},
                input_responses=input_responses, request_state=request_state, allow_input_required=True,
            )
    return asyncio.run(main())


def test_modern_answer_without_the_servers_state_is_not_taken(pdp):
    # A client that sends an "approve" it was never asked for (no sealed state) is asked again.
    import mcp_types

    approve = {"axiomatics_approval": mcp_types.ElicitResult(action="accept", content={"value": "approve"})}
    result = _modern_call_with(_server(), approve, None)
    assert isinstance(result, mcp_types.InputRequiredResult)
    assert "axiomatics_approval" in result.input_requests


def test_modern_approval_is_bound_to_the_arguments_it_was_given_for(pdp):
    # The fingerprint in the sealed state names the call: a different invoice is a new call.
    fp = fmw_module._call_fingerprint
    first = fp("pay_invoice", {"invoice_id": "INV-43"})
    same_call_again = fp("pay_invoice", {"invoice_id": "INV-43"})
    other_invoice = fp("pay_invoice", {"invoice_id": "INV-44"})
    assert first == same_call_again
    assert first != other_invoice

    class _Ctx:
        input_responses = {"axiomatics_approval": ElicitResult(action="accept", content={"value": "approve"})}
        request_state = json.dumps({"approval_for": fp("pay_invoice", {"invoice_id": "INV-43"})})

    assert fmw_module._approval_from_input_responses(_Ctx(), fp("pay_invoice", {"invoice_id": "INV-43"})).approved
    assert fmw_module._approval_from_input_responses(_Ctx(), fp("pay_invoice", {"invoice_id": "INV-44"})) is None
