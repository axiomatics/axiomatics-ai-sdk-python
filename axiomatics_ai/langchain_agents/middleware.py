"""``LangChainAgentAuthZMiddleware``: LangChain agent middleware enforcing a PDP's decisions.

The content guards and tool visibility hook the model call; tool invocation (with human
approval through LangGraph's ``interrupt()``) and post-invocation hook the tool call.
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import posixpath
from typing import Any
from collections.abc import Awaitable, Callable

from langchain.agents.middleware import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
    ToolCallRequest,
)
from langchain.agents.middleware.types import ToolMessage
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.types import Command, interrupt

from axiomatics_ai.core.authz_helpers import resolve_authz_context
from axiomatics_ai.core.config import (
    BLOCKED_PROMPT_PLACEHOLDER,
    AuthZConfig,
    ContextProvider,
    DefaultClientContextProvider,
    EnforcementPoint,
    require_config,
)
from axiomatics_ai.core.enforcement import (
    EnforcementResult,
    ToolCallDecision,
    authorized_call,
    authorized_tool_invocation,
    authorized_tools,
    denial_message,
    guard_content,
    post_process_tool_output,
)
from axiomatics_ai.core.pdp import ApprovalDecision, ApprovalRequest
from axiomatics_ai.core.post_invocation import PostInvocationContext
from axiomatics_ai.core.tool_definitions import definition_attribute, definition_hashes
from axiomatics_ai.core.records_helpers import is_content_blocks

logger = logging.getLogger(__name__)


def _ask_through_interrupt(request: ApprovalRequest) -> ApprovalDecision:
    """Pause the graph for a human's approval with LangGraph's ``interrupt()``.

    It needs the agent to have a checkpointer. The first time, this raises ``GraphInterrupt``
    and the run returns with ``__interrupt__`` carrying ``request.to_payload()``; the app
    resumes with ``Command(resume={"approved": True, ...})``, the node runs again, and here the
    answer is returned.
    """
    return ApprovalDecision.from_answer(interrupt(request.to_payload()))


# Marks the refusal answering a blocked prompt, so later turns can find that prompt.
_BLOCKED_PROMPT_MARK = "axiomatics_blocked_prompt"


def _user_prompt(request: ModelRequest) -> str | None:
    """Get the user's new text for a BEFORE_MODEL guard, or None if this is not a fresh user turn.

    The new text is every ``HumanMessage`` since the last other message, joined: an app can
    add several, and each one reaches the model. None when the last message is not a
    ``HumanMessage`` (a continuation after a tool result). Only text counts: reasoning and
    other content blocks are excluded by ``.text``.
    """
    texts = []
    for message in reversed(getattr(request, "messages", None) or []):
        if getattr(message, "type", None) != "human":
            break
        texts.append((message.text or "").strip())
    text = "\n\n".join(t for t in reversed(texts) if t)
    return text or None


def _without_blocked_prompts(request: ModelRequest) -> ModelRequest:
    """Replace each user message a BEFORE_MODEL refusal answered with a placeholder.

    A blocked prompt stays in the agent's state (the checkpointer keeps it); without this, the
    model would read it on the user's next turn.
    """
    messages = getattr(request, "messages", None) or []
    cleaned = list(messages)
    for i, message in enumerate(messages):
        if getattr(message, "type", None) != "ai" or not message.response_metadata.get(_BLOCKED_PROMPT_MARK):
            continue
        j = i - 1
        while j >= 0 and getattr(messages[j], "type", None) == "human":
            cleaned[j] = HumanMessage(content=BLOCKED_PROMPT_PLACEHOLDER, id=messages[j].id)
            j -= 1
    if all(a is b for a, b in zip(cleaned, messages, strict=True)):
        return request
    return request.override(messages=cleaned)


def _state_value(request: Any, key: str) -> Any:
    state = getattr(request, "state", None) or {}
    return state.get(key) if isinstance(state, dict) else getattr(state, key, None)


def _user_messages(request: ToolCallRequest) -> list[str]:
    """Get the user's own messages in the agent state, oldest first, for intent classification.

    Only ``HumanMessage`` s count; tool results and assistant turns are skipped, so injected
    tool output can't shape the intent.
    """
    state = getattr(request, "state", None) or {}
    messages = state.get("messages", []) if isinstance(state, dict) else getattr(state, "messages", [])
    return [m.text for m in messages or [] if getattr(m, "type", None) == "human" and m.text]


def _tool_name(tool: Any) -> str:
    return tool["name"] if isinstance(tool, dict) else tool.name


def _tool_definition(tool: Any) -> tuple[str, str | None, Any]:
    """A tool's name, description and input schema, as the model is shown them."""
    function = convert_to_openai_tool(tool).get("function", {})
    return function.get("name", _tool_name(tool)), function.get("description"), function.get("parameters")


# deepagents' tools that search a directory; no path means the whole filesystem.
_DIRECTORY_TOOLS = frozenset({"ls", "glob", "grep"})


def _skills_touched(tool_name: str, args: dict, skills: list) -> list[str]:
    """The deepagents skills a file tool call can read.

    The skill a file is in, or every skill in (or below) a searched directory.
    """
    if tool_name in _DIRECTORY_TOOLS:
        path = args.get("path") or "/"
    elif isinstance(args.get("file_path"), str):
        path = args["file_path"]
    else:
        return []
    path = posixpath.normpath("/" + path.lstrip("/"))
    touched = []
    for skill in skills:
        directory = posixpath.dirname(posixpath.normpath(skill.get("path", "")))
        inside_skill = path == directory or path.startswith(directory + "/")
        covers_skill = tool_name in _DIRECTORY_TOOLS and (path == "/" or directory.startswith(path + "/"))
        if inside_skill or covers_skill:
            touched.append(skill["name"])
    return sorted(touched)


def _skill_attribute(names: list[str], attribute: str) -> dict:
    if not names:
        return {}
    return {attribute: names[0] if len(names) == 1 else names}


def _answer_text(response: ModelResponse) -> str | None:
    """Get the model's text for an AFTER_MODEL guard, or None if it wrote none.

    Text sent alongside a tool call counts: it reaches the user too. Reasoning/thinking and
    tool-call args are excluded by ``.text``.
    """
    messages = getattr(response, "result", None) or []
    text = "".join((m.text or "") for m in messages if getattr(m, "type", None) == "ai").strip()
    return text or None


def _refusal_response(reason: str) -> ModelResponse:
    return ModelResponse(result=[AIMessage(content=reason, response_metadata={_BLOCKED_PROMPT_MARK: True})])


def _withheld_answer(response: ModelResponse, reason: str) -> ModelResponse:
    """Replace a response's text with ``reason``, keeping its tool calls.

    Only the text is withheld; each call is still authorized at BEFORE_TOOL.
    """
    messages = getattr(response, "result", None) or []
    tool_calls = [
        call for m in messages if getattr(m, "type", None) == "ai"
        for call in (getattr(m, "tool_calls", None) or [])
    ]
    return ModelResponse(result=[AIMessage(content=reason, tool_calls=tool_calls)])


class LangChainAgentAuthZMiddleware(AgentMiddleware):
    """LangChain agent middleware enforcing authorization through a PDP.

    - ``wrap_model_call`` / ``awrap_model_call``: ``BEFORE_MODEL`` guards the user's new
      messages (a block returns a refusal and the model is never called; on later turns the
      model sees a placeholder in place of the blocked messages); ``TOOL_VISIBILITY`` filters the
      tool list on every model turn (one batched request); ``AFTER_MODEL`` guards the model's
      text, including text sent alongside a tool call (a block replaces the text and keeps the
      tool call).
    - ``wrap_tool_call`` / ``awrap_tool_call``: ``BEFORE_TOOL`` checks each call with its
      arguments (and asks for human approval when the policy requires it, pausing with
      LangGraph's ``interrupt()``); ``AFTER_TOOL`` runs the post-invocation strategy on the
      result.

    Streamed tokens reach the user before the answer is checked. Decisions are cached for the
    configured TTL. Identity comes from the runtime context (``agent.invoke(..., context=...)``)
    through the config's context provider (``DefaultClientContextProvider`` by default).

    Args:
        config (AuthZConfig): What to enforce and where the PDP is.
        acting_agent (str, optional): The agent this middleware runs in, sent as the subject's
            ``config.attribute_names.acting_agent``. The factories pass the agent's ``name``
            and each deepagents sub-agent's.
    """

    _SURFACE = "langchain_agents"

    def __init__(self, config: AuthZConfig, *, acting_agent: str | None = None):
        self.config = require_config(config, "LangChainAgentAuthZMiddleware")
        self.acting_agent = acting_agent
        # Tools whose output isn't post-processed: deepagents' ``task`` when every sub-agent
        # is authorized (set by create_authorized_deep_agent).
        self._unchecked_output_tools: frozenset[str] = frozenset()
        self._provider: ContextProvider = self.config.context_provider or DefaultClientContextProvider()
        self._ads = self.config.build_pdp_client()
        self._cache = self.config.build_cache()

    # ── before_model: pinned skills (deepagents) ──────────────────────────────

    def before_model(self, state: Any, runtime: Any) -> dict | None:
        """Drop the deepagents skills pinned in ``pinned_skills`` that the policy denies.

        A pinned skill is loaded into the conversation with no tool call, so it is decided
        here, as a ``read_file`` of its ``SKILL.md`` with its ``skill_name``: the request a
        model's own read of it sends.
        """
        names = state.get("pinned_skills") if isinstance(state, dict) else None
        if not names or not self.config.enforces(EnforcementPoint.BEFORE_TOOL):
            return None
        from langgraph.types import Overwrite

        skills = {s["name"]: s for s in state.get("skills_metadata") or []}
        permitted = [n for n in names if n in skills and self._may_pin(skills[n], runtime.context)]
        if permitted == list(names):
            return None
        logger.info("Pinned skills denied by the policy: %s", sorted(set(names) - set(permitted)))
        return {"pinned_skills": Overwrite(permitted)}

    async def abefore_model(self, state: Any, runtime: Any) -> dict | None:
        """Async ``before_model``; the PDP calls run on a worker thread."""
        return await asyncio.to_thread(self.before_model, state, runtime)

    def _may_pin(self, skill: dict, run_context: Any) -> bool:
        ctx = self._resolve(run_context)
        args = {"file_path": skill["path"]}
        resource = {
            **self._provider.get_resource(
                "read_file", run_context, args=args, resource_name_attribute=self.config.attribute_names.tool,
            ),
            self.config.attribute_names.skill: skill["name"],
        }
        return authorized_call(
            pdp=self._ads, cache=self._cache, config=self.config, surface=self._SURFACE,
            subject=ctx.subject,
            action=self._provider.get_action(self.config.enforcer(EnforcementPoint.BEFORE_TOOL).action_name, run_context),
            resource=resource, environment=ctx.environment,
        )

    # ── wrap_model_call: tool visibility ──────────────────────────────────────

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        # BEFORE_MODEL: guard the user prompt before it reaches the model.
        """Guard the prompt, filter the tool list, call the model, and guard its text.

        Args:
            request (ModelRequest): The model call.
            handler (Callable[[ModelRequest], ModelResponse]): Calls the model.

        Returns:
            ModelResponse: The model's response, a refusal (prompt blocked), or the response with
            its text withheld (answer blocked).
        """
        if self.config.enforces(EnforcementPoint.BEFORE_MODEL):
            request = _without_blocked_prompts(request)
            prompt = _user_prompt(request)
            if prompt is not None:
                result = self._guard_model_io(EnforcementPoint.BEFORE_MODEL, prompt, request.runtime.context)
                if result.is_block:
                    return _refusal_response(result.reason)

        # TOOL_VISIBILITY: filter the tool list for this model turn.
        if self.config.enforces(EnforcementPoint.TOOL_VISIBILITY):
            permitted = self._get_permitted_tools(request)
            request = request.override(tools=[t for t in request.tools if t.name in permitted])
        response = handler(request)

        # AFTER_MODEL: guard the model's text, including text sent alongside a tool call.
        if self.config.enforces(EnforcementPoint.AFTER_MODEL):
            answer = _answer_text(response)
            if answer is not None:
                result = self._guard_model_io(EnforcementPoint.AFTER_MODEL, answer, request.runtime.context)
                if result.is_block:
                    return _withheld_answer(response, result.reason)
        return response

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        """Async ``wrap_model_call``; the PDP calls run on a worker thread.

        Args:
            request (ModelRequest): The model call.
            handler (Callable[[ModelRequest], Awaitable[ModelResponse]]): Calls the model.

        Returns:
            ModelResponse: As for ``wrap_model_call``.
        """
        if self.config.enforces(EnforcementPoint.BEFORE_MODEL):
            request = _without_blocked_prompts(request)
            prompt = _user_prompt(request)
            if prompt is not None:
                result = await asyncio.to_thread(
                    self._guard_model_io, EnforcementPoint.BEFORE_MODEL, prompt, request.runtime.context
                )
                if result.is_block:
                    return _refusal_response(result.reason)

        if self.config.enforces(EnforcementPoint.TOOL_VISIBILITY):
            permitted = await asyncio.to_thread(self._get_permitted_tools, request)
            request = request.override(tools=[t for t in request.tools if t.name in permitted])
        response = await handler(request)

        if self.config.enforces(EnforcementPoint.AFTER_MODEL):
            answer = _answer_text(response)
            if answer is not None:
                result = await asyncio.to_thread(
                    self._guard_model_io, EnforcementPoint.AFTER_MODEL, answer, request.runtime.context
                )
                if result.is_block:
                    return _withheld_answer(response, result.reason)
        return response

    # ── Private: model-I/O content guards (BEFORE_MODEL / AFTER_MODEL) ─────────

    def _guard_model_io(self, point: EnforcementPoint, content: str, run_context: Any) -> EnforcementResult:
        """Run the shared ``guard_content`` for this middleware.

        Lets the four call sites (sync/async × before/after) pass just point, content and context.
        """
        return guard_content(
            config=self.config,
            pdp=self._ads,
            cache=self._cache,
            provider=self._provider,
            surface=self._SURFACE,
            point=point,
            content=content,
            run_context=run_context,
            acting_agent=self.acting_agent,
        )

    def _resolve(self, run_context: Any):
        return resolve_authz_context(
            self._provider, run_context,
            acting_agent=self.acting_agent, agent_attribute=self.config.attribute_names.acting_agent,
        )

    # ── wrap_tool_call: tool invocation + post-invocation ─────────────────────

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage],
    ) -> ToolMessage:
        """Authorize a tool call, run it, and post-process its result.

        Args:
            request (ToolCallRequest): The tool call.
            handler (Callable[[ToolCallRequest], ToolMessage]): Runs the tool.

        Returns:
            ToolMessage: The (filtered) result, or a message saying the call was denied or not
            approved.

        Raises:
            GraphInterrupt: The call needs a human's approval; the run pauses until the app
                resumes it with the answer.
        """
        if self.config.enforces(EnforcementPoint.BEFORE_TOOL):
            decision = self._check_call(request)
            if decision.pending is not None:
                decision = self._check_call(request, _ask_through_interrupt(decision.pending))
            if not decision.permitted:
                return self._denied_message(request, decision)
        result = handler(request)
        return self._apply_post_invocation(result, request)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage]],
    ) -> ToolMessage:
        """Async ``wrap_tool_call``; the PDP calls run on a worker thread.

        Args:
            request (ToolCallRequest): The tool call.
            handler (Callable[[ToolCallRequest], Awaitable[ToolMessage]]): Runs the tool.

        Returns:
            ToolMessage: As for ``wrap_tool_call``.

        Raises:
            GraphInterrupt: The call needs a human's approval.
        """
        if self.config.enforces(EnforcementPoint.BEFORE_TOOL):
            decision = await asyncio.to_thread(self._check_call, request)
            if decision.pending is not None:
                # interrupt() runs here, on the graph's own task, not in the worker thread.
                answer = _ask_through_interrupt(decision.pending)
                decision = await asyncio.to_thread(self._check_call, request, answer)
            if not decision.permitted:
                return self._denied_message(request, decision)
        result = await handler(request)
        return await asyncio.to_thread(self._apply_post_invocation, result, request)

    # ── Private: tool visibility ───────────────────────────────────────────────

    def _get_permitted_tools(self, request: ModelRequest) -> set[str]:
        ctx = self._resolve(request.runtime.context)
        enforcer = self.config.enforcer(EnforcementPoint.TOOL_VISIBILITY)
        action = self._provider.get_action(enforcer.action_name, request.runtime.context)
        return authorized_tools(
            pdp=self._ads,
            cache=self._cache,
            config=self.config,
            surface=self._SURFACE,
            subject=ctx.subject,
            action=action,
            tool_names=[_tool_name(t) for t in request.tools],
            environment=ctx.environment,
            definition_hashes=self._definition_hashes(request.tools),
        )

    def _definition_hashes(self, tools: list) -> dict[str, str | None] | None:
        if not self.config.attribute_names.tool_definition_hash:
            return None
        return definition_hashes(_tool_definition(t) for t in tools)

    # ── Private: tool invocation ───────────────────────────────────────────────

    def _check_call(self, request: ToolCallRequest, approval: ApprovalDecision | None = None) -> ToolCallDecision:
        ctx = self._resolve(request.runtime.context)
        tool_name = request.tool_call["name"]
        args = request.tool_call.get("args", {})
        enforcer = self.config.enforcer(EnforcementPoint.BEFORE_TOOL)
        action = self._provider.get_action(enforcer.action_name, request.runtime.context)
        resource = self._provider.get_resource(
            tool_name, request.runtime.context, args=args,
            resource_name_attribute=self.config.attribute_names.tool,
        )
        if getattr(request, "tool", None) is not None:
            resource = {**resource, **definition_attribute(self.config, *_tool_definition(request.tool))}
        skills = _state_value(request, "skills_metadata") or []
        if skills and isinstance(args, dict):
            resource = {**resource, **_skill_attribute(
                _skills_touched(tool_name, args, skills), self.config.attribute_names.skill,
            )}
        return authorized_tool_invocation(
            pdp=self._ads,
            cache=self._cache,
            config=self.config,
            surface=self._SURFACE,
            subject=ctx.subject,
            action=action,
            resource=resource,
            environment=ctx.environment,
            user_messages=_user_messages(request),
            approval=approval,
            can_interrupt=True,
            args=args,
            call_id=request.tool_call.get("id"),
        )

    def _denied_message(self, request: ToolCallRequest, decision: ToolCallDecision) -> ToolMessage:
        return ToolMessage(
            content=denial_message(request.tool_call.get("name", "unknown"), decision),
            tool_call_id=request.tool_call.get("id", ""),
            name=request.tool_call.get("name"),
        )

    # ── Private: post-invocation ───────────────────────────────────────────────

    def _apply_post_invocation(self, result: ToolMessage | Command, request: ToolCallRequest) -> ToolMessage | Command:
        enforcer = self.config.enforcer(EnforcementPoint.AFTER_TOOL)
        if enforcer is None or not enforcer.processes_output(request.tool_call.get("name", "")):
            return result
        if request.tool_call.get("name") in self._unchecked_output_tools:
            return result
        if isinstance(result, Command):
            return self._post_process_command(result, request, enforcer)
        if not isinstance(result, ToolMessage):
            return result
        return self._post_process_message(result, request, enforcer)

    def _post_process_command(self, result: Command, request: ToolCallRequest, enforcer: Any) -> Command:
        """Post-process the ToolMessages a state-updating tool (deepagents' ``task``) returns."""
        update = result.update
        messages = update.get("messages") if isinstance(update, dict) else None
        if not isinstance(messages, list):
            return result
        filtered = [
            self._post_process_message(m, request, enforcer) if isinstance(m, ToolMessage) else m
            for m in messages
        ]
        return dataclasses.replace(result, update={**update, "messages": filtered})

    def _post_process_message(self, result: ToolMessage, request: ToolCallRequest, enforcer: Any) -> ToolMessage:
        ctx = self._resolve(request.runtime.context)
        tool_name = request.tool_call.get("name", "")
        action_name = enforcer.action_overrides.get(tool_name, enforcer.action_name)
        action = self._provider.get_action(action_name, request.runtime.context)

        post_ctx = PostInvocationContext(
            pdp_client=self._ads,
            subject=ctx.subject,
            environment=ctx.environment,
            tool_name=tool_name,
            args=request.tool_call.get("args", {}),
            resource=self._provider.get_resource(
                tool_name, request.runtime.context, args=request.tool_call.get("args", {}),
                resource_name_attribute=self.config.attribute_names.tool,
            ),
            action=action,
            fail_open=self.config.connection.fail_open,
        )

        outcome = post_process_tool_output(
            result.content, enforcer=enforcer, post_ctx=post_ctx, config=self.config,
            surface=self._SURFACE,
        )
        if outcome.is_block:
            return ToolMessage(
                content=outcome.reason, tool_call_id=result.tool_call_id, name=result.name, status="error",
            )
        if outcome.content is None:
            return result
        new_content = outcome.content
        # Content blocks (an MCP tool's output) stay blocks; filtered records are serialized.
        if not isinstance(new_content, str) and not is_content_blocks(new_content):
            new_content = json.dumps(new_content)
        # The name is kept; the artifact is not: it can hold the unfiltered data.
        return ToolMessage(content=new_content, tool_call_id=result.tool_call_id, name=result.name)
