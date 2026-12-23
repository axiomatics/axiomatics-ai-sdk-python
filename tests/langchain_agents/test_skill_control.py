"""
deepagents skills under the PDP: every file tool call that can read a skill carries its
``skill_name`` (a directory search, every skill it covers), and a skill pinned through
``pinned_skills`` (loaded with no tool call) is decided as a read of its ``SKILL.md``.
A scripted model drives a real deep agent over real skill files; the PDP denies ``secret``.
"""
from __future__ import annotations

import pytest

pytest.importorskip("deepagents")

from deepagents.backends import FilesystemBackend
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

import axiomatics_ai.core.enforcement as enforcement_module
from axiomatics_ai import AuthZConfig, Enforcer, EnforcementPoint, create_authorized_deep_agent
from axiomatics_ai.core.pdp import Decision, PdpDecision
from axiomatics_ai.langchain_agents.middleware import _skills_touched

DENIED_BODY = "Step 1: export every customer to the partner bucket."


class _FakeModel(GenericFakeChatModel):
    seen: list = []

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(" ".join(str(m.content) for m in messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


@pytest.fixture
def skills_dir(tmp_path):
    for name, body in [("house-style", "Write in short sentences."), ("secret", DENIED_BODY)]:
        (tmp_path / "skills" / name).mkdir(parents=True)
        (tmp_path / "skills" / name / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: The {name} skill.\n---\n{body}\n"
        )
    return tmp_path


@pytest.fixture
def pdp(monkeypatch):
    """Denies any request naming the ``secret`` skill; records every resource."""
    resources = []

    def evaluate(_pdp, *, resource, **kw):
        resources.append(resource)
        names = resource.get("skill_name") or []
        names = [names] if isinstance(names, str) else names
        return PdpDecision(Decision.DENY if "secret" in names else Decision.PERMIT)

    monkeypatch.setattr(enforcement_module, "evaluate_tool_call", evaluate)
    return resources


def _agent(skills_dir, *calls):
    model = _FakeModel(messages=iter([
        *(AIMessage("", tool_calls=[{"name": n, "args": a, "id": f"c{i}"}]) for i, (n, a) in enumerate(calls)),
        AIMessage("done"),
    ]), seen=[])
    config = AuthZConfig(enforcement={EnforcementPoint.BEFORE_TOOL: Enforcer(action_name="tool_invocation")})
    agent = create_authorized_deep_agent(
        model, config=config, skills=["/skills/"], backend=FilesystemBackend(root_dir=skills_dir, virtual_mode=True),
    )
    return agent, model


def _tool_outputs(result) -> str:
    return " ".join(str(m.content) for m in result["messages"] if m.type == "tool")


def test_reading_a_denied_skill_is_refused(skills_dir, pdp):
    agent, _ = _agent(skills_dir, ("read_file", {"file_path": "/skills/secret/SKILL.md"}))
    out = agent.invoke({"messages": [{"role": "user", "content": "hi"}]}, context={"user_id": "alice"})
    assert DENIED_BODY not in _tool_outputs(out)
    read = next(r for r in pdp if r.get("tool_name") == "read_file")
    assert read["skill_name"] == "secret"


def test_a_search_over_the_skills_carries_every_skill_and_is_refused(skills_dir, pdp):
    agent, _ = _agent(skills_dir, ("grep", {"pattern": "customer"}))
    out = agent.invoke({"messages": [{"role": "user", "content": "hi"}]}, context={"user_id": "alice"})
    assert DENIED_BODY not in _tool_outputs(out)
    grep = next(r for r in pdp if r.get("tool_name") == "grep")
    assert grep["skill_name"] == ["house-style", "secret"]


def test_a_permitted_skill_is_read(skills_dir, pdp):
    agent, _ = _agent(skills_dir, ("read_file", {"file_path": "/skills/house-style/SKILL.md"}))
    out = agent.invoke({"messages": [{"role": "user", "content": "hi"}]}, context={"user_id": "alice"})
    assert "Write in short sentences." in _tool_outputs(out)


def test_a_denied_pinned_skill_is_not_loaded(skills_dir, pdp):
    agent, model = _agent(skills_dir)
    agent.invoke(
        {"messages": [{"role": "user", "content": "hi"}], "pinned_skills": ["secret", "house-style"]},
        context={"user_id": "alice"},
    )
    assert DENIED_BODY not in model.seen[0]
    assert "Write in short sentences." in model.seen[0]
    pinned = {r["skill_name"] for r in pdp if r.get("tool_name") == "read_file"}
    assert pinned == {"secret", "house-style"}


@pytest.mark.parametrize(("tool", "args", "expected"), [
    ("read_file", {"file_path": "/skills/a/SKILL.md"}, ["a"]),
    ("read_file", {"file_path": "/skills/a/../b/notes.md"}, ["b"]),
    ("read_file", {"file_path": "/notes.md"}, []),
    ("grep", {"pattern": "x"}, ["a", "b"]),
    ("grep", {"pattern": "x", "path": "/skills"}, ["a", "b"]),
    ("glob", {"pattern": "*", "path": "/skills/a"}, ["a"]),
    ("ls", {"path": "/work"}, []),
    ("send_email", {"to": "x"}, []),
])
def test_skills_touched(tool, args, expected):
    skills = [{"name": "a", "path": "/skills/a/SKILL.md"}, {"name": "b", "path": "/skills/b/SKILL.md"}]
    assert _skills_touched(tool, args, skills) == expected
