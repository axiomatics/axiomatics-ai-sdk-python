"""Unit tests for compute_filter orchestration (fake provider + fake ADS)."""
from __future__ import annotations

from langchain_core.embeddings import FakeEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore

from axiomatics_ai.core.config import AuthZConfig
from axiomatics_ai.rag.filtering import compute_filter
from tests.rag.conftest import BET_DENY_ALL, BET_DEPT_OR_PUBLIC, BET_PERMIT_ALL
from axiomatics_ai import AuthZHook, PdpConnection, RetrievalConfig


class _Provider:
    def get_subject(self, ctx):
        return {"user_id": ctx["user_id"], "department": ctx["department"]}

    def get_action(self, name, ctx):
        return {"name": name}

    def get_environment(self, ctx):
        return {"session_id": ctx.get("session_id")} if ctx.get("session_id") else {}


class _Pdp:
    def __init__(self, bet):
        self.bet = bet
        self.provided = None

    def partial_evaluation(self, *, provided_attributes):
        self.provided = provided_attributes
        return self.bet


def _store():
    return InMemoryVectorStore(FakeEmbeddings(size=8))


def _run(bet, config=None, ctx=None):
    ads = _Pdp(bet)
    outcome = compute_filter(
        vectorstore=_store(),
        provider=_Provider(),
        context=ctx or {"user_id": "u1", "department": "engineering"},
        config=config or AuthZConfig(retrieval=RetrievalConfig()),
        pdp=ads,
    )
    return outcome, ads


def test_permit_all_no_filter():
    outcome, _ = _run(BET_PERMIT_ALL)
    assert outcome.deny_all is False
    assert outcome.filter_kwargs is None


def test_deny_all():
    outcome, _ = _run(BET_DENY_ALL)
    assert outcome.deny_all is True


def test_constraint_produces_filter_kwargs():
    outcome, _ = _run(BET_DEPT_OR_PUBLIC)
    assert outcome.deny_all is False
    assert callable(outcome.filter_kwargs["filter"])  # in-memory predicate


def test_provided_attributes_include_subject_action_and_environment():
    _outcome, ads = _run(BET_PERMIT_ALL, ctx={"user_id": "u1", "department": "eng", "session_id": "s9"})
    assert {"attribute": "user_id", "values": ["u1"]} in ads.provided
    assert {"attribute": "department", "values": ["eng"]} in ads.provided
    assert {"attribute": "name", "values": ["retrieval"]} in ads.provided  # default retrieval action
    assert {"attribute": "session_id", "values": ["s9"]} in ads.provided


def test_custom_retrieval_action_name():
    _outcome, ads = _run(BET_PERMIT_ALL, config=AuthZConfig(retrieval=RetrievalConfig(action_name="doc_read")))
    assert {"attribute": "name", "values": ["doc_read"]} in ads.provided


def test_ads_unreachable_fails_closed():
    outcome, _ = _run(None, config=AuthZConfig(connection=PdpConnection(fail_open=False), retrieval=RetrievalConfig()))
    assert outcome.deny_all is True


def test_ads_unreachable_fail_open():
    outcome, _ = _run(None, config=AuthZConfig(connection=PdpConnection(fail_open=True), retrieval=RetrievalConfig()))
    assert outcome.deny_all is False
    assert outcome.filter_kwargs is None


class TestShadow:
    """Shadow mode: the filter is computed and logged; the search runs unfiltered."""

    @staticmethod
    def _shadowed(bet, **config):
        events = []

        class Recorder(AuthZHook):
            def on_decision(self, event):
                events.append(event)

        outcome, _ = _run(bet, config=AuthZConfig(hooks=[Recorder()], **config))
        return outcome, events

    def test_a_deny_all_searches_everything_and_is_logged(self):
        outcome, (event,) = self._shadowed(BET_DENY_ALL, retrieval=RetrievalConfig(), mode="shadow")
        assert (outcome.deny_all, outcome.filter_kwargs) == (False, None)
        assert (event.decision, event.shadow) == ("deny_all", True)

    def test_a_filter_is_logged_not_applied(self):
        outcome, (event,) = self._shadowed(BET_DEPT_OR_PUBLIC, retrieval=RetrievalConfig(mode="shadow"))
        assert outcome.filter_kwargs is None
        assert (event.decision, event.shadow) == ("filtered", True)

    def test_retrieval_can_be_enforced_while_the_rest_is_shadowed(self):
        outcome, (event,) = self._shadowed(BET_DENY_ALL, retrieval=RetrievalConfig(mode="enforce"), mode="shadow")
        assert outcome.deny_all is True
        assert event.shadow is False
