"""DecisionEvent.duration_ms and OpenTelemetryHook: one span per decision, in the current
trace, lasting as long as the enforcement step had taken."""
from __future__ import annotations

import time

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from axiomatics_ai import AuthZHook, OpenTelemetryHook
from axiomatics_ai.core.hooks import HookDispatcher


class _Recorder(AuthZHook):
    def __init__(self):
        self.events = []

    def on_decision(self, event):
        self.events.append(event)


def _decide(dispatcher, **kw):
    dispatcher.decision(
        surface="test", enforcement_point="before_tool", subject={"user_id": "alice", "agent_name": "main"},
        action={"name": "tool_invocation"}, resource={"tool_name": "send_email", "to": "bob@x.com"},
        decision="deny", environment={"session_id": "s1"}, **kw,
    )


class TestDuration:
    def test_is_the_time_since_the_step_began(self):
        rec = _Recorder()
        dispatcher = HookDispatcher([rec])
        with dispatcher.correlation():
            time.sleep(0.02)
            _decide(dispatcher)
        assert rec.events[0].duration_ms >= 20

    def test_an_inner_scope_does_not_restart_the_clock(self):
        rec = _Recorder()
        dispatcher = HookDispatcher([rec])
        with dispatcher.correlation():
            time.sleep(0.02)
            with dispatcher.correlation():
                _decide(dispatcher)
        assert rec.events[0].duration_ms >= 20

    def test_is_none_outside_a_step(self):
        rec = _Recorder()
        _decide(HookDispatcher([rec]))
        assert rec.events[0].duration_ms is None


@pytest.fixture
def spans():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider, exporter


def test_each_decision_is_a_span_in_the_current_trace(spans):
    provider, exporter = spans
    dispatcher = HookDispatcher([OpenTelemetryHook(tracer_provider=provider)], acting_agent_attribute="agent_name")
    with provider.get_tracer("app").start_as_current_span("agent turn") as parent, dispatcher.correlation():
        time.sleep(0.01)
        _decide(dispatcher)

    span = next(s for s in exporter.get_finished_spans() if s.name == "authz before_tool")
    assert span.parent.span_id == parent.get_span_context().span_id
    assert span.end_time - span.start_time >= 10_000_000
    assert dict(span.attributes) == {
        "axiomatics.surface": "test",
        "axiomatics.enforcement_point": "before_tool",
        "axiomatics.decision": "deny",
        "axiomatics.cached": False,
        "axiomatics.shadow": False,
        "axiomatics.correlation_id": span.attributes["axiomatics.correlation_id"],
        "axiomatics.acting_agent": "main",
        "axiomatics.resource.tool_name": "send_email",
    }


def test_arguments_subject_and_environment_stay_out(spans):
    provider, exporter = spans
    dispatcher = HookDispatcher([OpenTelemetryHook(tracer_provider=provider)])
    with dispatcher.correlation():
        _decide(dispatcher)
    text = str(dict(exporter.get_finished_spans()[0].attributes))
    assert "bob@x.com" not in text
    assert "alice" not in text
    assert "s1" not in text


def test_without_the_global_provider_it_is_a_no_op():
    # The API's default provider records nothing; the hook must not fail.
    assert isinstance(trace.get_tracer_provider(), trace.ProxyTracerProvider | trace.NoOpTracerProvider | TracerProvider)
    dispatcher = HookDispatcher([OpenTelemetryHook()])
    with dispatcher.correlation():
        _decide(dispatcher)
