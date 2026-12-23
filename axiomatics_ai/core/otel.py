"""``OpenTelemetryHook``: one OpenTelemetry span per authorization decision.

A hook (observe-only): each ``DecisionEvent`` becomes a span named ``authz <point>``, in the
trace that is current where the decision was made (the agent's, the tool call's), lasting
``duration_ms``. Needs ``opentelemetry-api`` (the ``otel`` extra); the app configures the SDK
and the exporter as usual.

To carry the trace to the PDP too, give ``PdpConnection`` an ``http_client`` whose request
hook injects ``traceparent`` (e.g. ``opentelemetry-instrumentation-httpx``).
"""
from __future__ import annotations

from typing import Any

from axiomatics_ai._extras import requires_extra
from axiomatics_ai.core.hooks import AuthZHook, DecisionEvent


class OpenTelemetryHook(AuthZHook):
    """Record every decision as an OpenTelemetry span.

    Span attributes: ``axiomatics.surface``, ``axiomatics.enforcement_point``,
    ``axiomatics.decision``, ``axiomatics.cached``, ``axiomatics.shadow``,
    ``axiomatics.correlation_id``, ``axiomatics.acting_agent``, and the resource attributes named
    in ``resource_attributes`` (``axiomatics.resource.<name>``). Subject, environment and tool
    arguments are left out: they can hold personal data.

    Args:
        tracer_provider (TracerProvider, optional): Where the spans go; the global provider by
            default.
        resource_attributes (tuple[str, ...]): The resource attributes copied to the span.

    Raises:
        ImportError: ``opentelemetry-api`` is not installed.
    """

    def __init__(self, *, tracer_provider: Any = None, resource_attributes: tuple[str, ...] = ("tool_name",)) -> None:
        with requires_extra("otel", "OpenTelemetryHook"):
            from opentelemetry import trace
        self._tracer = trace.get_tracer("axiomatics_ai", tracer_provider=tracer_provider)
        self._resource_attributes = resource_attributes

    def on_decision(self, event: DecisionEvent) -> None:
        """Record the decision as a span that ended when it was made."""
        end_ns = int(event.timestamp * 1e9)
        start_ns = end_ns - int((event.duration_ms or 0) * 1e6)
        span = self._tracer.start_span(f"authz {event.enforcement_point}", start_time=start_ns)
        span.set_attributes(self._attributes(event))
        span.end(end_time=end_ns)

    def _attributes(self, event: DecisionEvent) -> dict[str, Any]:
        attributes: dict[str, Any] = {
            "axiomatics.surface": event.surface,
            "axiomatics.enforcement_point": event.enforcement_point,
            "axiomatics.decision": event.decision,
            "axiomatics.cached": event.cached,
            "axiomatics.shadow": event.shadow,
        }
        if event.correlation_id:
            attributes["axiomatics.correlation_id"] = event.correlation_id
        if event.acting_agent:
            attributes["axiomatics.acting_agent"] = event.acting_agent
        if isinstance(event.resource, dict):
            for name in self._resource_attributes:
                value = event.resource.get(name)
                if isinstance(value, (str, bool, int, float)):
                    attributes[f"axiomatics.resource.{name}"] = value
        return attributes
