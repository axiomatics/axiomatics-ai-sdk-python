"""Each adapter reads a tool's definition (name, description, input schema) as its framework
shows it to the model, for ``tool_definition_hash``."""
from __future__ import annotations

from types import SimpleNamespace

SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}


def test_langchain_reads_what_the_model_is_sent():
    from langchain_core.tools import tool

    from axiomatics_ai.langchain_agents.middleware import _tool_definition

    @tool
    def weather(city: str) -> str:
        """Get the weather."""
        return city

    name, description, schema = _tool_definition(weather)
    assert (name, description) == ("weather", "Get the weather.")
    assert schema["properties"]["city"]["type"] == "string"


def test_strands_reads_the_tool_spec():
    from axiomatics_ai.strands.authz import _registry_definitions

    tool = SimpleNamespace(tool_spec={"name": "weather", "description": "Get the weather.", "inputSchema": {"json": SCHEMA}})
    agent = SimpleNamespace(tool_registry=SimpleNamespace(registry={"weather": tool}, dynamic_tools={}))
    assert _registry_definitions(agent) == [("weather", "Get the weather.", SCHEMA)]


def test_adk_reads_the_function_declaration():
    from google.adk.tools import FunctionTool

    from axiomatics_ai.google_adk.authz import _tool_definition

    def weather(city: str) -> str:
        """Get the weather."""
        return city

    name, description, schema = _tool_definition(FunctionTool(weather))
    assert (name, description) == ("weather", "Get the weather.")
    assert "city" in str(schema)


def test_openai_reads_the_params_schema():
    from agents import function_tool

    from axiomatics_ai.openai_agents.authz import _tool_definition

    @function_tool
    def weather(city: str) -> str:
        """Get the weather."""
        return city

    name, description, schema = _tool_definition(weather)
    assert (name, description) == ("weather", "Get the weather.")
    assert schema["properties"]["city"]["type"] == "string"
