"""
The public names: ``axiomatics_ai`` exports exactly ``core.__all__`` plus each adapter's entry
points; the adapters load on first use, and a missing extra says which one to install.
"""
from __future__ import annotations

import importlib
import subprocess
import sys

import pytest

import axiomatics_ai
import axiomatics_ai.core as core


def test_top_level_exports_the_core_names_and_the_adapter_entry_points():
    assert set(axiomatics_ai.__all__) == set(core.__all__) | set(axiomatics_ai._ADAPTER_NAMES)
    assert axiomatics_ai.__all__ == sorted(axiomatics_ai.__all__)
    assert core.__all__ == sorted(core.__all__)


def test_every_core_name_is_the_same_object_at_the_top_level():
    for name in core.__all__:
        assert getattr(axiomatics_ai, name) is getattr(core, name), name


@pytest.mark.parametrize("name", sorted(axiomatics_ai._ADAPTER_NAMES))
def test_every_adapter_name_resolves_to_its_subpackage(name):
    module = importlib.import_module(axiomatics_ai._ADAPTER_NAMES[name])
    assert getattr(axiomatics_ai, name) is getattr(module, name)
    assert name in module.__all__
    assert name in dir(axiomatics_ai)


def test_an_unknown_name_is_an_attribute_error():
    with pytest.raises(AttributeError, match="no_such_name"):
        axiomatics_ai.no_such_name  # noqa: B018


def test_importing_the_package_does_not_import_the_adapters():
    code = (
        "import sys, axiomatics_ai\n"
        "loaded = [m for m in ('axiomatics_ai.langchain_agents', 'axiomatics_ai.fastmcp', 'axiomatics_ai.rag',"
        " 'langchain', 'fastmcp') if m in sys.modules]\n"
        "print(loaded)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"


def test_a_missing_extra_names_it_on_first_use(monkeypatch):
    # "Not installed": the adapter's subpackage and its third-party dependency can't be imported.
    for name in [n for n in sys.modules if n == "strands" or n.startswith("strands.")]:
        monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setitem(sys.modules, "strands", None)
    for name in [n for n in sys.modules if n.startswith("axiomatics_ai.strands")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.delitem(vars(axiomatics_ai), "authorized_strands_agent", raising=False)
    monkeypatch.delattr(axiomatics_ai, "strands", raising=False)
    with pytest.raises(ImportError, match=r"'strands' extra"):
        axiomatics_ai.authorized_strands_agent  # noqa: B018


def test_subpackages_export_only_their_own_names():
    for package in ("fastmcp", "langchain_agents", "tool_decorator"):
        exported = set(importlib.import_module(f"axiomatics_ai.{package}").__all__)
        assert not exported & set(core.__all__), package
