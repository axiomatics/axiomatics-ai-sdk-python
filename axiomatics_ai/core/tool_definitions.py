"""Tool definition hashes: pin what a tool says it does.

A tool's name, description and input schema are what the model reads to decide whether and
how to call it. An MCP server (or a package update) can change them after they were reviewed:
the same name with new instructions in the description (a "rug pull"). With
``AttributeNames.tool_definition_hash`` set, every tool decision (visibility and each call) carries
``tool_definition_hash``: the SHA-256 of the definition's RFC 8785 canonical JSON. A policy
compares it with the approved hashes, kept where the PDP can look them up (an attribute
connector on a table of reviewed tools), and denies a tool whose definition changed.

Out of scope: the tool's output schema and annotations, and what the tool's code does.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Iterable
from decimal import Decimal
from typing import Any

logger = logging.getLogger(__name__)


def canonical_json(value: Any) -> str:
    """Serialize ``value`` as RFC 8785 (JSON Canonicalization Scheme) text.

    Keys sorted by their UTF-16 code units, no whitespace, strings escaped as JSON requires and
    nothing more, numbers as ECMAScript prints them.

    Args:
        value (Any): JSON data: dicts with string keys, lists, strings, numbers, bools, None.

    Returns:
        str: The canonical text.

    Raises:
        ValueError: A number is NaN or infinite, or a key is not a string.
        TypeError: A value is not JSON data.
    """
    if value is None or isinstance(value, bool):
        return json.dumps(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return _number(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(canonical_json(v) for v in value) + "]"
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise ValueError("canonical_json: object keys must be strings")
        keys = sorted(value, key=lambda k: k.encode("utf-16-be"))
        return "{" + ",".join(f"{json.dumps(k, ensure_ascii=False)}:{canonical_json(value[k])}" for k in keys) + "}"
    raise TypeError(f"canonical_json: {type(value).__name__} is not JSON data")


def _number(value: float) -> str:
    """A float as ECMAScript's ``Number.prototype.toString`` prints it."""
    if not math.isfinite(value):
        raise ValueError("canonical_json: NaN and infinity are not JSON")
    if value == 0:
        return "0"
    if value.is_integer() and abs(value) < 1e21:
        return str(int(value))
    if 1e-6 <= abs(value) < 1e21:
        return format(Decimal(repr(value)), "f")
    mantissa, exponent = repr(value).split("e")
    return f"{mantissa}e{'-' if exponent.startswith('-') else '+'}{int(exponent.lstrip('+-'))}"


def tool_definition_hash(name: str, description: str | None, input_schema: Any) -> str:
    """Hash a tool's definition: name, description and input schema.

    The SHA-256 of their canonical JSON. Compute the approved hashes with this same function (on the reviewed definitions).

    Args:
        name (str): The tool's name.
        description (str | None): Its description; None counts as ``""``.
        input_schema (Any): Its input JSON Schema; None counts as ``{}``.

    Returns:
        str: The hex digest.
    """
    definition = {"name": name, "description": description or "", "input_schema": input_schema or {}}
    return hashlib.sha256(canonical_json(definition).encode()).hexdigest()


def definition_hashes(definitions: Iterable[tuple[str, str | None, Any]]) -> dict[str, str | None]:
    """Hash each ``(name, description, input_schema)``.

    A name defined twice differently maps to None: which definition the model calls is
    ambiguous, so neither is allowed.

    Args:
        definitions (Iterable[tuple[str, str | None, Any]]): The tools' definitions.

    Returns:
        dict[str, str | None]: Name → hash, or None for an ambiguous name.
    """
    hashes: dict[str, str | None] = {}
    for name, description, schema in definitions:
        digest = tool_definition_hash(name, description, schema)
        if name in hashes and hashes[name] != digest:
            logger.warning("Tool %r has two different definitions; it is denied.", name)
            hashes[name] = None
        elif name not in hashes:
            hashes[name] = digest
    return hashes


def definition_attribute(config: Any, name: str, description: str | None, input_schema: Any) -> dict[str, str]:
    """The resource attribute carrying a tool's definition hash for one call, or ``{}``.

    Args:
        config (AuthZConfig): Its ``attribute_names.tool_definition_hash`` says whether (and as
            what) the hash is sent.
        name (str): The tool's name.
        description (str | None): Its description.
        input_schema (Any): Its input JSON Schema.

    Returns:
        dict[str, str]: ``{attribute: hash}``, or ``{}`` when the hash is not sent.
    """
    attribute = config.attribute_names.tool_definition_hash
    if not attribute:
        return {}
    return {attribute: tool_definition_hash(name, description, input_schema)}
