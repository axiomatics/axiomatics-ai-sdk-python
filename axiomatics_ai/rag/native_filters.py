"""Render the neutral filter tree for stores you query without LangChain.

The tree comes from ``caq_to_ir`` (see its docstring for the node shapes). Each renderer here
writes it in one store's own filter language:

* ``ir_to_sql``: a parameterized SQL ``WHERE`` clause (PostgreSQL / pgvector, SQLite, ...).
* ``ir_to_bedrock_kb``: an Amazon Bedrock Knowledge Bases retrieval ``filter``.
* ``ir_to_azure_search``: an Azure AI Search OData ``$filter`` expression.

A comparison on a metadata key the document does not have must not match, ``!=`` included (as
in XACML; see ``ir_to_vectorstore_filter``). SQL gets that from ``NULL``; Azure AI Search needs
an explicit ``ne null``; Bedrock has no "key exists" test, so ``!=`` raises there rather than
let documents without the key through.

No LangChain dependency. Turning a reverse query into a filter, failing closed on what cannot
be translated::

    bet = authorizer.partial_evaluation(action="retrieval", context=ctx)
    result = caq_to_ir(bet) if bet is not None else None
    if result is None or result.untranslatable or result.deny_all:
        return []                                  # no trustworthy filter: no documents
    where, params = ir_to_sql(result.tree) if result.tree else ("TRUE", [])
"""
from __future__ import annotations

import re
from typing import Any

from axiomatics_ai.rag.caq_to_ir import expand_in
from axiomatics_ai.rag.ir_to_vectorstore_filter import UnsupportedVectorStoreError

_SQL_OPS = {"eq": "=", "ne": "<>", "gt": ">", "ge": ">=", "gte": ">=", "lt": "<", "le": "<=", "lte": "<="}

# Keys go into the query text, so only plain names (and dotted or slashed paths) are accepted.
# re.ASCII keeps \w to [A-Za-z0-9_]; without it \w also matches non-ASCII letters.
_SQL_KEY = re.compile(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)?", re.ASCII)
_ODATA_KEY = re.compile(r"[A-Za-z_]\w*(/[A-Za-z_]\w*)*", re.ASCII)


def _checked_key(key: Any, pattern: re.Pattern) -> str:
    if not isinstance(key, str) or not pattern.fullmatch(key):
        raise UnsupportedVectorStoreError(f"Metadata key {key!r} is not a plain field name.")
    return key


def _branches(node: dict) -> tuple[str, list] | None:
    for op in ("and", "or"):
        if op in node:
            return op, node[op]
    return None


# ── SQL ──────────────────────────────────────────────────────────────────────


def ir_to_sql(tree: dict, *, placeholder: str = "%s", column: str = "{key}") -> tuple[str, list]:
    """Render the tree as a SQL ``WHERE`` condition with bound parameters.

    Values are always parameters, never query text. A row whose column is ``NULL`` never
    matches, ``<>`` included.

    Args:
        tree (dict): The neutral filter tree.
        placeholder (str): The driver's parameter marker: ``"%s"`` (psycopg, the default) or
            ``"?"`` (sqlite3).
        column (str): How a metadata key becomes a column expression; ``{key}`` is replaced by
            the key, e.g. ``"metadata->>'{key}'"`` for a PostgreSQL JSONB column. That
            compares as text, so ``level <= 2`` needs a typed column (or a cast in the
            template). Keys must be plain field names.

    Returns:
        tuple[str, list]: The condition and its parameters, e.g.
        ``("(department IN (%s, %s) AND level <= %s)", ["eng", "public", 2])``.

    Raises:
        UnsupportedVectorStoreError: A key is not a plain field name.
    """
    params: list = []

    def render(node: dict) -> str:
        branches = _branches(node)
        if branches:
            op, kids = branches
            return "(" + f" {op.upper()} ".join(render(kid) for kid in kids) + ")"
        target = column.replace("{key}", _checked_key(node["key"], _SQL_KEY))
        if node["cmp"] == "in":
            params.extend(node["value"])
            return f"{target} IN ({', '.join([placeholder] * len(node['value']))})"
        params.append(node["value"])
        return f"{target} {_SQL_OPS[node['cmp']]} {placeholder}"

    return render(tree), params


# ── Amazon Bedrock Knowledge Bases ───────────────────────────────────────────

_BEDROCK_OPS = {
    "eq": "equals", "gt": "greaterThan", "ge": "greaterThanOrEquals", "gte": "greaterThanOrEquals",
    "lt": "lessThan", "le": "lessThanOrEquals", "lte": "lessThanOrEquals", "in": "in",
}


def ir_to_bedrock_kb(tree: dict) -> dict:
    """Render the tree as a Bedrock Knowledge Bases ``RetrievalFilter``.

    Pass it as ``retrievalConfiguration.vectorSearchConfiguration.filter`` to ``retrieve`` or
    ``retrieve_and_generate``.

    Args:
        tree (dict): The neutral filter tree.

    Returns:
        dict: The filter, e.g. ``{"andAll": [{"in": {"key": "department", "value": [...]}}, ...]}``.

    Raises:
        UnsupportedVectorStoreError: The tree has a ``!=``, which Bedrock would let match a
            document without the key.
    """
    branches = _branches(tree)
    if branches:
        op, kids = branches
        rendered = [ir_to_bedrock_kb(kid) for kid in kids]
        if len(rendered) == 1:            # andAll / orAll take at least two filters
            return rendered[0]
        combinator = "andAll" if op == "and" else "orAll"
        return {combinator: rendered}
    if tree["cmp"] == "ne":
        raise UnsupportedVectorStoreError(
            "Bedrock Knowledge Bases cannot render '!=' safely: notEquals also matches documents "
            "without the key, and there is no test for a key's presence."
        )
    return {_BEDROCK_OPS[tree["cmp"]]: {"key": tree["key"], "value": tree["value"]}}


# ── Azure AI Search ──────────────────────────────────────────────────────────

_ODATA_OPS = {"eq": "eq", "ne": "ne", "gt": "gt", "ge": "ge", "gte": "ge", "lt": "lt", "le": "le", "lte": "le"}


def _odata_literal(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return repr(value)
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    raise UnsupportedVectorStoreError(f"Value {value!r} has no OData literal.")


def ir_to_azure_search(tree: dict) -> str:
    """Render the tree as an Azure AI Search OData filter expression.

    Pass it as ``filter`` to ``SearchClient.search``. Every field must be ``filterable`` in the
    index; a nested field is written with ``/`` (``meta/department``).

    Args:
        tree (dict): The neutral filter tree.

    Returns:
        str: The expression, e.g. ``"(department eq 'eng' or department eq 'public') and level le 2"``.

    Raises:
        UnsupportedVectorStoreError: A key is not a field path, or a value has no OData literal.
    """
    tree = expand_in(tree)
    branches = _branches(tree)
    if branches:
        op, kids = branches
        return "(" + f" {op} ".join(ir_to_azure_search(kid) for kid in kids) + ")"
    field = _checked_key(tree["key"], _ODATA_KEY)
    comparison = f"{field} {_ODATA_OPS[tree['cmp']]} {_odata_literal(tree['value'])}"
    # null ne 'x' is true in OData: a document without the field must not match.
    return f"({comparison} and {field} ne null)" if tree["cmp"] == "ne" else comparison
