"""
The renderers for stores queried without LangChain: SQL (checked against a real SQLite
database), Bedrock Knowledge Bases and Azure AI Search (exact output), and their refusals.
"""
from __future__ import annotations

import sqlite3

import pytest

from axiomatics_ai.rag import UnsupportedVectorStoreError, ir_to_azure_search, ir_to_bedrock_kb, ir_to_sql

# (department in (engineering, public) AND level <= 1) OR owner == "o'brien"
_TREE = {"or": [
    {"and": [
        {"cmp": "in", "key": "department", "value": ["engineering", "public"]},
        {"cmp": "le", "key": "level", "value": 1},
    ]},
    {"cmp": "eq", "key": "owner", "value": "o'brien"},
]}

_ROWS = [
    ("a", "engineering", 1, "x"),
    ("b", "public", 0, "x"),
    ("c", "engineering", 3, "x"),
    ("d", "finance", 0, "o'brien"),
    ("e", "finance", 0, "y"),
    ("f", None, 0, None),
]


def _sqlite(where: str, params: list) -> list[str]:
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE docs (id TEXT, department TEXT, level INTEGER, owner TEXT)")
    db.executemany("INSERT INTO docs VALUES (?, ?, ?, ?)", _ROWS)
    return [row[0] for row in db.execute(f"SELECT id FROM docs WHERE {where} ORDER BY id", params)]  # noqa: S608


# ── SQL ──────────────────────────────────────────────────────────────────────


def test_sql_text_and_parameters():
    where, params = ir_to_sql(_TREE)
    assert where == "((department IN (%s, %s) AND level <= %s) OR owner = %s)"
    assert params == ["engineering", "public", 1, "o'brien"]


def test_sql_filters_a_real_database():
    assert _sqlite(*ir_to_sql(_TREE, placeholder="?")) == ["a", "b", "d"]


def test_sql_not_equal_never_matches_a_null():
    where, params = ir_to_sql({"cmp": "ne", "key": "department", "value": "finance"}, placeholder="?")
    assert _sqlite(where, params) == ["a", "b", "c"]          # not f, whose department is NULL


def test_sql_column_template():
    where, _ = ir_to_sql({"cmp": "eq", "key": "department", "value": "x"}, column="metadata->>'{key}'")
    assert where == "metadata->>'department' = %s"


@pytest.mark.parametrize("key", ["department; DROP TABLE docs", "a b", "x'--", "", 5])
def test_sql_refuses_a_key_that_is_not_a_field_name(key):
    with pytest.raises(UnsupportedVectorStoreError):
        ir_to_sql({"cmp": "eq", "key": key, "value": "x"})


# ── Bedrock Knowledge Bases ──────────────────────────────────────────────────


def test_bedrock_filter():
    assert ir_to_bedrock_kb(_TREE) == {"orAll": [
        {"andAll": [
            {"in": {"key": "department", "value": ["engineering", "public"]}},
            {"lessThanOrEquals": {"key": "level", "value": 1}},
        ]},
        {"equals": {"key": "owner", "value": "o'brien"}},
    ]}


def test_bedrock_unwraps_a_single_branch():
    assert ir_to_bedrock_kb({"and": [{"cmp": "gt", "key": "level", "value": 2}]}) == {
        "greaterThan": {"key": "level", "value": 2},
    }


def test_bedrock_refuses_not_equal():
    with pytest.raises(UnsupportedVectorStoreError, match="!="):
        ir_to_bedrock_kb({"and": [{"cmp": "ne", "key": "department", "value": "x"},
                                  {"cmp": "eq", "key": "level", "value": 1}]})


# ── Azure AI Search ──────────────────────────────────────────────────────────


def test_azure_filter_escapes_quotes_and_expands_in():
    assert ir_to_azure_search(_TREE) == (
        "(((department eq 'engineering' or department eq 'public') and level le 1) or owner eq 'o''brien')"
    )


def test_azure_not_equal_excludes_a_missing_field():
    assert ir_to_azure_search({"cmp": "ne", "key": "meta/department", "value": "x"}) == (
        "(meta/department ne 'x' and meta/department ne null)"
    )


@pytest.mark.parametrize(("value", "literal"), [(True, "true"), (3, "3"), (2.5, "2.5")])
def test_azure_literals(value, literal):
    assert ir_to_azure_search({"cmp": "eq", "key": "f", "value": value}) == f"f eq {literal}"


@pytest.mark.parametrize("node", [
    {"cmp": "eq", "key": "a) or (true", "value": "x"},
    {"cmp": "eq", "key": "f", "value": None},
])
def test_azure_refusals(node):
    with pytest.raises(UnsupportedVectorStoreError):
        ir_to_azure_search(node)
