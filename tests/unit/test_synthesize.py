"""Unit tests for the `.synthesize` strategy resolver and shared rule machinery."""

from __future__ import annotations

import pytest

from liken.constants import CANONICAL_ID
from liken.core.synthesize import resolve_synthesize_rules
from liken.exceptions import InvalidArgumentValueError


# RESOLVER:


def test_resolve_synthesize_rules_expands_bare_string_to_every_column():
    rules = resolve_synthesize_rules("last", ["uid", "address", "email"], CANONICAL_ID)

    assert rules == {"uid": "last", "address": "last", "email": "last"}
    assert list(rules) == ["uid", "address", "email"]


def test_resolve_synthesize_rules_skips_the_canonical_column():
    rules = resolve_synthesize_rules("first", [CANONICAL_ID, "address"], CANONICAL_ID)

    assert rules == {"address": "first"}


def test_resolve_synthesize_rules_fills_unnamed_columns_with_first():
    rules = resolve_synthesize_rules({"email": "max"}, ["uid", "address", "email"], CANONICAL_ID)

    assert rules == {"uid": "first", "address": "first", "email": "max"}


def test_resolve_synthesize_rules_keeps_mapping_order_for_named_columns():
    rules = resolve_synthesize_rules(
        {"email": "consensus", "address": "unanimous"},
        ["uid", "address", "email"],
        CANONICAL_ID,
    )

    assert list(rules) == ["uid", "address", "email"]
    assert rules["email"] == "consensus"
    assert rules["address"] == "unanimous"


def test_resolve_synthesize_rules_keeps_callable_rules():
    def pick(values):
        return values[0]

    rules = resolve_synthesize_rules({"address": pick}, ["address"], CANONICAL_ID)

    assert rules == {"address": pick}


def test_resolve_synthesize_rules_rejects_unknown_column():
    with pytest.raises(
        InvalidArgumentValueError,
        match="Invalid synthesize column 'price': unknown column label, or the canonical_id column",
    ):
        resolve_synthesize_rules({"price": "max"}, ["uid", "address"], CANONICAL_ID)


def test_resolve_synthesize_rules_rejects_the_canonical_column():
    with pytest.raises(
        InvalidArgumentValueError,
        match=f"Invalid synthesize column '{CANONICAL_ID}': unknown column label, or the canonical_id column",
    ):
        resolve_synthesize_rules({CANONICAL_ID: "max"}, ["uid", "address"], CANONICAL_ID)
