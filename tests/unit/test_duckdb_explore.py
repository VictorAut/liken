"""Unit tests for explore on the duckdb backend."""

from __future__ import annotations

import pytest


pytest.importorskip("duckdb")

import duckdb
import pyarrow as pa

import liken as lk


# HELPERS:


def relation(n: int = 20):
    addresses = [f"{i} High St" if i % 2 else f"{i} Low St" for i in range(n)]
    return duckdb.arrow(pa.table({"address": addresses, "id": [str(i) for i in range(n)]}))


# EXPLORE:


def test_explore_returns_relation():
    result = lk.dedupe(relation()).explore(["address"])

    assert isinstance(result, duckdb.DuckDBPyRelation)
    assert result.columns == ["metric", "address"]


def test_explore_sampling_returns_relation():
    result = lk.dedupe(relation()).explore(["address"], frac=0.5)

    assert isinstance(result, duckdb.DuckDBPyRelation)
    assert result.columns == ["metric", "address"]


def test_explore_sampling_samples_the_expected_rows():
    """The duckdb branch samples via the materialised table's indexed take,
    mirroring the pyarrow branch (relation `.sample` is 2.x-only)."""
    rel = duckdb.arrow(pa.table({"id": [1, 2, 3], "address": ["london", "london", "paris"]}))

    result = lk.dedupe(rel).explore(["address"], frac=0.5)

    assert isinstance(result, duckdb.DuckDBPyRelation)
    table = result.to_arrow_table()
    assert table.column("metric").to_pylist() == ["exact", "0.5", "0.75", "0.9", "0.95", "0.99"]
    assert all(0 <= rate <= 1 for rate in table.column("address").to_pylist())
