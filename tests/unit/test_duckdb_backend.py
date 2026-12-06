"""Unit tests for the duckdb backend."""

from __future__ import annotations

import pytest


pytest.importorskip("duckdb")

import duckdb
import pyarrow as pa

import liken as lk
from liken.backends.duckdb.backend import DuckDBBackend
from liken.core.dispatcher import get_backend


# HELPERS:


def relation():
    return duckdb.arrow(pa.table({"address": ["a", "b"], "id": ["x", "y"]}))


# DISPATCH:


def test_relation_matches_duckdb_backend():
    assert get_backend(relation()).name == "duckdb"


def test_pandas_frame_still_dispatches_to_pandas():
    import pandas as pd

    assert get_backend(pd.DataFrame()).name == "pandas"


def test_backend_supports_explore():
    assert DuckDBBackend().supports_explore is True


def test_is_match_false_for_non_relations():
    assert DuckDBBackend().is_match(object()) is False


def test_relation_from_a_secondary_connection_is_accepted():
    """The connection contract: input may be any supported relation, from
    any connection."""
    connection = duckdb.connect()
    rel = connection.sql("SELECT * FROM (VALUES ('a', 'x'), ('b', 'y')) t(address, id)")

    assert get_backend(rel).name == "duckdb"


# CREATE_DF:


def test_create_df_returns_relation():
    df = DuckDBBackend().create_df([(1, "a")], ["id", "address"])

    assert isinstance(df, duckdb.DuckDBPyRelation)
    assert df.columns == ["id", "address"]
    assert df.to_arrow_table().to_pylist() == [{"id": 1, "address": "a"}]


def test_create_df_empty_data():
    df = DuckDBBackend().create_df([], ["id", "address"])

    assert isinstance(df, duckdb.DuckDBPyRelation)
    assert len(df) == 0
    assert df.columns == ["id", "address"]


# REGISTRATION (eager, import-safe without the extra):


def test_fake_10_duckdb_backend():
    df = lk.datasets.fake_10("duckdb")

    assert isinstance(df, duckdb.DuckDBPyRelation)
    assert len(df) == 10
