"""Unit tests for the duckdb backend wrapper."""

from __future__ import annotations

import pytest


pytest.importorskip("duckdb")

import duckdb
import pyarrow as pa

import liken as lk
from liken.backends.duckdb.backend import DuckDBBackend
from liken.backends.duckdb.wrapper import DuckDBDF
from liken.backends.pyarrow.wrapper import ArrowDF
from liken.constants import CANONICAL_ID


# HELPERS:


def relation():
    return duckdb.arrow(pa.table({"address": ["1 High St", "1 High Street", "2 Low St"], "id": ["a", "b", "c"]}))


def _wrap(df, source_id=None, canonical_id=None):
    kwargs = {"source_id": source_id}
    # The label is required below the entry layer: tests omitting it pin the
    # default-label behaviour, so the helper supplies it explicitly.
    kwargs["canonical_id"] = canonical_id if canonical_id is not None else CANONICAL_ID
    return DuckDBBackend().wrap(df, **kwargs)


# WRAP / MATERIALISATION:


def test_wrap_returns_duckdb_wrapper():
    wdf = _wrap(relation())

    assert isinstance(wdf, DuckDBDF)
    assert isinstance(wdf, ArrowDF)


def test_wrap_materialises_exactly_once(monkeypatch):
    calls = []
    real_to_arrow_table = duckdb.DuckDBPyRelation.to_arrow_table

    def counting(self):
        calls.append(1)
        return real_to_arrow_table(self)

    monkeypatch.setattr(duckdb.DuckDBPyRelation, "to_arrow_table", counting)

    wdf = _wrap(relation())
    wdf.put_col("score", [1, 2, 3])
    wdf.unwrap()

    assert len(calls) == 1


def test_wrap_preserves_row_order():
    wdf = _wrap(relation())

    assert wdf.column("id").to_pylist() == ["a", "b", "c"]


# CANONICAL ID (on relation input):


def test_autoincrement_id():
    wdf = _wrap(relation())

    assert wdf.column(CANONICAL_ID).to_pylist() == [0, 1, 2]
    assert wdf.column(CANONICAL_ID).type == pa.int64()


def test_copy_id_from_id_column():
    wdf = _wrap(relation(), source_id="id")

    assert wdf.column(CANONICAL_ID).to_pylist() == ["a", "b", "c"]


def test_existing_canonical_id_left_as_is():
    rel = duckdb.arrow(pa.table({CANONICAL_ID: ["x", "y", "z"], "address": ["a", "b", "c"]}))

    wdf = _wrap(rel, source_id=None)

    assert wdf.column(CANONICAL_ID).to_pylist() == ["x", "y", "z"]


# WRAPPER METHODS (inherited pipeline):


def test_put_col_and_drop_col_behave_like_pyarrow():
    wdf = _wrap(relation())

    wdf.put_col("score", [1, 2, 3])
    assert wdf.column_names == ["address", "id", CANONICAL_ID, "score"]

    wdf.drop_col("score")
    assert wdf.column_names == ["address", "id", CANONICAL_ID]


def test_drop_duplicates_keep_first():
    rel = duckdb.arrow(pa.table({CANONICAL_ID: [0, 1, 0, 1, 2], "address": ["a", "b", "c", "d", "e"]}))

    wdf = _wrap(rel)
    wdf.drop_duplicates("first")

    assert wdf.column("address").to_pylist() == ["a", "b", "e"]


# CONVERSION POINTS (relations out):


def test_unwrap_returns_relation_over_result():
    wdf = _wrap(relation())

    result = wdf.unwrap()

    assert isinstance(result, duckdb.DuckDBPyRelation)
    assert result.columns == ["address", "id", CANONICAL_ID]
    assert result.to_arrow_table().column("id").to_pylist() == ["a", "b", "c"]


def test_synthesize_record_returns_relation():
    wdf = _wrap(relation())

    result = wdf.synthesize_record()

    assert isinstance(result, duckdb.DuckDBPyRelation)
    assert result.columns == [CANONICAL_ID, "address", "id"]
    assert len(result) == 3


# EMPTY INPUT:


def test_empty_relation_wraps_executes_and_unwraps():
    rel = duckdb.arrow(pa.table({"address": pa.array([], type=pa.string()), "id": pa.array([], type=pa.string())}))

    wdf = _wrap(rel)
    wdf.drop_duplicates("first")
    result = wdf.unwrap()

    assert isinstance(result, duckdb.DuckDBPyRelation)
    assert len(result) == 0


# PARITY WITH PYARROW:


def test_parity_with_pyarrow_backend():
    data = {
        "address": ["1 High St", "1 High Street", "2 Low St", "2 Low Street", "3 Mid Rd"],
        "uid": ["a001", "a002", "a003", "a004", "a005"],
    }
    table = pa.table(data)
    rel = duckdb.arrow(table)

    lk_pyarrow = lk.dedupe(table).apply(lk.fuzzy()).canonicalize("address", source_id="uid").collect()
    lk_duckdb = lk.dedupe(rel).apply(lk.fuzzy()).canonicalize("address", source_id="uid").collect()

    assert isinstance(lk_duckdb, duckdb.DuckDBPyRelation)
    assert lk_duckdb.to_arrow_table().equals(lk_pyarrow)


def test_full_dedupe_parity_with_pyarrow_backend():
    table = pa.table({"address": ["1 High St", "1 High Street", "2 Low St"], "id": ["a", "b", "c"]})
    rel = duckdb.arrow(table)

    lk_pyarrow = lk.dedupe(table).apply(lk.exact()).drop_duplicates("address")
    lk_duckdb = lk.dedupe(rel).apply(lk.exact()).drop_duplicates("address")

    assert isinstance(lk_duckdb, duckdb.DuckDBPyRelation)
    assert lk_duckdb.to_arrow_table().equals(lk_pyarrow)
