"""Unit tests for the `.synthesize` strategy resolver and shared rule machinery."""

from __future__ import annotations

import pandas as pd
import pytest

from liken.constants import CANONICAL_ID
from liken.core.synthesize import _object_values_allow_min_max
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


# OBJECT-DTYPE PROBE (min/max gate):


@pytest.mark.parametrize(
    "values, allowed",
    [
        ([1, 2.5], True),
        ([None, 3], True),
        ([], True),
        ([1, "a"], False),  # heterogeneous: the string must be seen, not just the first value
        (["a"], False),
        (["a", 1], False),
        ([True, 1], False),
        ([complex(1, 2)], False),
        ([[1]], False),
        ([{"a": 1}], False),
        ([b"x"], False),
    ],
)
def test_object_values_allow_min_max_scans_every_value(values, allowed):
    assert _object_values_allow_min_max(pd.Series(values, dtype=object)) is allowed


# HASHABILITY PROBE (consensus/unanimous fallback):


def test_series_hashable_probes_arrow_backed_nested_columns():
    """Arrow-backed nested columns hold unhashable values, so they are probed.

    Ray batches deliver list columns as pandas `ArrowDtype`, not object
    dtype; the probe must not short-circuit on the dtype alone.
    """
    if getattr(pd, "ArrowDtype", None) is None:  # pandas <2 cannot hold these columns
        pytest.skip("pandas has no ArrowDtype")

    import pyarrow as pa

    from liken.core.synthesize import _series_hashable

    lists = pd.Series([["x"], ["y"]], dtype=pd.ArrowDtype(pa.list_(pa.string())))

    assert _series_hashable(lists) is False
    assert _series_hashable(pd.Series([1, 2], dtype="int64[pyarrow]")) is True


# POLARS OBJECT DTYPE (unhashable fallback):


def test_polars_consensus_falls_back_to_first_on_object_columns():
    pl = pytest.importorskip("polars")
    from liken.backends.polars.wrapper import PolarsDF

    df = pl.DataFrame(
        [
            pl.Series("canonical_id", [0, 0, 1], dtype=pl.Int64),
            pl.Series("obj", [1, 2, 3], dtype=pl.Object),
        ]
    )

    result = PolarsDF(df, canonical_id="canonical_id").synthesize_record(strategy={"obj": "consensus"})

    assert result.get_column("obj").to_list() == [1, 3]


def test_polars_unhashable_object_values_fall_back_to_first_with_callables():
    """A callable forces the python path; unhashable object values fall back.

    Without the fallback the hash-counting would raise a bare `TypeError`.
    """
    pl = pytest.importorskip("polars")
    from liken.backends.polars.wrapper import PolarsDF

    df = pl.DataFrame(
        [
            pl.Series("canonical_id", [0, 0, 1], dtype=pl.Int64),
            pl.Series("obj", [[1], [2], [3]], dtype=pl.Object),
            pl.Series("name", ["a", "b", "c"], dtype=pl.String),
        ]
    )

    result = PolarsDF(df, canonical_id="canonical_id").synthesize_record(
        strategy={"obj": "consensus", "name": lambda values: values[0]}
    )

    assert result.get_column("obj").to_list() == [[1], [3]]
