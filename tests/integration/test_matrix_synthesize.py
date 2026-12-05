"""Narrow integration tests for creation of canonical ID column"""

from __future__ import annotations

import contextlib
from typing import Any

import pytest

import liken as lk
from liken.constants import CANONICAL_ID
from liken.exceptions import InvalidArgumentValueError


# SET UP:

SCHEMA = ["uid", "address"]
SINGLE_COL = "address"


def _synthesize(helpers, data: list[tuple], schema: list[str], strategy: Any = None, cluster: str = "address"):
    """Dedupe, canonicalize and synthesize a small frame in one step.

    Clusters form on exact equality of the cluster column; every test owns
    its data.
    """

    df = helpers.create_df(data, schema)

    return lk.dedupe(df).apply(lk.exact()).canonicalize(cluster).synthesize(strategy=strategy)


def _values(helpers, synthesized, column: str) -> list:
    return helpers.get_column_as_list(synthesized, column)


# A lambda, not a module-level function: distributed backends pickle the
# callable, and lambdas travel by value where a module-level function would
# pickle by reference — a reference the workers cannot import.
_longest = lambda values: max(values, key=len)  # noqa: E731


PARAMS = [
    (
        ["address", "email", "state", "random", "country"],
        [
            ["123ab, OL5", "hello@example.com", None, "A", None],
            ["123ab, OL5", None, None, "B", "Germany"],
            ["Completely random address", None, None, "C", "Spain"],
            ["55 bling blong road", None, None, "D", "Ireland"],
            ["55 bling blong road", "byebye@aol.ir", "Texas", "E", None],
        ],
    ),
]


@pytest.mark.parametrize("schema, data", PARAMS)
def test_matrix_synthesize(schema, data, helpers):

    df = helpers.create_df(data, schema)

    result = lk.dedupe(df).apply(lk.exact()).canonicalize("address")

    df = result.collect()
    synthesized = result.synthesize()
    canonicals = result.canonicals()

    # base line check, retuns 5 rows.
    assert helpers.get_column_as_list(df, CANONICAL_ID) == [0, 0, 2, 3, 3]

    # returns 3 rows!
    assert helpers.get_column_as_list(synthesized, "address") == [
        "123ab, OL5",
        "Completely random address",
        "55 bling blong road",
    ]
    assert helpers.get_column_as_list(synthesized, "email") == [
        "hello@example.com",
        None,
        "byebye@aol.ir",
    ]
    assert helpers.get_column_as_list(synthesized, "state") == [
        None,
        None,
        "Texas",
    ]
    assert helpers.get_column_as_list(synthesized, "random") == [
        "A",
        "C",
        "D",
    ]
    assert helpers.get_column_as_list(synthesized, "country") == [
        "Germany",
        "Spain",
        "Ireland",
    ]

    # And assert canonicals
    assert canonicals == {0: 2, 3: 2}


# STRATEGY DIRECTIVES:


def test_matrix_synthesize_strategy_first_matches_default(helpers):
    """Bare `first` is byte-identical to the no-argument default."""
    schema = ["address", "name", "price"]
    data = [
        ("A", "ann", 10),
        ("A", "bob", 20),
        ("B", "cat", 5),
    ]

    df = helpers.create_df(data, schema)
    result = lk.dedupe(df).apply(lk.exact()).canonicalize("address")

    default = result.synthesize()
    first = result.synthesize(strategy="first")

    for column in schema:
        assert _values(helpers, first, column) == _values(helpers, default, column)


def test_matrix_synthesize_strategy_last_takes_last_non_null(helpers):
    schema = ["address", "name", "price"]
    data = [
        ("A", "ann", 10),
        ("A", "bob", None),
        ("B", "cat", 5),
    ]

    synthesized = _synthesize(helpers, data, schema, strategy="last")

    assert _values(helpers, synthesized, "address") == ["A", "B"]
    if helpers.backend in ("ray", "pyspark"):
        # `last` may pick values in unstable group order on these backends
        # (documented); the skipped-null semantics still hold.
        assert _values(helpers, synthesized, "name")[0] in ("ann", "bob")
    else:
        assert _values(helpers, synthesized, "name") == ["bob", "cat"]
    assert _values(helpers, synthesized, "price") == [10, 5]


def test_matrix_synthesize_strategy_bare_min(helpers):
    """Bare `min` applies to every column of an all-numeric frame.

    Cluster `2` holds a null so the null-skip and the all-null-group null
    result are both pinned.
    """
    schema = ["code", "price", "qty"]
    data = [
        (1, 10, 100),
        (1, 5, 200),
        (2, 7, 50),
        (2, None, None),
        (3, None, None),
    ]

    synthesized = _synthesize(helpers, data, schema, strategy="min", cluster="code")

    assert _values(helpers, synthesized, "code") == [1, 2, 3]
    assert _values(helpers, synthesized, "price") == [5, 7, None]
    assert _values(helpers, synthesized, "qty") == [100, 50, None]


def test_matrix_synthesize_strategy_bare_max(helpers):
    schema = ["code", "price", "qty"]
    data = [
        (1, 10, 100),
        (1, 5, 200),
        (2, 7, 50),
        (2, None, None),
        (3, None, None),
    ]

    synthesized = _synthesize(helpers, data, schema, strategy="max", cluster="code")

    assert _values(helpers, synthesized, "price") == [10, 7, None]
    assert _values(helpers, synthesized, "qty") == [200, 50, None]


def test_matrix_synthesize_strategy_mapping_deviates_named_columns_only(helpers):
    """Named columns deviate; unnamed columns keep the default `first`."""
    schema = ["address", "name", "price"]
    data = [
        ("A", "ann", 10),
        ("A", "bob", 20),
        ("B", "cat", 5),
    ]

    synthesized = _synthesize(helpers, data, schema, strategy={"price": "max"})

    assert _values(helpers, synthesized, "price") == [20, 5]
    assert _values(helpers, synthesized, "name") == ["ann", "cat"]
    assert _values(helpers, synthesized, "address") == ["A", "B"]


def test_matrix_synthesize_strategy_consensus_tie_breaks_to_first_occurrence(helpers):
    """Most-frequent wins; a tie breaks to the earliest row-order occurrence."""
    schema = ["address", "name"]
    data = [
        ("A", "ann"),
        ("A", "bob"),
        ("A", "ann"),
        ("A", "bob"),
        ("B", "ann"),
        ("B", "bob"),
        ("B", "bob"),
    ]

    synthesized = _synthesize(helpers, data, schema, strategy="consensus")

    assert _values(helpers, synthesized, "address") == ["A", "B"]
    if helpers.backend in ("ray", "pyspark"):
        # A tied consensus resolves by row order, which is unstable on
        # these backends (documented); the majority rule still holds.
        assert _values(helpers, synthesized, "name")[0] in ("ann", "bob")
    else:
        assert _values(helpers, synthesized, "name") == ["ann", "bob"]
    # Cluster `B` is an unambiguous 2-1 majority, whatever the row order.
    assert _values(helpers, synthesized, "name")[1] == "bob"


def test_matrix_synthesize_strategy_unanimous_skips_nulls(helpers):
    """`[A, A, null]` gives `A`; disagreement or all-null gives null.

    The `D` cluster pins the sandwich pattern: `[D, E, D]` disagrees
    even though the first and last values match.
    """
    schema = ["address", "name"]
    data = [
        ("A", "ann"),
        ("A", "ann"),
        ("A", None),
        ("B", "ann"),
        ("B", "bob"),
        ("C", None),
        ("C", None),
        ("D", "dee"),
        ("D", "eff"),
        ("D", "dee"),
    ]

    synthesized = _synthesize(helpers, data, schema, strategy={"name": "unanimous"})

    assert _values(helpers, synthesized, "name") == ["ann", None, None, None]
    assert _values(helpers, synthesized, "address") == ["A", "B", "C", "D"]


def test_matrix_synthesize_strategy_unhashable_values_fall_back_to_first(helpers):
    """List values are unhashable, so `consensus`/`unanimous` fall back to `first`."""
    schema = ["address", "tags"]
    data = [
        ("A", ["x"]),
        ("A", ["y"]),
        ("B", ["z"]),
    ]

    # Dask converts object columns to its string dtype at creation, which
    # would stringify the list values before synthesis ever sees them.
    if helpers.backend == "dask":
        import dask

        ctx = dask.config.set({"dataframe.convert-string": False})
    else:
        ctx = contextlib.nullcontext()

    with ctx:
        synthesized = _synthesize(helpers, data, schema, strategy={"tags": "consensus"})

        assert [list(tags) for tags in _values(helpers, synthesized, "tags")] == [["x"], ["z"]]

        synthesized = _synthesize(helpers, data, schema, strategy={"tags": "unanimous"})

        assert [list(tags) for tags in _values(helpers, synthesized, "tags")] == [["x"], ["z"]]


def test_matrix_synthesize_strategy_nan_is_missing(helpers):
    """NaN is one missing class with None: consensus sees only real values."""
    schema = ["address", "score"]
    data = [
        ("A", float("nan")),
        ("A", float("nan")),
        ("A", 1.0),
        ("B", 2.0),
        ("B", float("nan")),
    ]

    synthesized = _synthesize(helpers, data, schema, strategy={"score": "consensus"})

    assert _values(helpers, synthesized, "score") == [1.0, 2.0]

    synthesized = _synthesize(helpers, data, schema, strategy={"score": "unanimous"})

    assert _values(helpers, synthesized, "score") == [1.0, 2.0]


def test_matrix_synthesize_strategy_callable_receives_non_null_values(helpers):
    """The callable gets the group's non-null values in row order."""
    schema = ["address", "name"]
    data = [
        ("A", "ann"),
        ("A", None),
        ("A", "catherine"),
        ("B", "cat"),
    ]

    synthesized = _synthesize(helpers, data, schema, strategy={"name": _longest})

    assert _values(helpers, synthesized, "name") == ["catherine", "cat"]


def test_matrix_synthesize_strategy_callable_may_return_null(helpers):
    schema = ["address", "name"]
    data = [
        ("A", "ann"),
        ("A", "bob"),
        ("B", "cat"),
    ]

    synthesized = _synthesize(helpers, data, schema, strategy={"name": lambda values: None})

    assert _values(helpers, synthesized, "name") == [None, None]


def test_matrix_synthesize_strategy_min_max_raise_on_non_numeric_columns(helpers):
    """The dtype gate raises bare and mapped, naming the offending column."""
    schema = ["address", "name", "price"]
    data = [
        ("A", "ann", 10),
        ("A", "bob", 20),
    ]

    with pytest.raises(
        InvalidArgumentValueError,
        match="Invalid synthesize strategy for column 'address': 'min' and 'max' require a numeric or temporal column",
    ):
        _synthesize(helpers, data, schema, strategy="min")

    with pytest.raises(
        InvalidArgumentValueError,
        match="Invalid synthesize strategy for column 'name'",
    ):
        _synthesize(helpers, data, schema, strategy={"name": "max"})


def test_matrix_synthesize_strategy_rejects_unknown_column_in_mapping(helpers):
    schema = ["address", "name"]
    data = [("A", "ann"), ("A", "bob")]

    with pytest.raises(
        InvalidArgumentValueError,
        match="Invalid synthesize column 'price': unknown column label, or the canonical_id column",
    ):
        _synthesize(helpers, data, schema, strategy={"price": "max"})


def test_matrix_synthesize_strategy_rejects_canonical_column_in_mapping(helpers):
    schema = ["address", "name"]
    data = [("A", "ann"), ("A", "bob")]

    with pytest.raises(
        InvalidArgumentValueError,
        match=f"Invalid synthesize column '{CANONICAL_ID}': unknown column label, or the canonical_id column",
    ):
        _synthesize(helpers, data, schema, strategy={CANONICAL_ID: "max"})
