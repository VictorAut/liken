"""Unit tests for the custom deduper: column validation."""

import pandas as pd
import pytest

import liken as lk
from liken.custom import _Custom
from liken.exceptions import InvalidArgumentTypeError
from liken.exceptions import InvalidArgumentValueError


# REGISTER A CUSTOM CALLABLE:


@lk.custom.register
def probe(array):
    yield from ()


# VALIDATION:


@pytest.mark.parametrize(
    "columns",
    ["address", ("address",), ("city", "postcode"), ("a", "b", "c")],
)
def test_validate_accepts_str_and_tuple_of_str(columns):
    _Custom(probe).validate(columns)


@pytest.mark.parametrize(
    "columns, bad_type",
    [
        (("city", 3), "int"),
        ((None,), "NoneType"),
        (3, "int"),
        (["city", "postcode"], "list"),
        ({"city"}, "set"),
        (("city", True), "bool"),
        (("city", ("a",)), "tuple"),
        (None, "NoneType"),
    ],
)
def test_validate_rejects_non_str_members_and_shapes(columns, bad_type):
    with pytest.raises(InvalidArgumentTypeError, match=f"'{bad_type}'"):
        _Custom(probe).validate(columns)


def test_validate_rejects_empty_tuple():
    with pytest.raises(InvalidArgumentValueError, match="empty tuple"):
        _Custom(probe).validate(())


def test_validate_rejects_repeated_labels():
    with pytest.raises(InvalidArgumentValueError, match="Repeated labels: 'city'"):
        _Custom(probe).validate(("city", "city"))


def test_validate_error_names_the_argument():
    with pytest.raises(InvalidArgumentTypeError, match="`columns`"):
        _Custom(probe).validate(("city", 3))


def test_public_api_apply_rejects_malformed_spec():
    """A non-string member fails at apply time, not deep in the wrapper."""
    df = pd.DataFrame({"city": ["a", "b"], "postcode": ["1", "2"]})

    with pytest.raises(InvalidArgumentTypeError, match="'int'"):
        lk.dedupe(df).apply(lk.pipeline().step(lk.col(("city", 3)).probe()))
