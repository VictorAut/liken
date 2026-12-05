"""Shared `.synthesize` machinery: strategy resolution and value-selection rules.

The public `strategy` argument is resolved here into a per-column rule map
shared by every backend wrapper. Backends then apply the rules with their own
native machinery; the semantics — not the mechanism — are uniform.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pyarrow as pa

from liken.constants import INVALID_SYNTHESIZE_COLUMN_MSG
from liken.constants import INVALID_SYNTHESIZE_DTYPE_MSG
from liken.core.missing import is_missing
from liken.exceptions import InvalidArgumentValueError


if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Mapping
    from typing import Any

    import pandas as pd

    from liken.types import SynthesizeRule
    from liken.types import SynthesizeStrategy


def resolve_synthesize_rules(
    strategy: SynthesizeStrategy,
    columns: list[str],
    canonical_id: str,
) -> dict[str, SynthesizeRule]:
    """Expand a validated `strategy` into a per-column rule map.

    A bare directive string applies to every column; a mapping names the
    deviating columns while unnamed columns keep the default `first` rule.
    The canonical id column is the grouping key and is never a target.

    Args:
        strategy: the validated `strategy` argument (never `None`; callers
            bypass resolution to keep the default path untouched).
        columns: the dataframe's column labels.
        canonical_id: the canonical id label.

    Returns:
        A rule for every data column, in column order.

    Raises:
        InvalidArgumentValueError: if a mapping key is not a column of the
            dataframe, or is the canonical id column.
    """
    rules: dict[str, SynthesizeRule] = {}

    if isinstance(strategy, str):
        return {column: strategy for column in columns if column != canonical_id}

    named: Mapping[str, SynthesizeRule] = strategy
    for label, _rule in named.items():
        if label == canonical_id or label not in columns:
            raise InvalidArgumentValueError(INVALID_SYNTHESIZE_COLUMN_MSG.format(label))

    for column in columns:
        if column == canonical_id:
            continue
        rules[column] = named.get(column, "first")

    return rules


# PANDAS-FAMILY RULE MACHINERY:
#
# Shared by pandas, modin, dask (which computes to pandas) and the
# `applyInPandas` / `map_batches` paths of pyspark and ray.


class _SeriesRule:
    """Agg callable applying one directive to a group's pandas `Series`.

    A class rather than a closure so the instance stays picklable for the
    PySpark `applyInPandas` path (the user callable's own picklability is the
    caller's documented contract).
    """

    __slots__ = ("_missing", "_rule")

    def __init__(self, rule: SynthesizeRule, missing: object):
        self._rule = rule
        self._missing = missing

    def __call__(self, series: pd.Series) -> object:
        non_null = series.dropna()
        rule = self._rule
        if callable(rule):
            return rule(non_null)
        return apply_directive(rule, list(non_null), self._missing)


def _value_counts(values: Iterable[object]) -> dict[object, int]:
    """Count values under hash equality, in first-occurrence insertion order.

    Raises `TypeError` on unhashable values; callers pre-probe hashability so
    the directive never runs on unhashable columns.
    """
    counts: dict[object, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


def apply_directive(directive: str, values: list[Any], missing: object) -> object:
    """Apply a string directive to a group's non-missing python values.

    The directive must be one of the six; callables are invoked by the caller
    with the backend's natural container, never through this function.

    Args:
        directive: one of the six directive names.
        values: the group's non-missing values, in row order.
        missing: the missing-value sentinel to return for empty groups.

    Returns:
        One selected value, or `missing` when the group has none.

    Raises:
        AssertionError: if `directive` is not one of the six directives.
    """
    if not values:
        return missing
    if directive == "first":
        return values[0]
    if directive == "last":
        return values[-1]
    if directive == "min":
        return min(values)
    if directive == "max":
        return max(values)
    if directive == "consensus":
        counts = _value_counts(values)
        best = max(counts.values())
        for value in values:
            if counts[value] == best:
                return value
    if directive == "unanimous":
        counts = _value_counts(values)
        if len(counts) == 1:
            return values[0]
        return missing
    raise AssertionError(f"unhandled synthesize directive: {directive!r}")


def values_hashable(values: Iterable[object]) -> bool:
    """Whether every value is hashable."""
    for value in values:
        try:
            hash(value)
        except TypeError:
            return False
    return True


def _series_hashable(series: pd.Series) -> bool:
    """Whether every non-null value of the series is hashable.

    Typed dtypes hold hashable scalars; object dtype may hold lists, dicts
    and other unhashables, so those values are probed. Arrow-backed columns
    surface nested arrow types as pandas `ArrowDtype` (ray batches deliver
    them this way), which also hold unhashable values, so they are probed
    too. pandas <2 has no `ArrowDtype` and cannot hold these columns.
    """
    import pandas as pd
    import pandas.api.types as pdt

    if pdt.is_object_dtype(series.dtype):
        return values_hashable(series.dropna())
    arrow_dtype = getattr(pd, "ArrowDtype", None)
    if arrow_dtype is not None and isinstance(series.dtype, arrow_dtype):
        return values_hashable(series.dropna())
    return True


def synthesize_pandas_frame(
    df: pd.DataFrame,
    canonical_id: str,
    rules: dict[str, SynthesizeRule],
    missing: object,
) -> pd.DataFrame:
    """Synthesize a pandas-family frame per resolved rules.

    `consensus`/`unanimous` columns whose values are unhashable fall back to
    `first` for the whole frame this is called on — the full column for local
    backends, the batch or group for distributed ones (documented caveat).
    """
    adjusted: dict[str, SynthesizeRule] = {}
    for column, rule in rules.items():
        if rule in ("consensus", "unanimous") and not _series_hashable(df[column]):
            rule = "first"
        adjusted[column] = _SeriesRule(rule, missing)

    result = df.groupby(canonical_id, as_index=False).agg(adjusted)
    # Dict aggregation may reorder columns; restore the frame's order.
    return result[[canonical_id, *rules]]


def check_pandas_min_max_dtypes(df: pd.DataFrame, rules: dict[str, SynthesizeRule]) -> None:
    """Raise when `min`/`max` target a non-numeric, non-temporal column.

    The gate lives where the dtypes live, at synthesis time. Bool, string and
    nested dtypes raise; object dtype is undecidable from the dtype alone, so
    its first non-missing value decides — an undecidable (all-missing) column
    does not raise.
    """
    for column, rule in rules.items():
        if rule not in ("min", "max"):
            continue
        series = df[column]
        if _pandas_dtype_allows_min_max(series.dtype, series):
            continue
        raise InvalidArgumentValueError(INVALID_SYNTHESIZE_DTYPE_MSG.format(column, series.dtype))


def _pandas_dtype_allows_min_max(dtype: Any, series: pd.Series) -> bool:
    import pandas.api.types as pdt

    if pdt.is_object_dtype(dtype):
        return _object_values_allow_min_max(series)
    if pdt.is_bool_dtype(dtype) or pdt.is_string_dtype(dtype):
        return False
    if pdt.is_numeric_dtype(dtype):
        return True
    return pdt.is_datetime64_any_dtype(dtype) or pdt.is_timedelta64_dtype(dtype)


def _object_values_allow_min_max(series: pd.Series) -> bool:
    """Every non-missing value must be orderable for `min`/`max`.

    Scans the whole column: a heterogeneous object column must not pass on
    its first value and then fail deep inside `min()` with a bare
    `TypeError`.
    """
    for value in series:
        if is_missing(value):
            continue
        if isinstance(value, (bool, complex, str, bytes, list, tuple, dict, set, frozenset)):
            return False
    return True


def arrow_type_allows_min_max(arrow_type: pa.DataType) -> bool:
    """Whether an arrow type is numeric or temporal, for the `min`/`max` gate.

    Null type (all-null, untyped) is undecidable and does not raise; bool,
    string and nested types raise.
    """
    if pa.types.is_null(arrow_type):
        return True
    if pa.types.is_boolean(arrow_type):
        return False
    if pa.types.is_integer(arrow_type) or pa.types.is_floating(arrow_type) or pa.types.is_decimal(arrow_type):
        return True
    return pa.types.is_temporal(arrow_type)
