"""PyArrow DataFrame wrapper"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any
from typing import Self
from typing import final

import pyarrow as pa

from liken.constants import INVALID_SYNTHESIZE_DTYPE_MSG
from liken.core.missing import is_missing
from liken.core.synthesize import apply_directive
from liken.core.synthesize import resolve_synthesize_rules
from liken.core.wrapper import DF
from liken.core.wrapper import CanonicalIdMixin
from liken.exceptions import InvalidArgumentValueError


if TYPE_CHECKING:
    from collections.abc import Callable

    from liken.types import Keep
    from liken.types import SynthesizeRule
    from liken.types import SynthesizeStrategy


@final
class ArrowDF(DF[pa.Table], CanonicalIdMixin):
    """PyArrow Table wrapper"""

    def __init__(self, df: pa.Table, source_id: str | None = None, *, canonical_id: str):
        self._df: pa.Table = self._add_canonical_id(df, source_id, canonical_id)
        self._canonical_id = canonical_id

    # CANONICAL ID HELPERS:

    def _df_as_is(self, df: pa.Table) -> pa.Table:
        return df

    def _df_copy_id(self, df: pa.Table, source_id: str, canonical_id: str) -> pa.Table:
        return df.append_column(canonical_id, df.column(source_id))

    def _df_autoincrement_id(self, df: pa.Table, canonical_id: str) -> pa.Table:
        return df.append_column(canonical_id, pa.array(range(len(df)), type=pa.int64()))

    def _column_labels_list(self, df: pa.Table) -> list[str]:
        return df.column_names

    # ARROW INTERFACES:

    def _get_col(self, column: str) -> pa.Array:
        col = self._df.column(column)
        chunks = col.chunks
        if not chunks:
            return pa.array([], type=col.type)
        if len(chunks) == 1:
            return chunks[0]
        return pa.concat_arrays(chunks)

    def _get_cols(self, columns: tuple[str, ...]) -> pa.Table:
        return self._df.select(list(columns))

    # WRAPPER METHODS:

    def put_col(self, column: str, array: list) -> Self:
        col = pa.array(array)
        if column in self._df.column_names:
            index = self._df.column_names.index(column)
            self._df = self._df.set_column(index, column, col)
        else:
            self._df = self._df.append_column(column, col)
        return self

    def drop_col(self, column: str) -> Self:
        self._df = self._df.drop_columns([column])
        return self

    def drop_duplicates(self, keep: Keep) -> Self:
        canonical = self._df.column(self._canonical_id).to_pylist()

        # keep "first": record only the first occurrence of each id.
        # keep "last": overwrite with each later occurrence.
        keep_last = keep == "last"
        kept: dict[Any, int] = {}
        for index, value in enumerate(canonical):
            key = None if is_missing(value) else value
            if keep_last or key not in kept:
                kept[key] = index

        indices = sorted(kept.values())
        # A typed index array keeps an empty take from failing on a null-typed
        # empty indices argument.
        self._df = self._df.take(pa.array(indices, type=pa.int64()))
        return self

    # SYNTHETIC RECORD:

    def synthesize_record(self, strategy: SynthesizeStrategy | None = None) -> pa.Table:
        df = self._df
        canonical_id = self._canonical_id
        canonical = df.column(canonical_id)
        canonical_type = canonical.type

        groups: dict[Any, list[int]] = {}
        for index, value in enumerate(canonical.to_pylist()):
            # Missing canonical ids carry no group; the pandas reference drops them.
            if is_missing(value):
                continue
            groups.setdefault(value, []).append(index)

        keys = sorted(groups)
        data_names = [name for name in df.column_names if name != canonical_id]

        columns: list[pa.Array] = [pa.array(keys, type=canonical_type)]

        if strategy is None:
            for name in data_names:
                values = df.column(name).to_pylist()
                merged: list[object] = [_first_non_null(values, groups[key]) for key in keys]
                columns.append(pa.array(merged, type=df.column(name).type))
            return pa.Table.from_arrays(columns, names=[canonical_id, *data_names])

        rules = resolve_synthesize_rules(strategy, df.column_names, canonical_id)
        self._check_min_max_dtypes(rules)

        for name in data_names:
            values = df.column(name).to_pylist()
            rule: SynthesizeRule = rules[name]
            if rule in ("consensus", "unanimous") and pa.types.is_nested(df.column(name).type):
                # Nested types are unhashable; consensus/unanimous fall back
                # to `first` for the whole column (documented).
                rule = "first"
            rule_fn = _rule_function(rule)
            merged = []
            for key in keys:
                non_missing = [values[i] for i in groups[key] if not is_missing(values[i])]
                merged.append(rule_fn(non_missing))
            columns.append(pa.array(merged, type=df.column(name).type))

        return pa.Table.from_arrays(columns, names=[canonical_id, *data_names])

    def _check_min_max_dtypes(self, rules: dict[str, SynthesizeRule]) -> None:
        """Raise when `min`/`max` target a non-numeric, non-temporal column."""
        for column, rule in rules.items():
            if rule not in ("min", "max"):
                continue
            arrow_type = self._df.column(column).type
            if _type_allows_min_max(arrow_type):
                continue
            raise InvalidArgumentValueError(INVALID_SYNTHESIZE_DTYPE_MSG.format(column, arrow_type))


def _rule_function(rule: SynthesizeRule) -> Callable[[list[object]], object]:
    """Bind a directive into a callable over a group's non-missing values."""
    if callable(rule):
        return rule

    def fn(values: list[object]) -> object:
        return apply_directive(rule, values, None)

    return fn


def _type_allows_min_max(arrow_type: pa.DataType) -> bool:
    if pa.types.is_null(arrow_type):
        return True  # undecidable
    if pa.types.is_boolean(arrow_type):
        return False
    if pa.types.is_integer(arrow_type) or pa.types.is_floating(arrow_type) or pa.types.is_decimal(arrow_type):
        return True
    return pa.types.is_temporal(arrow_type)


def _first_non_null(values: list[Any], indices: list[int]) -> Any:
    for index in indices:
        if not is_missing(values[index]):
            return values[index]
    return None
