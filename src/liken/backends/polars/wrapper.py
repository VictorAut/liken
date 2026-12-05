"""Polars DataFrame wrapper"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any
from typing import Self
from typing import final

import polars as pl
import pyarrow as pa

from liken.constants import INVALID_SYNTHESIZE_DTYPE_MSG
from liken.constants import INVALID_SYNTHESIZE_RESERVED_MSG
from liken.core.synthesize import apply_directive
from liken.core.synthesize import resolve_synthesize_rules
from liken.core.synthesize import values_hashable
from liken.core.wrapper import DF
from liken.core.wrapper import CanonicalIdMixin
from liken.exceptions import InvalidArgumentValueError


if TYPE_CHECKING:
    from liken.types import Keep
    from liken.types import SynthesizeRule
    from liken.types import SynthesizeStrategy


@final
class PolarsDF(DF[pl.DataFrame], CanonicalIdMixin):
    """Polars DataFrame wrapper"""

    def __init__(self, df: pl.DataFrame, source_id: str | None = None, *, canonical_id: str):
        self._df: pl.DataFrame = self._add_canonical_id(df, source_id, canonical_id)
        self._canonical_id = canonical_id

    # CANONICAL ID HELPERS:

    def _df_as_is(self, df: pl.DataFrame) -> pl.DataFrame:
        return df

    def _df_copy_id(self, df: pl.DataFrame, source_id: str, canonical_id: str) -> pl.DataFrame:
        return df.with_columns(df[source_id].alias(canonical_id))

    def _df_autoincrement_id(self, df: pl.DataFrame, canonical_id: str) -> pl.DataFrame:
        return df.with_columns(pl.arange(0, len(df)).alias(canonical_id))

    def _column_labels_list(self, df: pl.DataFrame) -> list[str]:
        return df.columns

    # ARROW INTERFACES:

    def _get_col(self, column: str) -> pa.Array:
        return pa.array(self._df.get_column(column))

    def _get_cols(self, columns: tuple[str, ...]) -> pa.Table:
        return self._df.select(columns).to_arrow()

    # WRAPPER METHODS:

    def put_col(self, column: str, array: list) -> Self:
        array: pl.Series = pl.Series(array)  # IMPORTANT; allow list to be assigned to column
        self._df = self._df.with_columns(**{column: array})
        return self

    def drop_col(self, column: str) -> Self:
        self._df = self._df.drop(column)
        return self

    def drop_duplicates(self, keep: Keep) -> Self:
        self._df = self._df.unique(keep=keep, subset=self._canonical_id, maintain_order=True)
        return self

    # SYNTHETIC RECORD:

    def synthesize_record(self, strategy: SynthesizeStrategy | None = None) -> pl.DataFrame:
        if strategy is None:
            exprs = []
            canonical_id = self._canonical_id

            for col in self._df.columns:
                if col == canonical_id:
                    continue

                exprs.append(pl.col(col).drop_nulls().first().alias(col))

            return self._df.group_by(canonical_id).agg(exprs).sort(canonical_id)

        rules = resolve_synthesize_rules(strategy, self._df.columns, self._canonical_id)
        rules = self._check_dtypes(rules)
        df = self._drop_nans(self._df)

        if any(callable(rule) for rule in rules.values()):
            return self._synthesize_map_groups(df, rules)
        return self._synthesize_exprs(df, rules)

    @staticmethod
    def _drop_nans(df: pl.DataFrame) -> pl.DataFrame:
        """NaN is one missing class with null; the strategy paths drop both.

        The default path is untouched, so its regression behaviour holds.
        """
        float_columns = [column for column, dtype in df.schema.items() if dtype.is_float()]
        if not float_columns:
            return df
        return df.with_columns(*(pl.col(column).fill_nan(None) for column in float_columns))

    def _check_dtypes(self, rules: dict[str, SynthesizeRule]) -> dict[str, SynthesizeRule]:
        """Gate `min`/`max` dtypes; fall unhashable columns back to `first`.

        `min`/`max` are valid on numeric and temporal columns; bool, string
        and nested dtypes raise. A `Null` dtype (all-null, untyped) is
        undecidable and does not raise. Nested dtypes are unhashable, so
        `consensus`/`unanimous` fall back to `first` for the whole column
        (documented).
        """
        adjusted: dict[str, SynthesizeRule] = {}
        for column, rule in rules.items():
            dtype = self._df.schema[column]
            if rule in ("min", "max"):
                if not (dtype.is_numeric() or dtype.is_temporal() or dtype == pl.Null):
                    raise InvalidArgumentValueError(INVALID_SYNTHESIZE_DTYPE_MSG.format(column, dtype))
            elif rule in ("consensus", "unanimous") and dtype.is_nested():
                rule = "first"
            adjusted[column] = rule
        return adjusted

    def _synthesize_exprs(self, df: pl.DataFrame, rules: dict[str, SynthesizeRule]) -> pl.DataFrame:
        """String directives as lazy expressions; `consensus` via window counts.

        The consensus tie-break needs each value's multiplicity within its
        cluster, so per-consensus-column count columns are added before the
        `group_by`; they never reach the result.
        """
        canonical_id = self._canonical_id
        exprs: list[pl.Expr] = []

        for col, rule in rules.items():
            if rule == "first":
                exprs.append(pl.col(col).drop_nulls().first().alias(col))
            elif rule == "last":
                exprs.append(pl.col(col).drop_nulls().last().alias(col))
            elif rule == "min":
                exprs.append(pl.col(col).drop_nulls().min().alias(col))
            elif rule == "max":
                exprs.append(pl.col(col).drop_nulls().max().alias(col))
            elif rule == "unanimous":
                # A cluster agrees when its non-missing values have exactly
                # one distinct value; a count window, not first==last, so
                # sandwich patterns like [A, B, A] stay unanimous-null.
                distinct_label = f"__liken_distinct_{col}__"
                if distinct_label in df.columns:
                    raise InvalidArgumentValueError(INVALID_SYNTHESIZE_RESERVED_MSG.format(distinct_label))
                df = df.with_columns(
                    pl.col(col).drop_nulls().n_unique().over(canonical_id).alias(distinct_label),
                )
                exprs.append(
                    pl.col(col).filter(pl.col(col).is_not_null() & (pl.col(distinct_label) == 1)).first().alias(col)
                )
            else:  # consensus
                count_label = f"__liken_count_{col}__"
                max_label = f"__liken_max_{col}__"
                for label in (count_label, max_label):
                    if label in df.columns:
                        raise InvalidArgumentValueError(INVALID_SYNTHESIZE_RESERVED_MSG.format(label))
                df = df.with_columns(
                    pl.col(col).count().over([canonical_id, col]).alias(count_label),
                )
                df = df.with_columns(
                    pl.col(count_label).max().over(canonical_id).alias(max_label),
                )
                exprs.append(
                    pl.col(col)
                    .filter(pl.col(col).is_not_null() & (pl.col(count_label) == pl.col(max_label)))
                    .first()
                    .alias(col)
                )

        return df.group_by(canonical_id).agg(exprs).sort(canonical_id)

    def _synthesize_map_groups(self, df: pl.DataFrame, rules: dict[str, SynthesizeRule]) -> pl.DataFrame:
        """Callable columns force per-group python; all directives run there."""
        canonical_id = self._canonical_id

        def fn(group: pl.DataFrame) -> pl.DataFrame:
            row: dict[str, Any] = {}
            for col in group.columns:
                if col == canonical_id:
                    row[col] = group[col][0]
                    continue
                rule = rules[col]
                if callable(rule):
                    row[col] = rule(group[col].drop_nulls())
                    continue
                values = group[col].drop_nulls().to_list()
                if rule in ("consensus", "unanimous") and not values_hashable(values):
                    # Object dtype can hold unhashable python values; fall
                    # back to `first` for the group (documented).
                    rule = "first"
                row[col] = apply_directive(rule, values, None)
            # Row-wise construction with an Object dtype in the schema
            # panics on the polars floor (0.20.4); per-column Series
            # construction works from the floor to the latest.
            return pl.DataFrame({col: pl.Series(col, [row[col]], dtype=group.schema[col]) for col in group.columns})

        return df.group_by(canonical_id).map_groups(fn).sort(canonical_id)
