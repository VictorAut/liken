"""Pandas DataFrame wrapper"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Self
from typing import final

import pandas as pd
import pyarrow as pa

from liken.core.wrapper import DF
from liken.core.wrapper import CanonicalIdMixin


if TYPE_CHECKING:
    from liken.types import Keep
    from liken.types import SynthesizeStrategy

from liken.core.synthesize import check_pandas_min_max_dtypes
from liken.core.synthesize import resolve_synthesize_rules
from liken.core.synthesize import synthesize_pandas_frame


@final
class PandasDF(DF[pd.DataFrame], CanonicalIdMixin):
    """Pandas DataFrame wrapper"""

    def __init__(self, df: pd.DataFrame, source_id: str | None = None, *, canonical_id: str):
        self._df: pd.DataFrame = self._add_canonical_id(df, source_id, canonical_id)
        self._canonical_id = canonical_id

    # CANONICAL ID HELPERS:

    def _df_as_is(self, df: pd.DataFrame) -> pd.DataFrame:
        return df

    def _df_copy_id(self, df: pd.DataFrame, source_id: str, canonical_id: str) -> pd.DataFrame:
        return df.assign(**{canonical_id: df[source_id]})

    def _df_autoincrement_id(self, df: pd.DataFrame, canonical_id: str) -> pd.DataFrame:
        return df.assign(**{canonical_id: pd.RangeIndex(start=0, stop=len(df))})

    def _column_labels_list(self, df: pd.DataFrame) -> list[str]:
        return list(df.columns)

    # ARROW INTERFACES:

    def _get_col(self, column: str) -> pa.Array:
        return pa.array(self._df[column])

    def _get_cols(self, columns: tuple[str, ...]) -> pa.Table:
        return pa.Table.from_pandas(self._df[list(columns)])

    # WRAPPER METHODS:

    def put_col(self, column: str, array: list) -> Self:
        self._df = self._df.assign(**{column: array})
        return self

    def drop_col(self, column: str) -> Self:
        self._df = self._df.drop(columns=column)
        return self

    def drop_duplicates(self, keep: Keep) -> Self:
        self._df = self._df.drop_duplicates(keep=keep, subset=self._canonical_id)
        return self

    # SYNTHETIC RECORD:

    def synthesize_record(self, strategy: SynthesizeStrategy | None = None) -> pd.DataFrame:
        if strategy is None:

            def _first_non_null(series: pd.Series):
                non_null = series.dropna()
                return non_null.iloc[0] if not non_null.empty else pd.NA

            return self._df.groupby(self._canonical_id, as_index=False).agg(_first_non_null)

        rules = resolve_synthesize_rules(strategy, list(self._df.columns), self._canonical_id)
        check_pandas_min_max_dtypes(self._df, rules)

        return synthesize_pandas_frame(self._df, self._canonical_id, rules, missing=pd.NA)
