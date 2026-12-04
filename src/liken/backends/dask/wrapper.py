"""Dask DataFrame wrapper"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Self
from typing import cast
from typing import final

import pandas as pd
import pyarrow as pa

from liken.core.wrapper import DF
from liken.core.wrapper import CanonicalIdMixin


if TYPE_CHECKING:
    import dask.dataframe as dd

    from liken.types import Keep
    from liken.types import SynthesizeStrategy

from liken.core.synthesize import check_pandas_min_max_dtypes
from liken.core.synthesize import resolve_synthesize_rules
from liken.core.synthesize import synthesize_pandas_frame


@final
class DaskDF(DF["dd.DataFrame"], CanonicalIdMixin):
    """Dask DataFrame wrapper"""

    distributed = True

    def __init__(
        self,
        df: dd.DataFrame,
        source_id: str | None = None,
        *,
        canonical_id: str,
        preserve_schema: bool = False,
    ):
        if preserve_schema:
            self._df = df
        else:
            self._df = self._add_canonical_id(df, source_id, canonical_id)
        self._canonical_id = canonical_id

    # CANONICAL ID HELPERS:

    def _df_as_is(self, df: dd.DataFrame) -> dd.DataFrame:
        return df

    def _df_copy_id(self, df: dd.DataFrame, source_id: str, canonical_id: str) -> dd.DataFrame:
        return df.assign(**{canonical_id: df[source_id]})

    def _df_autoincrement_id(self, df: dd.DataFrame, canonical_id: str) -> dd.DataFrame:

        lengths = df.map_partitions(len).compute()
        offsets = []
        total = 0
        for length in lengths:
            offsets.append(total)
            total += length

        def _assign(partition, partition_info=None):
            i = partition_info["number"]
            offset = offsets[i]
            partition = partition.reset_index(drop=True)
            partition[canonical_id] = range(offset, offset + len(partition))
            return partition

        meta = self._new_meta(df, canonical_id=canonical_id)

        return df.map_partitions(_assign, meta=meta)

    def _new_meta(self, df: dd.DataFrame, source_id: str | None = None, *, canonical_id: str) -> pd.DataFrame:
        meta = df._meta.copy()

        dtype = meta[source_id].dtype if source_id else "int64"

        meta[canonical_id] = pd.Series(dtype=dtype)

        return meta

    def _column_labels_list(self, df: dd.DataFrame) -> list[str]:
        return df.columns

    # ARROW INTERFACES:

    def _get_col(self, column: str) -> pa.Array:
        return pa.array(self._df[column].compute())

    def _get_cols(self, columns: tuple[str, ...]) -> pa.Table:
        return pa.Table.from_pandas(self._df[list(columns)].compute())

    # WRAPPER METHODS:

    def put_col(self, column: str, array: list) -> Self:
        self._df = self._df.assign(**{column: array})
        return self

    def drop_col(self, column: str) -> Self:
        self._df = self._df.drop(columns=column)
        return self

    def drop_duplicates(self, keep: Keep) -> Self:
        self._df = self._df.drop_duplicates(subset=self._canonical_id, keep=keep)
        return self

    # SYNTHETIC RECORD:

    def synthesize_record(self, strategy: SynthesizeStrategy | None = None) -> dd.DataFrame:
        if strategy is None:

            def _first_non_null(series):
                non_null = series.dropna()
                return non_null.iloc[0] if len(non_null) else None

            df = self._df.compute()
            return df.groupby(self._canonical_id).agg(_first_non_null).reset_index()

        df = self._df.compute()
        rules = resolve_synthesize_rules(strategy, list(self._df.columns), self._canonical_id)
        check_pandas_min_max_dtypes(df, rules)

        # Computed to pandas, like the default path; the declared return
        # type follows the wrapper's `D` parameter.
        return cast(
            "dd.DataFrame",
            synthesize_pandas_frame(df, self._canonical_id, rules, missing=None),
        )
