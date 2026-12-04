"""Ray DataFrame wrapper"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Self
from typing import final

import pandas as pd
import pyarrow as pa

from liken.constants import INVALID_SYNTHESIZE_DTYPE_MSG
from liken.core.synthesize import arrow_type_allows_min_max
from liken.core.synthesize import resolve_synthesize_rules
from liken.core.synthesize import synthesize_pandas_frame
from liken.core.wrapper import DF
from liken.core.wrapper import CanonicalIdMixin
from liken.exceptions import InvalidArgumentValueError


if TYPE_CHECKING:
    from ray.data import Dataset as RayDataset

    from liken.types import Keep
    from liken.types import SynthesizeRule
    from liken.types import SynthesizeStrategy


@final
class RayDF(DF["RayDataset"], CanonicalIdMixin):
    """Ray Dataset wrapper"""

    distributed = True

    def __init__(self, df: RayDataset, source_id: str | None = None, *, canonical_id: str):
        import ray

        if not ray.is_initialized():
            ray.init(ignore_reinit_error=True)

        # Rows are collected in input order on every backend. Ray Data's
        # streaming executor does not guarantee block order by default, so
        # opt this lineage into order-preserving execution. Each Dataset
        # captures its own copy of the DataContext, and derived datasets
        # share it, so this stays scoped to this lineage and never touches
        # the user's global Ray Data settings.
        df.context.execution_options.preserve_order = True

        self._df: RayDataset = self._add_canonical_id(df, source_id, canonical_id)
        self._canonical_id = canonical_id

        self._df.context.execution_options.preserve_order = True

    # CANONICAL ID HELPERS:

    def _df_as_is(self, df: RayDataset) -> RayDataset:
        return df

    def _df_copy_id(self, df: RayDataset, source_id: str, canonical_id: str) -> RayDataset:
        return df.map_batches(lambda df: df.assign(**{canonical_id: df[source_id]}), batch_format="pandas")

    def _df_autoincrement_id(self, df, canonical_id: str):
        """collects data to driver node!"""
        import ray

        # Get block sizes
        block_sizes = df.map_batches(lambda df: pd.DataFrame({"__len__": [len(df)]}), batch_format="pandas").take_all()

        lengths = [row["__len__"] for row in block_sizes]

        # Compute offsets
        offsets = []
        total = 0
        for length in lengths:
            offsets.append(total)
            total += length

        # Assign offsets per block
        def _add_id_generator():
            for i, batch in enumerate(df.iter_batches(batch_format="pandas")):
                offset = offsets[i]
                batch = batch.reset_index(drop=True)
                batch[canonical_id] = range(offset, offset + len(batch))
                yield batch

        return ray.data.from_pandas_refs([ray.put(batch) for batch in _add_id_generator()])  # type: ignore[misc]  # ray stubs: ObjectRef variance

    def _column_labels_list(self, df: RayDataset) -> list[str]:
        return df.columns()

    # ARROW INTERFACES:

    def _get_col(self, column: str) -> pa.Array:
        data = [row[column] for row in self._df.iter_rows()]
        return pa.array(data)

    def _get_cols(self, columns: tuple[str, ...]) -> pa.Table:
        # TODO: in a future Ray version, type check
        return self._df.to_arrow().select(columns)  # type: ignore[attr-defined]

    # WRAPPER METHODS:

    def put_col(self, column: str, array: list) -> Self:
        def fn(df):
            df[column] = array
            return df

        self._df = self._df.map_batches(fn)
        return self

    def drop_col(self, column: str) -> Self:
        self._df = self._df.drop_columns([column])
        return self

    def drop_duplicates(self, keep: Keep) -> Self:
        # Bind the label before the closure: capturing `self` would pickle the
        # whole wrapper (with its Dataset) into the batch function.
        canonical_id = self._canonical_id

        def fn(df):
            return df.drop_duplicates(subset=[canonical_id], keep=keep)

        self._df = self._df.map_batches(fn)
        return self

    # SYNTHETIC RECORD:

    def synthesize_record(self, strategy: SynthesizeStrategy | None = None):
        canonical_id = self._canonical_id

        if strategy is None:

            def fn(df: pd.DataFrame):
                return df.groupby(canonical_id, as_index=False).first()

            # Ray stubs reject an annotated wrapper method's batch callable;
            # targeted ignore, house precedent for ray stub gaps.
            return self._df.map_batches(fn, batch_format="pandas")  # type: ignore[arg-type]

        rules = resolve_synthesize_rules(strategy, list(self._df.columns()), canonical_id)
        self._check_min_max_dtypes(rules)

        def fn(df: pd.DataFrame):
            # Batch-local: clusters spanning a batch boundary produce one
            # synthetic record per batch (accepted approximation, documented).
            return synthesize_pandas_frame(df, canonical_id, rules, missing=None)

        # Ray stubs reject an annotated wrapper method's batch callable;
        # targeted ignore, house precedent for ray stub gaps.
        return self._df.map_batches(fn, batch_format="pandas")  # type: ignore[arg-type]

    def _check_min_max_dtypes(self, rules: dict[str, SynthesizeRule]) -> None:
        """Raise when `min`/`max` target a non-numeric, non-temporal column.

        Runs eagerly against the dataset schema, at synthesis time. The
        schema mixes pyarrow types with pandas-native ones; object columns
        cannot be probed without executing the lineage, so they raise
        (pandas-family backends probe object columns instead).
        """
        schema = self._df.schema()
        types = dict(zip(schema.names, schema.types, strict=True))
        for column, rule in rules.items():
            if rule not in ("min", "max"):
                continue
            if _ray_type_allows_min_max(types[column]):
                continue
            raise InvalidArgumentValueError(INVALID_SYNTHESIZE_DTYPE_MSG.format(column, types[column]))


def _ray_type_allows_min_max(ray_type: object) -> bool:
    """Apply the `min`/`max` gate to a ray schema type.

    Pyarrow types go through the shared arrow gate. Pandas-native types
    (numpy dtypes and python types) are matched by name; object columns
    raise, since probing their values would execute the lineage.
    """
    import numpy as np

    if isinstance(ray_type, pa.DataType):
        return arrow_type_allows_min_max(ray_type)
    name = ray_type.name if isinstance(ray_type, np.dtype) else str(getattr(ray_type, "__name__", ray_type))
    return name.startswith(("int", "uint", "float", "datetime64", "timedelta64"))
