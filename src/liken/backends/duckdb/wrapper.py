"""DuckDB relation wrapper over the pyarrow pipeline"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import final

from typing_extensions import override

from liken.backends.pyarrow.wrapper import ArrowDF


if TYPE_CHECKING:
    import duckdb
    import pyarrow as pa

    from liken.types import SynthesizeStrategy


@final
class DuckDBDF(ArrowDF):
    """DuckDB relation wrapper.

    The input relation is materialised once, at wrap, into a pyarrow table;
    the entire pipeline then runs on that table through the inherited
    `pyarrow` machinery. User-facing results are handed back as DuckDB
    relations over the output table, registered on DuckDB's default
    connection via `duckdb.arrow`.

    Note:
        The input may be any supported `DuckDBPyRelation` (any connection,
        query or extension-backed source). The output relation lives on
        DuckDB's default connection; the input relation's connection is not
        preserved, and the connection lifecycle is managed by DuckDB.

    Warning:
        Input data is materialised in full into the Python process at wrap:
        dedup logic runs in Python (rapidfuzz scoring, union-find,
        canonicalisation), never as SQL.
    """

    def __init__(self, df: duckdb.DuckDBPyRelation, source_id: str | None = None, *, canonical_id: str):
        super().__init__(df.to_arrow_table(), source_id, canonical_id=canonical_id)

    @override
    def unwrap(self) -> duckdb.DuckDBPyRelation:
        import duckdb

        return duckdb.arrow(self._df)

    @override
    def synthesize_record(self, strategy: SynthesizeStrategy | None = None) -> duckdb.DuckDBPyRelation:
        import duckdb

        table: pa.Table = super().synthesize_record(strategy)
        return duckdb.arrow(table)
