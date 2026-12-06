from typing import final

from liken.core.backend import Backend
from liken.core.registries import backends_registry


@final
@backends_registry.register("duckdb")
class DuckDBBackend(Backend):
    name = "duckdb"
    supports_explore = True

    def is_match(self, df):
        try:
            import duckdb
        except Exception:
            return False

        return isinstance(df, duckdb.DuckDBPyRelation)

    def create_df(self, data, schema, **kwargs):
        del kwargs  # Unused

        import duckdb
        import pyarrow as pa

        if not data:
            table = pa.table({name: pa.array([], type=pa.null()) for name in schema})
        else:
            table = pa.Table.from_pylist([dict(zip(schema, row, strict=True)) for row in data])
        return duckdb.arrow(table)

    def executor(self):

        from liken.backends.duckdb.executor import DuckdbExecutor

        return DuckdbExecutor()

    def wrap(self, df, source_id=None, *, canonical_id: str):

        from liken.backends.duckdb.wrapper import DuckDBDF

        return DuckDBDF(df, source_id, canonical_id=canonical_id)
