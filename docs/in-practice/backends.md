---
title: Backends
---

Liken detects it from the DataFrame you pass to `lk.dedupe`: a pandas DataFrame gets the pandas backend, a `pyarrow.Table` gets the pyarrow backend, a `duckdb.DuckDBPyRelation` gets the duckdb backend etc. Passing an unsupported dataframe type raises a `ValueError`.

The deduplication API is the same on every backend. What differs is where the work runs and what you get back. This page lays out those differences; the [First Steps](../tutorials/first-steps.md#instantiating) tabs show the instantiation code for each.

## Installing

pandas, polars and pyarrow ship with Liken itself. The other backends are optional extras:

| Extra | Installs | Python | For |
| ----- | ----- | ----- | ----- |
| *(default)* | pandas, polars, pyarrow | 3.11, 3.12, 3.13, 3.14, 3.15 | Single-machine work |
| `liken[modin]` | modin (with dask and ray kernels) | 3.11, 3.12, 3.13, 3.14 | Drop-in pandas replacement |
| `liken[dask]` | dask | 3.11, 3.12, 3.13, 3.14, 3.15 | Partitioned DataFrames |
| `liken[ray]` | ray | 3.11, 3.12, 3.13, 3.14 | Ray datasets |
| `liken[pyspark]` | pyspark | 3.11, 3.12, 3.13, 3.14, 3.15 | Spark clusters |
| `liken[duckdb]` | duckdb | 3.11, 3.12, 3.13, 3.14, 3.15 | DuckDB relations |
| `liken[all]` | *all of the above* | *see above* | Everything |

=== "pip"

    ```bash
    pip install 'liken[dask]'     # deduplicate dask dataframes
    pip install 'liken[modin]'    # deduplicate modin dataframes
    pip install 'liken[ray]'      # deduplicate ray datasets
    pip install 'liken[pyspark]'  # deduplicate pyspark dataframes
    pip install 'liken[duckdb]'   # deduplicate duckdb relations
    pip install 'liken[all]'      # deduplicate with any of the above
    ```

=== "uv"

    ```bash
    uv pip install 'liken[dask]'    # deduplicate dask dataframes
    uv pip install 'liken[modin]'   # deduplicate modin dataframes
    uv pip install 'liken[ray]'     # deduplicate ray datasets
    uv pip install 'liken[pyspark]' # deduplicate pyspark dataframes
    uv pip install 'liken[duckdb]'  # deduplicate duckdb relations
    uv pip install 'liken[all]'     # deduplicate with any of the above
    ```

!!! warning

    Python `3.15` is **not** supported for the `ray` and `modin` backends.

## Instantiating

Each backend is instantiated by passing its DataFrame to `lk.dedupe` (see the [Instantiating](../tutorials/first-steps.md#instantiating) tabs for all eight).

For PySpark, the `SparkSession` is inferred from the DataFrame itself.

```python
import liken as lk

df = lk.dedupe(spark_df).apply(lk.fuzzy()).drop_duplicates("address")
```

## Local vs Distributed

The first split is execution scope:

- **pandas, polars, modin** run over the whole DataFrame in one process.
- **pyarrow** runs over the whole table in one process. Arrow tables are columnar in memory, the same format Liken uses internally.
- **duckdb** runs over the whole DataFrame in one process: the input relation is materialised into Arrow at entry, and deduplication runs on it in-process.
- **dask, ray, pyspark** run over partitions (over *batches*, on ray). Deduplication executes **per partition**, on the worker holding it.

The partitioned execution has a consequence you must plan around: **records are only matched within a partition**. Two identical rows in different partitions will not be deduplicated, and each partition's duplicates get ids from that partition's own numbering. Partition your data so that likely duplicates land together, or use `repartition` on the columns your dedupers match against — see [Use Partitioned Data](performance.md#use-partitioned-data).

## Collecting

Three methods pull data to the driver, under different circumstances, triggering a collect on the distributed backends:

- `canonicalize()` *with* no `source_id`. As this requires [computing the auto-increment](./iterative-workloads.md#decision-tree) ids with the whole frame's row positions.
- `canonicals()` counts clusters by materialising the canonical ids.
- `synthesize()` builds the synthetic records from the canonicalized frame.
    - On dask, it **always** collects the whole frame to the driver.
    - On ray and pyspark it runs on the distributed workers; note `first`/`last` may pick values in unstable group order.

Passing an existing id column (`canonicalize(source_id="uid")`) avoids the auto-increment collect on dask and ray.

## DuckDB

The duckdb backend accepts any `duckdb.DuckDBPyRelation` — from any connection, any query, or any extension-backed source (Postgres, S3 parquet, Iceberg, Delta). The relation is materialised into Arrow at entry: deduplication runs in Python, not as SQL, so the input data is pulled into the process in full.

- **Input:** any supported `DuckDBPyRelation`.
- **Output:** a new `DuckDBPyRelation` on DuckDB's default connection.
- **Original connection:** not preserved or guaranteed.
- **Connection lifecycle:** managed by DuckDB.

!!! info

    After the Liken workflow, the result relation can go back to pyarrow with a single method call: `result.to_arrow_table()`.

## Restrictions

- `explore` runs on the pandas, polars, modin, pyarrow and duckdb backends only. On dask, ray or pyspark it raises `ValueError`. Profile a sample locally first, then apply the chosen dedupers to the full distributed DataFrame. On pandas and modin the result is indexed by `metric`; on polars, pyarrow and duckdb there is no index and `metric` is a regular column.
- Custom dedupers receive a plain Python list built per partition on the worker (see [Data Size and Distributed Backends](../tutorials/custom-dedupers.md#data-size-and-distributed-backends)). Keep the function importable so it can be shipped to workers.

## Which Do I Pick?

- **pandas**: in-memory frames.
- **polars**: in-memory frames on a modern engine.
- **pyarrow**: in-memory Arrow tables, when your data is already Arrow (for example loaded from Parquet with `pyarrow.parquet`).
- **duckdb**: data already lives in DuckDB, or your workflow speaks SQL. Deduplicate the result of any DuckDB query and hand the output relation back to your pipeline.
- **modin**: pandas code that has outgrown one core. Scales pandas across cores while keeping the pandas API.
- **dask**: partitioned, pandas-like processing on one machine or a small cluster, when data does not fit in memory.
- **ray**: dataset-oriented pipelines with ray already in your stack.
- **pyspark**: data already lives in Spark. Deduplicate where the data is, rather than moving it.
