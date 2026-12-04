---
title: Backends
---

Liken detects it from the DataFrame you pass to `lk.dedupe`: a pandas DataFrame gets the pandas backend, a `pyarrow.Table` gets the pyarrow backend etc. Passing an unsupported dataframe type raises a `ValueError`.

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
| `liken[all]` | *all of the above* | *see above* | Everything |

=== "pip"

    ```bash
    pip install 'liken[dask]'     # deduplicate dask dataframes
    pip install 'liken[modin]'    # deduplicate modin dataframes
    pip install 'liken[ray]'      # deduplicate ray datasets
    pip install 'liken[pyspark]'  # deduplicate pyspark dataframes
    pip install 'liken[all]'      # deduplicate with any of the above
    ```

=== "uv"

    ```bash
    uv pip install 'liken[dask]'    # deduplicate dask dataframes
    uv pip install 'liken[modin]'   # deduplicate modin dataframes
    uv pip install 'liken[ray]'     # deduplicate ray datasets
    uv pip install 'liken[pyspark]' # deduplicate pyspark dataframes
    uv pip install 'liken[all]'     # deduplicate with any of the above
    ```

!!! warning

    Python `3.15` is **not** supported for the `ray` and `modin` backends.

## Instantiating

Each backend is instantiated by passing its DataFrame to `lk.dedupe` (see the [Instantiating](../tutorials/first-steps.md#instantiating) tabs for all seven).

For PySpark, the `SparkSession` is inferred from the DataFrame itself.

```python
import liken as lk

df = lk.dedupe(spark_df).apply(lk.fuzzy()).drop_duplicates("address")
```

## Local vs Distributed

The first split is execution scope:

- **pandas, polars, modin** run over the whole DataFrame in one process. modin is a drop-in for pandas: its DataFrames are pandas-like, and Liken treats them locally.
- **pyarrow** runs over the whole table in one process. Arrow tables are columnar in memory, the same format Liken uses internally.
- **dask, ray, pyspark** run over partitions (over batches, on ray). Deduplication executes **per partition or batch**, on the worker holding it.

The partitioned execution has a consequence you must plan around: **records are only matched within a partition**. Two identical rows in different partitions will not be deduplicated, and each partition's duplicates get ids from that partition's own numbering. Partition your data so that likely duplicates land together, or use `repartition` on the columns your dedupers match against — see [Use Partitioned Data](performance.md#use-partitioned-data).

## What You Get Back

`collect()` returns the same DataFrame type you passed in, with the work already staged by `drop_duplicates` or `canonicalize`:

| Backend | `collect()` returns |
| ----- | ----- |
| pandas | `pandas.DataFrame` |
| polars | `polars.DataFrame` |
| modin | `modin.pandas.DataFrame` |
| pyarrow | `pyarrow.Table` |
| dask | `dask.dataframe.DataFrame` (lazy) |
| ray | `ray.data.Dataset` (lazy) |
| pyspark | `pyspark.sql.DataFrame` (lazy) |

`collect()` itself computes nothing — on the lazy backends the work executes when you trigger it, for example with `.compute()` (dask) or a Spark action.

Three methods pull data to the driver, so they trigger a collect on the distributed backends:

- `canonicalize()` with no `source_id`. Computing the auto-increment ids requires the whole frame's row positions.
- `canonicals()` counts clusters by materialising the canonical ids. On PySpark this needs Spark 4 or above, as documented on the method.
- `synthesize()` builds the synthetic records from the canonicalized frame. On dask it collects the whole frame to the driver. On ray and pyspark the default runs on the workers; a `strategy` using `consensus`, `unanimous` or a callable moves each cluster to a worker (`applyInPandas` on pyspark) or processes it per batch (ray), and `first`/`last` may pick values in unstable group order there.

Passing an existing id column (`canonicalize(source_id="uid")`) avoids the auto-increment collect on dask and ray.

## Restrictions

One API difference to know before you write code against a distributed backend:

- `explore` runs on the pandas, polars, modin and pyarrow backends only. On dask, ray or pyspark it raises `ValueError`. Profile a sample locally first, then apply the chosen dedupers to the full distributed DataFrame. On pandas and modin the result is indexed by `metric`; on polars and pyarrow there is no index and `metric` is a regular column.
- Custom dedupers receive a plain Python list built per partition on the worker (see [Data Size and Distributed Backends](../tutorials/custom-dedupers.md#data-size-and-distributed-backends)). Keep the function importable so it can be shipped to workers.

## Which One Do I Pick?

- **pandas**: in-memory frames. The reference backend: everything works, and results are the easiest to inspect.
- **polars**: in-memory frames on a modern, multi-threaded execution engine.
- **pyarrow**: in-memory Arrow tables, when your data is already Arrow (for example loaded from Parquet with `pyarrow.parquet`).
- **modin**: pandas code that has outgrown one core. Scales pandas across cores while keeping the pandas API.
- **dask**: partitioned, pandas-like processing on one machine or a small cluster, when data does not fit in memory.
- **ray**: dataset-oriented pipelines with ray already in your stack.
- **pyspark**: data already lives in Spark. Deduplicate where the data is, rather than moving it.

All seven accept the same dedupers, dict collections and pipelines. The choice is about where your data lives and how far it must scale, not about which dedupers you can write.
