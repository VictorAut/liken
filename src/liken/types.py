"""Shared liken types"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Mapping
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal
from typing import TypeAlias


if TYPE_CHECKING:
    import dask.dataframe as dd
    import modin.pandas as mpd
    import pandas as pd
    import polars as pl
    import pyarrow as pa
    import pyspark.sql as spark
    from ray.data import Dataset as RayDataset

    UserDataFrame: TypeAlias = (
        pd.DataFrame | pl.DataFrame | mpd.DataFrame | RayDataset | dd.DataFrame | spark.DataFrame | pa.Table
    )
    InternalDataFrame: TypeAlias = UserDataFrame | list[spark.Row]
else:
    UserDataFrame = object
    InternalDataFrame = object


SupportedBackends: TypeAlias = Literal["pandas", "polars", "modin", "pyspark", "ray", "dask", "pyarrow"]

Columns: TypeAlias = str | tuple[str, ...]  # label(s) that identify attributes of a dataframe for deduplication
Keep: TypeAlias = Literal["first", "last"]  # Survivorship rule
SimilarPairIndices: TypeAlias = tuple[int, int]

# Value-selection directive for `.synthesize`: picks each attribute's value
# from a canonical cluster's records. Null-skipping is implicit in every
# directive; a callable receives a column's non-null values and returns one value.
SynthesizeDirective: TypeAlias = Literal["first", "last", "min", "max", "consensus", "unanimous"]
SynthesizeRule: TypeAlias = SynthesizeDirective | Callable[..., Any]
SynthesizeStrategy: TypeAlias = SynthesizeDirective | Mapping[str, SynthesizeRule]

SingleComponents: TypeAlias = dict[int, list[int]]
MultiComponents: TypeAlias = dict[tuple[int, ...], list[int]]
