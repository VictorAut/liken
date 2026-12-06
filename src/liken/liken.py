"""liken main public API"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Self

from liken.collections.base import CollectionsManager
from liken.constants import CANONICAL_ID
from liken.constants import CANONICAL_ID_RESERVED_MSG
from liken.constants import INTERNAL_CANONICAL_ID
from liken.constants import INTERNAL_CANONICAL_ID_COLLISION_MSG
from liken.constants import INVALID_CANONICAL_ID_COLLISION_MSG
from liken.constants import SPARK_ROWS_NOT_ACCEPTED_MSG
from liken.core.dispatcher import get_backend
from liken.core.dispatcher import wrap
from liken.core.executor import Executor
from liken.core.executor import LocalExecutor
from liken.dedupers.exact import exact
from liken.exceptions import InvalidArgumentValueError
from liken.explore import DEFAULT_EXPLORE_THRESHOLDS
from liken.explore import _column_labels
from liken.explore import run_explore
from liken.validations import require_int
from liken.validations import require_non_empty_str
from liken.validations import require_real_number
from liken.validations import require_type
from liken.validations import validate_columns_arg
from liken.validations import validate_explore_column_exists
from liken.validations import validate_explore_columns_arg
from liken.validations import validate_keep_arg
from liken.validations import validate_synthesize_strategy
from liken.validations import validate_thresholds_arg


if TYPE_CHECKING:
    from collections.abc import Hashable

    from pyspark.sql import Row

    from liken.collections.dict import DeduplicationDict
    from liken.collections.pipelines import Pipeline
    from liken.core.backend import Backend
    from liken.core.deduper import BaseDeduper
    from liken.core.wrapper import DF
    from liken.types import Columns
    from liken.types import InternalDataFrame
    from liken.types import Keep
    from liken.types import SynthesizeStrategy
    from liken.types import UserDataFrame


class Dedupe:
    """Deduplicate a dataframe given a collection of dedupers.

    Apply a deduper as a method call.

    Args:
        df: The dataframe to deduplicate.

    Raises:
        InvalidArgumentValueError: Initialized with an unsupported dataframe
            type.
    Examples:

        import liken as lk

        lk.dedupe(df).drop_duplicates("address")
    """

    _executor: Executor

    def __init__(
        self,
        df: UserDataFrame,
        /,
    ):
        self._df: InternalDataFrame = df

        self._collection = CollectionsManager()

        backend: Backend = get_backend(self._df)

        # handoff still dispatches through is_match and must keep working.
        if backend.name == "pyspark" and isinstance(self._df, list):
            raise InvalidArgumentValueError(SPARK_ROWS_NOT_ACCEPTED_MSG)

        self._executor: Executor = backend.executor()

        self.has_been_canonicalized: bool = False
        self._canonical_id: str = CANONICAL_ID

    @classmethod
    def _from_rows(
        cls,
        rows: list[Row],
    ) -> Dedupe:
        """bypass initialization and initialize explicitly with no validation.

        Use as internal constructor with spark `Rows`.

        Bypasses backend dispatch and the public `__init__` validation.
        """
        self = cls.__new__(cls)
        self._df = rows
        self._collection = CollectionsManager()
        self._executor = LocalExecutor()
        self.has_been_canonicalized = False
        self._canonical_id = CANONICAL_ID
        return self

    def apply(self, deduper: BaseDeduper | dict | Pipeline) -> Self:
        """Apply a deduper or dedupers for deduplication.

        Available for inspection when accessed with `.explain()`. Can be
        repetitively called if using the Sequential API. Else apply once using
        the Dict API or Pipeline API.

        Args:
            deduper: The deduper or dedupers to apply

        Returns:
            Self

        Raises:
            InvalidDeduperError: For any invalid deduper or collection of
                dedupers

        Example:
            Import and prepare data:

                import liken as lk

            Sequential API:

                lk.dedupe(df).apply(lk.exact())

            Dict API:

                lk.dedupe(df).apply({"address": (exact(), tfidf())})

            Pipeline API:

                lk.dedupe(df).apply(
                    lk.pipeline()
                    .step(lk.col("address").exact())
                    .step(lk.col("address").tfidf())
                )

        """
        if isinstance(deduper, dict):
            # dict tuple-key members are existence-checked at apply.
            df_columns = _column_labels(self._df, get_backend(self._df).name)
            for key in deduper:
                if isinstance(key, tuple):
                    for member in key:
                        validate_explore_column_exists(member, df_columns)

        self._collection.apply(deduper)
        return self

    def explore(
        self,
        columns: list[str] | dict[str, BaseDeduper],
        *,
        thresholds: list[float] | None = None,
        frac: float = 1.0,
    ) -> UserDataFrame:
        """Profile the potential duplicate rate of one or more columns.

        Inspired by pandas `DataFrame.describe`, `explore` is an exploratory
        tool to understand whether, and how aggressively, data deduplicates —
        without committing to a deduplication. For each column it reports the
        duplicate rate (the fraction of rows that are redundant duplicates, i.e.
        that would be removed by `drop_duplicates`) for exact matching and for
        similarity matching across a sweep of thresholds.

        By default each column is analysed with the `fuzzy` deduper. Pass a dict
        mapping a column to a single-column similarity deduper to use a
        different deduper for that column; it is swept across the same
        `thresholds`.

        As deduplication scales at approximately O(n^2), use the `frac` arg to
        analyse a random sample of the data for a faster, approximate result.

        Note:
            Only supported for the pandas, polars, modin, pyarrow and duckdb backends.

        Args:
            columns (list[str] | dict[str, BaseDeduper]): The column labels to
                analyse with the default `fuzzy` deduper, or a dict mapping a
                column label to a single-column similarity (threshold) deduper
                to use for that column.
            thresholds: The similarity thresholds to sweep, each a float in the
                range (0, 1). Defaults to [0.5, 0.75, 0.9, 0.95, 0.99].
            frac: The fraction of rows to randomly sample before analysis, a
                float in the range (0, 1]. Defaults to 1.0 (no sampling).

        Returns:
            A dataframe, in the same backend as the input, of duplicate rates.

        Raises:
            ValueError: Unsupported backend, invalid `frac`, invalid
                `thresholds`, invalid `columns`, or a column not in the
                dataframe.
            ValueError: The frame carries a reserved `liken`-internal label
        """
        frac = require_real_number("frac", frac, low=0, high=1, low_inclusive=False, high_inclusive=True)
        thresholds = validate_thresholds_arg(thresholds if thresholds is not None else DEFAULT_EXPLORE_THRESHOLDS)
        validate_explore_columns_arg(columns)

        return run_explore(self._df, columns, thresholds, frac)

    def drop_duplicates(
        self,
        columns: Columns | None = None,
        *,
        keep: Keep = "first",
    ) -> UserDataFrame:
        """Drop duplicates by executing the applied dedupers.

        If no dedupers are explicitly provided, will carry out an exact
        deduplication on any number of columns provided in `columns`.

        Args:
            columns (str | tuple[str, ...] | None): The attribute(s) of the
                dataframe to deduplicate.
            keep: Accepted as "first" or "last". Whether to keep the first instance
                of a duplicate or the last instance, as found in the DataFrame.

        Returns:
            A deduplicated DataFrame.

        Raises:
            ValueError: Incorrect value to `keep` arg.
            ValueError: Incorrect use of `columns` arg given API used to apply
                dedupers.
            ValueError: Incorrect use a single column deduper given multiple
                columns defined, or vice-versa.
            ValueError: The frame carries a reserved `liken`-internal label
        """
        keep: Keep = validate_keep_arg(keep)
        columns: Columns | None = validate_columns_arg(columns)

        df_columns = _column_labels(self._df, get_backend(self._df).name)
        self._validate_frame_shape(df_columns)

        if INTERNAL_CANONICAL_ID in df_columns:
            raise ValueError(INTERNAL_CANONICAL_ID_COLLISION_MSG)

        columns = self._collection.validate_api_mode(columns)
        if columns:
            labels = (columns,) if isinstance(columns, str) else columns
            for label in labels:
                validate_explore_column_exists(label, df_columns)

        # The drop path never touches a user-visible canonical label
        wdf: DF = wrap(self._df, None, canonical_id=INTERNAL_CANONICAL_ID)

        # No .apply(), assumes exact deduplication
        if not self._collection.has_applies:
            self._collection.apply(exact())
        dedupers: DeduplicationDict | Pipeline = self._collection.get()

        self._df: InternalDataFrame = self._executor.execute(
            wdf,
            columns=columns,
            dedupers=dedupers,
            keep=keep,
            drop_duplicates=True,
            drop_canonical_id=True,
            source_id=None,
            canonical_id=INTERNAL_CANONICAL_ID,
        ).unwrap()

        self._collection.reset()

        return self._df

    def canonicalize(
        self,
        columns: Columns | None = None,
        *,
        keep: Keep = "first",
        drop_duplicates: bool = False,
        source_id: str | None = None,
        canonical_id: str = CANONICAL_ID,
    ) -> Self:
        """Canonicalize by executing the applied dedupers.

        If no dedupers are explicitly provided, will carry out an exact
        canonicalization on any number of columns provided in `columns`.

        Note how the canonical-id column is created:
            - `source_id` is None and the output label is free: a new
                auto-incrementing `canonical_id` column is created.
            - `source_id` is passed: its column is copied into `canonical_id`
                (source and output labels may differ).
            - `source_id` equals `canonical_id` and that column does not
                exist: a "column not found" error is raised.
            - the output label already exists in the frame: a `ValueError`
                is raised before any execution.

        Warning:
            Leaving `source_id` to its default `None` value forces collection
            to driver node when using `Ray` Datasets and `Dask` DataFrames,
            which is not recommended. Use the dataset's unique identifier with
            the `source_id` arg, instead.

        Args:
            columns (str | tuple[str, ...] | None): The attribute(s) of the
                dataframe to deduplicate.
            keep: Accepted as "first" or "last". Whether to keep the first
                instance of a duplicate or the last instance, as found in the
                DataFrame.
            drop_duplicates: Optionally drop duplicates, whilst preserving a
                canonical_id, contrary to `drop_duplicates`.
            source_id: string label identifying a column in the dataframe whose
                values become the canonical ids.
            canonical_id: label of the output canonical-id column. Must not
                already exist in the dataframe. `canonicals` and `synthesize`
                read the column under this label.

        Returns:
            Self. Access the dataframe with `.collect`, or numbers of repeated
                canonicals ids with `.canonicals`, or synthetic records with
                `.synthesize`.

        Raises:
            ValueError: Incorrect value to `keep` arg.
            ValueError: Incorrect use of `columns` arg given API used to apply
                dedupers.
            ValueError: Incorrect use of a single column deduper given multiple
                columns defined, or vice-versa.
            ValueError: `canonical_id` names an existing column of the
                dataframe.
            ValueError: `canonical_id` is a `liken`-reserved internal label, or
                the dataframe already carries a column with that label.
        """
        keep: Keep = validate_keep_arg(keep)
        source_id = require_non_empty_str("source_id", source_id, allow_none=True)
        canonical_id = require_non_empty_str("canonical_id", canonical_id)
        drop_duplicates = require_type("drop_duplicates", drop_duplicates, bool)
        columns: Columns | None = validate_columns_arg(columns)

        df_columns = _column_labels(self._df, get_backend(self._df).name)
        self._validate_frame_shape(df_columns)

        columns = self._collection.validate_api_mode(columns)
        if columns:
            labels = (columns,) if isinstance(columns, str) else columns
            for label in labels:
                validate_explore_column_exists(label, df_columns)
        if source_id:
            validate_explore_column_exists(source_id, df_columns)
        if canonical_id == INTERNAL_CANONICAL_ID:
            raise ValueError(CANONICAL_ID_RESERVED_MSG)
        if INTERNAL_CANONICAL_ID in df_columns:
            raise ValueError(INTERNAL_CANONICAL_ID_COLLISION_MSG)
        if canonical_id in df_columns:
            raise ValueError(INVALID_CANONICAL_ID_COLLISION_MSG.format(canonical_id))

        self._canonicalize(
            columns=columns,
            keep=keep,
            drop_duplicates=drop_duplicates,
            source_id=source_id,
            canonical_id=canonical_id,
        )

        return self

    def _canonicalize(
        self,
        *,
        columns: Columns | None,
        keep: Keep,
        drop_duplicates: bool,
        source_id: str | None,
        canonical_id: str,
    ) -> None:
        """Execute dedupers without entry validation.

        Internal path for partition processors: a partition arrives already
        carrying the canonical-id column, which the public `canonicalize`
        collision check would reject.
        """
        wdf: DF = wrap(self._df, source_id, canonical_id=canonical_id)

        # No .apply(), assumes exact deduplication
        if not self._collection.has_applies:
            self.apply(exact())
        dedupers: DeduplicationDict | Pipeline = self._collection.get()

        self._df: InternalDataFrame = self._executor.execute(
            wdf,
            columns=columns,
            dedupers=dedupers,
            keep=keep,
            drop_duplicates=drop_duplicates,
            drop_canonical_id=False,
            source_id=source_id,
            canonical_id=canonical_id,
        ).unwrap()

        self._collection.reset()

        self.has_been_canonicalized = True
        self._canonical_id = canonical_id

    def canonicals(self, n: int = 2) -> dict[Hashable, int]:
        """Returns a dictionary of canonical ids that have `n` or more records.

        Only allows n>=2. Only valid for deduplication with canonicalization.

        Args:
            n: the number of records per canonical id, defaulted at 2

        Warning:
            For PySpark dataframes, Dask dataframes and Ray datasets, this
            function forces the collection of data to the driver node.

        Returns:
            A dictionary of canonical ids, where values are counts.

        Raises:
            ValueError: Incorrect `n`
            RuntimeError: When called before `canonicalize`
        """

        n = require_int("n", n, low=2)

        if not self.has_been_canonicalized:
            raise RuntimeError("No canonical_id counts found. Run `.canonicalize()` first.")

        wdf: DF = wrap(self._df, None, canonical_id=self._canonical_id)

        canonical_array: list[str | int] = wdf.get_canonical().to_pylist()

        counts: dict[Hashable, int] = {}
        for cid in canonical_array:
            counts[cid] = counts.get(cid, 0) + 1

        return {cid: count for cid, count in counts.items() if count >= n}

    def synthesize(self, strategy: SynthesizeStrategy | None = None) -> UserDataFrame:
        """Synthesizes a record per canonical id, coalescing the values of all
        records associated to that canonical id.

        The resulting "golden" record essentially contains coalesced values of
        all attributes, for the given set of associated records.

        By default each attribute takes the `first` non-null value in row
        order. The `strategy` argument chooses each attribute's value
        differently: either a single directive applied to every column, or a
        mapping of column labels to directives — named columns deviate, while
        columns not named in the mapping keep the default `first` rule.

        ```python
        .synthesize()                                  # unchanged default
        .synthesize(strategy="consensus")              # string → every column
        .synthesize(strategy={"price": "max",
                              "name": "consensus"})    # dict → per-column directives
        ```

        Args:
            strategy: value-selection directive(s), one of:

                - `"first"`: the first non-null value in row order (the default).
                - `"last"`: the last non-null value in row order.
                - `"min"` / `"max"`: the smallest / largest non-null value.
                  Only valid on numeric and temporal columns (ints, floats,
                  decimals, datetime, date, time, timedelta); any other
                  column raises.
                - `"consensus"`: the value agreed by the most records; a tie
                  breaks to the earliest row-order occurrence among the most
                  frequent. Agreement is hash equality: floats and timestamps
                  compare exactly, with no tolerance argument.
                - `"unanimous"`: the value only when all non-null values
                  agree, else null. Evaluated on non-null values only:
                  `[A, A, null]` gives `A`, `[A, B, null]` gives null.
                - a callable: receives the column's non-null values and must
                  return exactly one value. Returning null is allowed and
                  yields null for that attribute. Exceptions propagate.

            Columns whose values are unhashable (lists, dicts, nested types)
            fall back to `"first"` for `"consensus"` and `"unanimous"`.

        Info:
            On Ray datasets, records are synthesized per batch, so clusters
            spanning a batch boundary produce one synthetic record per batch.
            On PySpark, `"consensus"`, `"unanimous"` and callables run via
            `applyInPandas`, so the callables must be picklable. On Ray and
            PySpark, `"first"` and `"last"` may pick values in unstable group
            order. On Ray, `"min"` and `"max"` raise on object-dtype columns:
            the dtype gate reads the dataset schema, which cannot probe
            object column values (other backends probe, so columns of
            decimals, dates or times held as python objects are accepted).
            On polars, an explicit `"first"` strategy skips NaN like every
            directive, while the no-argument default keeps it — the default
            path is preserved verbatim from earlier versions.

        Warning:
            For Dask dataframes, this function forces the collection of data
            to the driver node. Additionally, this function only supports
            usage with PySpark `v4` and up.

        Raises:
            RuntimeError: when called before `.canonicalize`.
            InvalidArgumentTypeError: when `strategy` is neither a string nor
                a mapping; when a mapping key is not a string; or when a
                mapping value is neither a directive string nor a callable.
            InvalidArgumentValueError: when a directive string is unknown;
                when a mapping key is not a column of the dataframe or is the
                canonical_id column; or when `"min"`/`"max"` target a column
                that is neither numeric nor temporal.

        Returns:
            A dataframe of synthesized records.
        """

        if not self.has_been_canonicalized:
            raise RuntimeError("No canonical_id found. Run `.canonicalize()` first.")

        strategy = validate_synthesize_strategy(strategy)

        wdf: DF = wrap(self._df, None, canonical_id=self._canonical_id)

        return wdf.synthesize_record(strategy)

    def collect(self) -> UserDataFrame:
        """Collect canonicalization results and returns the dataframe.

        Example:
            The pipeline methods (`canonicalize`) return the `Dedupe` object
            for chaining; `collect` is the terminal call that hands back the
            dataframe:

                import liken as lk

                canonicalized = (
                    lk.dedupe(df)
                    .apply(lk.exact())
                    .canonicalize("address")
                    .collect()
                )
        """
        return self._df

    def explain(self) -> str | None:
        """
        Returns the dedupers as currently stored in the collections manager.

        If no dedupers are stored, returns None. Otherwise, returns a string
        representation of the dedupers collection

        Returns:
            The stored dedupers, formatted

        Examples:

            >>> pipeline = {"address": (lk.exact(), lk.tfidf()), "email": lk.fuzzy()}

            >>> print(lk.dedupe(df).apply(pipeline).explain())

            {
                'address': (
                    exact(),
                    tfidf(threshold=0.95, ngram=3, topn=2),
                    ),
                'email': (
                    fuzzy(threshold=0.95, scorer='simple_ratio'),
                    ),
            }
        """
        return self._collection.pretty_get()

    @staticmethod
    def _validate_frame_shape(df_columns: list[str]) -> None:
        """Reject frames the execute boundary cannot process.

        Data rules, so a `ValueError`.

        Raises:
            ValueError: if the dataframe has no columns, or has duplicate
                column labels.
        """
        if not df_columns:
            raise ValueError("dataframe has no columns")
        seen: set[str] = set()
        duplicated: list[str] = []
        for label in df_columns:
            if label in seen and label not in duplicated:
                duplicated.append(label)
            seen.add(label)
        if duplicated:
            raise ValueError(f"dataframe has duplicate column labels: {duplicated}")


# API:


def dedupe(df: UserDataFrame, /) -> Dedupe:
    """Convenience function for `Dedupe` entrypoint."""
    return Dedupe(df)
